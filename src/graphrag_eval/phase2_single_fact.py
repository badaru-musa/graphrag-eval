# src/graphrag_eval/phase2_single_fact.py
"""
Single-fact control-set synthesis for Phase 2 (the basis for testing H1).

MultiHop-RAG ships only multi-hop queries (every non-null question needs 2-4
evidence pieces). H1 — "graph retrieval helps multi-hop but not single-fact
lookup" — therefore cannot be tested on the released data alone. Following the
methodology (WildGraphBench-style single-fact controls), we synthesize a
*matched* control set from the SAME news corpus: each control question is
grounded in exactly ONE evidence statement (the ``fact`` field of one
MultiHop-RAG evidence item), so domain, style, source noise, and publication
period stay fixed and only the retrieval structure (one hop vs many) varies.

Answer-form is matched to the parent query family so the contrast is about
retrieval, not answer format:

    inference_query   -> entity   (answer = a named-entity span from the fact)
    comparison_query  -> yesno    (answer = "Yes" / "No")
    temporal_query    -> date     (answer = a date / before-after phrase)

Backends
--------
openai     Deterministic LLM generation (temperature=0, fixed seed, JSON mode).
           This is the intended production path and what the paper should report.
heuristic  Offline template fallback used automatically when no OPENAI_API_KEY
           is present. Output is clearly marked ``generator="heuristic"`` and
           ``grounded`` flags so it is never silently passed off as LLM-quality.

Every generation is cached on disk keyed by sha1(fact|family), so re-running
Phase 2 does not re-spend API calls.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Optional

from .logging_utils import configure_logging

log = configure_logging()

# Map MultiHop-RAG query families to the single-fact answer form we synthesize.
FAMILY_BY_TYPE: dict[str, str] = {
    "inference_query":  "entity",
    "comparison_query": "yesno",
    "temporal_query":   "date",
}

_ENTITY_RE = re.compile(r"\b([A-Z][\w.&'-]+(?:\s+[A-Z][\w.&'-]+){0,4})\b")

_SYS_PROMPT = (
    "You write single-fact reading-comprehension questions for a retrieval "
    "benchmark. You are given ONE factual statement taken verbatim from a news "
    "article, plus its source and date. Write a question that is answerable "
    "using ONLY that one statement (and, for date questions, its publication "
    "date) — never requiring outside knowledge or a second document. The answer "
    "must be a short span. Respond with strict JSON only."
)

_FAMILY_INSTRUCTIONS: dict[str, str] = {
    "entity": (
        "Target answer form: a single named entity (person, organization, "
        "place, or product) that appears verbatim in the statement. The "
        '"answer" must be copied exactly from the statement. '
        'Return JSON: {"question": str, "answer": str}.'
    ),
    "yesno": (
        "Target answer form: a yes/no question that is answerable from the "
        'statement alone. "answer" must be exactly "Yes" or "No". Prefer '
        'questions whose answer is "Yes" only when the statement supports it; '
        'otherwise write a verifiably "No" question grounded in the statement. '
        'Return JSON: {"question": str, "answer": str}.'
    ),
    "date": (
        "Target answer form: a question about WHEN something happened, "
        "answerable from the statement or from the article's publication date. "
        'The "answer" must be a date or an explicit before/after phrase. '
        'Return JSON: {"question": str, "answer": str}.'
    ),
}


def _cache_key(fact: str, family: str) -> str:
    return hashlib.sha1(f"{family}|{fact.strip()}".encode("utf-8")).hexdigest()


def _parse_json(text: str) -> Optional[dict[str, Any]]:
    """Tolerant JSON extraction: handles ```json fences and surrounding prose.

    Free / open models on OpenRouter frequently ignore JSON mode and wrap the
    object in markdown or commentary, so we strip fences and fall back to the
    outermost {...} span.
    """
    if not text:
        return None
    t = text.strip()
    if t.startswith("```"):
        t = re.sub(r"^```(?:json)?\s*", "", t)
        t = re.sub(r"\s*```$", "", t).strip()
    try:
        return json.loads(t)
    except Exception:
        pass
    start, end = t.find("{"), t.rfind("}")
    if 0 <= start < end:
        try:
            return json.loads(t[start:end + 1])
        except Exception:
            return None
    return None


# Substrings that indicate a transient/retryable provider error.
_RETRYABLE = ("rate", "429", "timeout", "timed out", "temporarily",
              "overloaded", "503", "502", "500", "connection")


class SingleFactGenerator:
    """Generates one single-fact (question, answer) pair per evidence statement."""

    def __init__(
        self,
        backend: str = "openai",
        model: Optional[str] = None,
        *,
        temperature: float = 0.0,
        seed: int = 42,
        max_tokens: int = 256,
        cache_path: Optional[Path] = None,
        use_cache: bool = True,
        max_retries: int = 5,
        backoff_base: float = 2.0,
        request_interval: float = 0.0,
        request_timeout: float = 60.0,
    ) -> None:
        from .config import resolve_model  # local import avoids cycle at import
        self.model = resolve_model(model)
        self.temperature = temperature
        self.seed = seed
        self.max_tokens = max_tokens
        self.use_cache = use_cache
        self.max_retries = max_retries
        self.backoff_base = backoff_base
        # Minimum seconds between API calls. On free tiers, pacing under the
        # per-minute limit avoids 429 storms that would otherwise burn the
        # per-DAY quota on wasted retries.
        self.request_interval = request_interval
        self._last_call = 0.0
        self.cache_path = Path(cache_path) if cache_path else None
        self._cache: dict[str, dict[str, Any]] = {}
        self._cache_write_warned = False

        # Resolve the effective backend. Fall back to heuristic when openai is
        # requested but no key is available, with a loud, actionable warning.
        requested = (backend or "openai").lower()
        has_key = bool(os.environ.get("OPENAI_API_KEY"))
        if requested == "openai" and not has_key:
            log.warning(
                "single_fact.no_api_key_fallback_heuristic",
                detail="OPENAI_API_KEY unset; generating DEGRADED heuristic "
                       "single-fact controls. Set the key (or single_fact.backend) "
                       "for publication-quality questions.",
            )
            self.backend = "heuristic"
        else:
            self.backend = requested

        self._client = None
        if self.backend == "openai":
            from openai import OpenAI  # lazy import
            # max_retries=0: our _chat_with_retry owns backoff, so the SDK must
            # not add a second, compounding retry layer on top of it.
            # timeout: free/overloaded providers can leave a socket open
            # indefinitely; without this a single stalled call hangs the whole
            # run. On timeout the SDK raises and _chat_with_retry retries it.
            self._client = OpenAI(
                api_key=os.environ["OPENAI_API_KEY"],
                base_url=os.environ.get("OPENAI_BASE_URL"),
                max_retries=0,
                timeout=request_timeout,
            )

        if self.use_cache and self.cache_path and self.cache_path.exists():
            try:
                for line in self.cache_path.read_text(
                        encoding="utf-8").splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    rec = json.loads(line)
                    self._cache[rec["key"]] = rec["value"]
                log.info("single_fact.cache_loaded", n=len(self._cache))
            except OSError as e:
                log.warning("single_fact.cache_read_failed", error=str(e))

    # ---- public API ------------------------------------------------------
    def generate(
        self, fact: str, source: str, published_at: Optional[str], family: str
    ) -> Optional[dict[str, Any]]:
        """Return {question, answer, answer_type, generator, grounded} or None."""
        fact = (fact or "").strip()
        if not fact or family not in _FAMILY_INSTRUCTIONS:
            return None

        key = _cache_key(fact, family)
        if self.use_cache and key in self._cache:
            return self._cache[key]

        if self.backend == "openai":
            out = self._generate_openai(fact, source, published_at, family)
        else:
            out = self._generate_heuristic(fact, source, published_at, family)

        if out is not None and self.use_cache:
            self._cache[key] = out
            self._append_cache(key, out)
        return out

    # ---- backends --------------------------------------------------------
    def _generate_openai(
        self, fact: str, source: str, published_at: Optional[str], family: str
    ) -> Optional[dict[str, Any]]:
        user = (
            f"STATEMENT: {fact}\n"
            f"SOURCE: {source}\n"
            f"PUBLISHED_AT: {published_at or 'unknown'}\n\n"
            f"{_FAMILY_INSTRUCTIONS[family]}"
        )
        payload = self._chat_with_retry(user, family)
        if payload is None:
            return None

        q = str(payload.get("question", "")).strip()
        a = str(payload.get("answer", "")).strip()
        if not q or not a:
            return None
        return self._finalize(q, a, family, fact, generator="openai")

    def _chat_with_retry(
        self, user: str, family: str
    ) -> Optional[dict[str, Any]]:
        """Call the chat API with backoff; degrade unsupported params gracefully.

        Tries JSON mode + seed first, then drops them if the provider rejects
        them (common for free/open models). Retries transient errors (429/5xx)
        with exponential backoff, honoring Retry-After when present.
        """
        base = dict(
            model=self.model,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            messages=[
                {"role": "system", "content": _SYS_PROMPT},
                {"role": "user", "content": user},
            ],
        )
        variants = [
            {**base, "seed": self.seed,
             "response_format": {"type": "json_object"}},
            {**base, "response_format": {"type": "json_object"}},
            base,
        ]
        last_err = "unknown"
        for kwargs in variants:
            for attempt in range(self.max_retries):
                try:
                    self._pace()
                    resp = self._client.chat.completions.create(**kwargs)
                    parsed = _parse_json(resp.choices[0].message.content or "")
                    if parsed is not None:
                        return parsed
                    last_err = "unparseable_response"
                    break  # try a simpler variant
                except Exception as e:
                    last_err = str(e)
                    if any(s in last_err.lower() for s in _RETRYABLE):
                        wait = self._retry_after(e) or self.backoff_base ** attempt
                        log.info("single_fact.retry", family=family,
                                 attempt=attempt, wait=round(wait, 1))
                        time.sleep(min(wait, 60.0))
                        continue
                    break  # non-retryable (e.g. unsupported param) -> next variant
        log.warning("single_fact.openai_failed", family=family,
                    error=str(last_err)[:200])
        return None

    def _pace(self) -> None:
        """Throttle to at most one call per request_interval seconds."""
        if self.request_interval <= 0:
            return
        delta = time.time() - self._last_call
        if delta < self.request_interval:
            time.sleep(self.request_interval - delta)
        self._last_call = time.time()

    @staticmethod
    def _retry_after(err: Exception) -> Optional[float]:
        """Extract a Retry-After hint (relative seconds) from an API error.

        Only the HTTP ``Retry-After`` header is relative seconds. We deliberately
        ignore ``x-ratelimit-reset`` because providers express it as an absolute
        epoch timestamp (seconds or ms), which is meaningless as a sleep length.
        """
        resp = getattr(err, "response", None)
        headers = getattr(resp, "headers", None) or {}
        if hasattr(headers, "get"):
            val = headers.get("retry-after") or headers.get("Retry-After")
            if val:
                try:
                    return max(0.0, float(val))
                except (TypeError, ValueError):
                    return None
        return None

    def _generate_heuristic(
        self, fact: str, source: str, published_at: Optional[str], family: str
    ) -> Optional[dict[str, Any]]:
        if family == "entity":
            ent = self._first_entity(fact)
            if not ent:
                return None
            blanked = fact.replace(ent, "_____", 1)
            q = f'According to {source}, fill in the blank: "{blanked}"'
            return self._finalize(q, ent, family, fact, generator="heuristic")

        if family == "date":
            if not published_at:
                return None
            date = published_at.split("T")[0]
            q = (f'On what date did {source} report the following? "{fact}" '
                 f"(Answer with the publication date.)")
            return self._finalize(q, date, family, fact, generator="heuristic",
                                  grounded=False)

        if family == "yesno":
            q = (f"Is the following statement, as reported by {source}, "
                 f'accurate? "{fact}"')
            return self._finalize(q, "Yes", family, fact, generator="heuristic",
                                  grounded=False)
        return None

    # ---- helpers ---------------------------------------------------------
    @staticmethod
    def _first_entity(text: str) -> Optional[str]:
        # Skip a leading capitalized word only if it starts the sentence and is
        # a common function word; otherwise take the first Capitalized run.
        for m in _ENTITY_RE.finditer(text):
            cand = m.group(1).strip()
            if len(cand) >= 3:
                return cand
        return None

    def _finalize(
        self, question: str, answer: str, family: str, fact: str,
        *, generator: str, grounded: Optional[bool] = None,
    ) -> dict[str, Any]:
        if grounded is None:
            # entity/date answers should be verifiable against the fact text
            grounded = answer.lower() in fact.lower() if family != "yesno" else True
        return {
            "question": question,
            "answer": answer,
            "answer_type": family,
            "generator": generator,
            "grounded": bool(grounded),
        }

    def _append_cache(self, key: str, value: dict[str, Any]) -> None:
        # Best-effort persistence: the on-disk cache only saves cost on re-runs,
        # so a write failure (e.g. a flaky bind-mount) must never abort Phase 2.
        # The in-memory cache still de-dups within the current run.
        if not self.cache_path:
            return
        try:
            # Avoid mkdir on an existing dir: on virtiofs bind-mounts it
            # invalidates the dentry and breaks the open() that follows.
            if not self.cache_path.parent.exists():
                self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            with self.cache_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"key": key, "value": value},
                                    ensure_ascii=False) + "\n")
        except OSError as e:
            if not self._cache_write_warned:
                log.warning("single_fact.cache_write_disabled", error=str(e))
                self._cache_write_warned = True
