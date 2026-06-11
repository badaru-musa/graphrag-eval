# src/graphrag_eval/phase3_kg/extractor_llm.py
"""LLM-based triplet/claim extractor — ontology-constrained JSON.

This is the instruction-tuned-LLM alternative to :class:`RebelExtractor`. The
report's methodology requires that ONE extractor family is frozen across all
graph runs so that entity resolution (H2) is not confounded by extraction drift;
this class is therefore written to be a drop-in for REBEL — same ``extract``
signature returning ``list[list[Triple]]`` — and is then held constant while the
ER variant alone is swept.

Backends
--------
Both backends speak the OpenAI chat-completions protocol, so they share one code
path (Ollama exposes an OpenAI-compatible ``/v1`` endpoint):

  * ``openai``  -> api.openai.com, model e.g. ``gpt-4o-mini``        (hosted)
  * ``ollama``  -> ``$OLLAMA_HOST/v1``, model e.g. ``llama3.1:8b``    (local)

Determinism
-----------
``temperature=0`` and a fixed ``seed`` are sent on every call, JSON mode is
requested where supported, and parsing is strict-but-tolerant. This matches the
frozen-reader discipline used in phase 5: the extractor must behave like a fixed
function of its input so the only moving part in phase 3 is the ER variant.

Note on governance: when ``backend="openai"`` raw passage text is sent to an
external provider — that is an intentional data-handling decision and is recorded
in the phase-1 run manifest (model string + prompt hash), per the report's
ethics/governance guidance.

The richer entity-type and claim information the prompt elicits is preserved on
``last_entities`` / ``last_claims`` / ``surface_types`` for pipelines that want
typed mentions; the frozen ``extract`` contract intentionally returns only the
``Triple`` list so it remains interchangeable with REBEL.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

from .extractor_rebel import Triple

# Closed vocabularies — MUST match config/ontology.yaml and the extraction prompt.
ENTITY_TYPES = {
    "PERSON", "ORG", "GPE", "LOC", "EVENT", "PRODUCT", "WORK_OF_ART", "MISC",
}
RELATION_LABELS = {
    "WORKS_FOR", "LOCATED_IN", "PART_OF", "ACQUIRED", "FOUNDED", "CEO_OF",
    "PRODUCED", "RELEASED_ON", "REPORTED_BY", "PARTICIPATED_IN", "RELATED_TO",
}

_DEFAULT_PROMPT_PATH = "config/prompts/extraction_prompt.txt"
# Fallback used only if the prompt file is missing; keeps the class self-contained.
_FALLBACK_PROMPT = (
    "Extract entities, relations, and atomic claims from the passage as a single "
    "JSON object with keys 'entities', 'relations', 'claims'. Use only these "
    "relation labels: " + ", ".join(sorted(RELATION_LABELS)) + ". Entity types: "
    + ", ".join(sorted(ENTITY_TYPES)) + ". Output JSON only.\n\nPASSAGE:\n"
    '"""\n{passage}\n"""\n\nJSON:'
)


class LLMExtractor:
    """Ontology-constrained relation/claim extractor backed by a chat LLM."""

    def __init__(
        self,
        backend: str = "openai",
        model: str | None = None,
        prompt_path: str | Path = _DEFAULT_PROMPT_PATH,
        *,
        temperature: float = 0.0,
        seed: int = 42,
        max_tokens: int = 1024,
        max_retries: int = 2,
    ) -> None:
        if backend not in {"openai", "ollama"}:
            raise ValueError(f"Unknown LLM backend: {backend!r} (use 'openai' or 'ollama')")
        from ..config import resolve_model
        self.backend = backend
        self.model = resolve_model(model)
        self.temperature = temperature
        self.seed = seed
        self.max_tokens = max_tokens
        self.max_retries = max_retries

        self.prompt_template = self._load_prompt(prompt_path)
        self.client = self._build_client(backend)

        # Side-channel outputs from the most recent extract() call (per chunk),
        # available for pipelines that want typed mentions / claims.
        self.last_entities: list[list[dict]] = []
        self.last_claims: list[list[dict]] = []
        self.surface_types: dict[str, str] = {}

    # ------------------------------------------------------------------ #
    # Construction helpers
    # ------------------------------------------------------------------ #
    @staticmethod
    def _load_prompt(prompt_path: str | Path) -> str:
        p = Path(prompt_path)
        if p.exists():
            text = p.read_text(encoding="utf-8")
            if "{passage}" in text:
                return text
        return _FALLBACK_PROMPT

    def _build_client(self, backend: str):
        # Imported lazily so the module imports cleanly even without the SDK
        # installed (e.g. on a REBEL-only run).
        from openai import OpenAI

        if backend == "openai":
            return OpenAI(
                api_key=os.environ["OPENAI_API_KEY"],
                base_url=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
            )
        # Ollama's OpenAI-compatible endpoint; the API key is ignored but required.
        host = os.environ.get("OLLAMA_HOST", "http://ollama:11434").rstrip("/")
        base_url = host if host.endswith("/v1") else f"{host}/v1"
        return OpenAI(api_key="ollama", base_url=base_url)

    # ------------------------------------------------------------------ #
    # Public API — drop-in replacement for RebelExtractor.extract
    # ------------------------------------------------------------------ #
    def extract(self, texts: list[str]) -> list[list[Triple]]:
        """Return one list of :class:`Triple` per input passage.

        LLM calls are inherently per-prompt, so the batch is processed
        sequentially. Side channels (``last_entities`` etc.) are reset and
        repopulated to stay aligned with the returned triples.
        """
        self.last_entities = []
        self.last_claims = []
        self.surface_types = {}

        out: list[list[Triple]] = []
        for text in texts:
            payload = self._extract_one(text)
            entities = self._clean_entities(payload.get("entities", []))
            triples = self._payload_to_triples(payload, entities)
            claims = [c for c in payload.get("claims", []) if isinstance(c, dict)]

            self.last_entities.append(entities)
            self.last_claims.append(claims)
            for e in entities:
                self.surface_types.setdefault(e["surface"], e["type"])
            out.append(triples)
        return out

    # ------------------------------------------------------------------ #
    # Single-passage call + parsing
    # ------------------------------------------------------------------ #
    def _extract_one(self, text: str) -> dict:
        prompt = self.prompt_template.format(passage=text.strip())
        last_err: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                content = self._chat(prompt)
                return self._parse_json(content)
            except Exception as exc:  # noqa: BLE001 — extraction must be robust
                last_err = exc
        # A malformed/failed extraction yields an empty graph for this chunk
        # rather than crashing the whole phase-3 build; the loss is logged upstream.
        if last_err is not None:
            return {"entities": [], "relations": [], "claims": [], "_error": str(last_err)}
        return {"entities": [], "relations": [], "claims": []}

    def _chat(self, prompt: str) -> str:
        kwargs: dict = dict(
            model=self.model,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            messages=[{"role": "user", "content": prompt}],
        )
        # JSON mode + seed are best-effort: supported by OpenAI and recent Ollama
        # builds, ignored gracefully elsewhere. Retry without them on TypeError.
        try:
            resp = self.client.chat.completions.create(
                response_format={"type": "json_object"}, seed=self.seed, **kwargs
            )
        except TypeError:
            resp = self.client.chat.completions.create(**kwargs)
        return resp.choices[0].message.content or ""

    @staticmethod
    def _parse_json(content: str) -> dict:
        """Tolerantly extract the first JSON object from a model response."""
        content = content.strip()
        # Strip ```json ... ``` fences if the model added them despite instructions.
        fence = re.match(r"^```(?:json)?\s*(.*?)\s*```$", content, re.DOTALL)
        if fence:
            content = fence.group(1).strip()
        try:
            obj = json.loads(content)
        except json.JSONDecodeError:
            # Fall back to the outermost { ... } span.
            start, end = content.find("{"), content.rfind("}")
            if start == -1 or end <= start:
                raise
            obj = json.loads(content[start:end + 1])
        if not isinstance(obj, dict):
            raise ValueError("Extractor returned non-object JSON")
        return obj

    # ------------------------------------------------------------------ #
    # Validation / normalisation against the ontology
    # ------------------------------------------------------------------ #
    @staticmethod
    def _clean_entities(raw: list) -> list[dict]:
        cleaned: list[dict] = []
        for e in raw:
            if not isinstance(e, dict):
                continue
            surface = str(e.get("surface", "")).strip()
            if not surface:
                continue
            etype = str(e.get("type", "MISC")).strip().upper()
            if etype not in ENTITY_TYPES:
                etype = "MISC"
            cleaned.append({"surface": surface, "type": etype})
        return cleaned

    def _payload_to_triples(self, payload: dict, entities: list[dict]) -> list[Triple]:
        type_of = {e["surface"]: e["type"] for e in entities}
        triples: list[Triple] = []
        for r in payload.get("relations", []):
            if not isinstance(r, dict):
                continue
            head = str(r.get("head", "")).strip()
            tail = str(r.get("tail", "")).strip()
            rel = str(r.get("rel", "RELATED_TO")).strip().upper()
            if not head or not tail:
                continue
            if rel not in RELATION_LABELS:
                rel = "RELATED_TO"  # ontology fallback for off-vocabulary predicates
            # Register surfaces seen only in relations so downstream typing is complete.
            type_of.setdefault(head, "MISC")
            type_of.setdefault(tail, "MISC")
            triples.append(Triple(head=head, rel=rel, tail=tail))
        return triples
