# src/graphrag_eval/phase5_eval/reader.py
"""Frozen reader — answers questions from retrieved chunks.

The prompt is loaded from config/prompts/reader_prompt.txt — the file whose
sha256 the phase-1 manifest freezes — so the hashed artifact is the one that
actually governs generation. It demands the shortest exact answer span
(Yes/No, a name, a date) because the gold answers are short spans and EM/F1
against them is the primary QA metric; sentence-style answers score ~0 EM
regardless of correctness.
"""
from __future__ import annotations
import os
from pathlib import Path

from openai import OpenAI

_PROMPT_PATH = "config/prompts/reader_prompt.txt"

# Kept byte-for-byte in sync with the file; used only if the file is missing
# (the file is canonical — it is what phase 1 hashes into the manifest).
_FALLBACK_PROMPT = """You answer questions using ONLY the passages below.

Rules:
- Reply with ONLY the answer itself — no sentence, no explanation, no preamble, no punctuation after it.
- The answer is the shortest exact span that answers the question: a name, title, place, date, or number, copied verbatim from the passages whenever possible.
- For yes/no questions reply with exactly: Yes  or  No
- For questions about event order reply with exactly the requested term (e.g. before / after) or the entity/date asked for.
- If the passages do not contain the answer, reply with exactly: I don't know.

PASSAGES:
{ctx}

QUESTION: {q}
ANSWER:
"""


class FrozenReader:
    def __init__(self, model: str | None = None,
                 temperature: float = 0.0, max_tokens: int = 256,
                 prompt_path: str | Path = _PROMPT_PATH):
        from ..config import resolve_model
        self.client = OpenAI(api_key=os.environ["OPENAI_API_KEY"],
                              base_url=os.environ.get("OPENAI_BASE_URL"))
        self.model = resolve_model(model)
        self.t, self.max_tokens = temperature, max_tokens
        self.prompt = self._load_prompt(prompt_path)

    @staticmethod
    def _load_prompt(prompt_path: str | Path) -> str:
        p = Path(prompt_path)
        if p.exists():
            text = p.read_text(encoding="utf-8")
            if "{ctx}" in text and "{q}" in text:
                return text
        return _FALLBACK_PROMPT

    def answer(self, question: str, contexts: list[str]) -> str:
        ctx = "\n\n".join(f"[{i+1}] {c}" for i, c in enumerate(contexts))
        # .replace, not .format: passage text may contain literal braces.
        prompt = self.prompt.replace("{ctx}", ctx).replace("{q}", question)
        resp = self.client.chat.completions.create(
            model=self.model,
            temperature=self.t, max_tokens=self.max_tokens,
            messages=[{"role": "user", "content": prompt}],
        )
        return (resp.choices[0].message.content or "").strip()
