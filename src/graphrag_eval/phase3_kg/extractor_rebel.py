# src/graphrag_eval/phase3_kg/extractor_rebel.py
"""REBEL-based triplet extractor (Babelscape/rebel-large)."""
from __future__ import annotations
from dataclasses import dataclass
import os

# Bumped whenever the linearization decoding below changes; part of the phase-3
# base-cache fingerprint so stale extractions are never silently reused.
PARSER_VERSION = 2


@dataclass(frozen=True, slots=True)
class Triple:
    head: str
    rel:  str
    tail: str


def _parse_rebel(output: str) -> list[Triple]:
    """Decode REBEL's linearized output (official model-card semantics).

    The format is ``<triplet> HEAD <subj> TAIL <obj> REL`` where additional
    triples sharing the same HEAD continue as ``<subj> TAIL2 <obj> REL2``
    without a new ``<triplet>`` marker — so a triple must be flushed on every
    ``<subj>``/``<triplet>`` boundary, not only on ``<triplet>``.
    """
    triples: list[Triple] = []
    h = r = t = ""
    current = None

    def _complete() -> Triple | None:
        if h.strip() and r.strip() and t.strip():
            return Triple(h.strip(), r.strip(), t.strip())
        return None

    for tok in output.replace("<s>", "").replace("</s>", "").replace("<pad>", "").split():
        if tok == "<triplet>":
            if (done := _complete()) is not None:
                triples.append(done)
            h, r, t, current = "", "", "", "h"
        elif tok == "<subj>":
            if (done := _complete()) is not None:
                triples.append(done)
            r, t, current = "", "", "t"
        elif tok == "<obj>":
            r, current = "", "r"
        else:
            if current == "h":
                h += " " + tok
            elif current == "t":
                t += " " + tok
            elif current == "r":
                r += " " + tok
    if (done := _complete()) is not None:
        triples.append(done)
    return triples


class RebelExtractor:
    def __init__(self, model_name: str = "Babelscape/rebel-large",
                 max_length: int = 256, num_beams: int = 3,
                 device: str | None = None):
        self.model_name = model_name
        self.max_length, self.num_beams = max_length, num_beams
        url = os.environ.get("REBEL_SERVICE_URL", "").strip()
        self.service_url = url.rstrip("/") if url else None
        self._health: dict | None = None
        self.device = device
        self.tok = None
        self.model = None

        if self.service_url:
            self._check_health()
        else:
            import torch
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

            self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
            self.tok = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(self.device)
            self.model.eval()

    def _check_health(self) -> None:
        import httpx

        try:
            response = httpx.get(f"{self.service_url}/health", timeout=5.0)
            response.raise_for_status()
            health = response.json()
            if health.get("model") != self.model_name:
                raise RuntimeError(
                    f"REBEL server model is {health.get('model')!r}, "
                    f"but {self.model_name!r} was requested"
                )
            required = os.environ.get("REBEL_REQUIRE_DEVICE", "").strip()
            if required and health.get("device") != required:
                raise RuntimeError(
                    f"REBEL server device is {health.get('device')!r}, "
                    f"but {required!r} is required"
                )
            self._health = health
        except Exception as exc:
            raise RuntimeError(
                f"REBEL service at {self.service_url!r} is unavailable. "
                f"Start it with `make rebel-server`. Underlying error: {exc}"
            ) from exc

    def health(self) -> dict:
        if self._health is not None:
            return dict(self._health)
        return {"status": "ok", "model": self.model_name, "device": self.device}

    def extract(self, texts: list[str]) -> list[list[Triple]]:
        if self.service_url:
            import httpx

            response = httpx.post(
                f"{self.service_url}/extract",
                json={
                    "model": self.model_name,
                    "texts": texts,
                    "max_length": self.max_length,
                    "num_beams": self.num_beams,
                },
                timeout=900.0,
            )
            response.raise_for_status()
            return [_parse_rebel(text) for text in response.json()["outputs"]]

        import torch

        enc = self.tok(texts, return_tensors="pt", truncation=True,
                       padding=True, max_length=self.max_length).to(self.device)
        with torch.inference_mode():
            out = self.model.generate(
                **enc, max_length=self.max_length, num_beams=self.num_beams,
                length_penalty=1.0, early_stopping=True,
            )
        decoded = self.tok.batch_decode(out, skip_special_tokens=False)
        return [_parse_rebel(d) for d in decoded]
