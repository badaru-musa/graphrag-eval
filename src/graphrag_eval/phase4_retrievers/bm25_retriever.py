# src/graphrag_eval/phase4_retrievers/bm25_retriever.py
"""BM25 retriever using rank_bm25, persisted to disk for reuse."""
from __future__ import annotations
import pickle, re
from pathlib import Path
from rank_bm25 import BM25Okapi

_TOKEN = re.compile(r"\b\w+\b")


def _tokenize(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN.findall(text)]


class BM25Retriever:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.bm25: BM25Okapi | None = None
        self.chunk_ids: list[str] = []

    def fit(self, chunk_ids: list[str], texts: list[str]) -> None:
        tokenized = [_tokenize(t) for t in texts]
        self.bm25 = BM25Okapi(tokenized, k1=self.k1, b=self.b)
        self.chunk_ids = chunk_ids

    def search(self, query: str, top_k: int = 10) -> list[tuple[str, float]]:
        assert self.bm25 is not None, "fit() first"
        scores = self.bm25.get_scores(_tokenize(query))
        idx = scores.argsort()[::-1][:top_k]
        return [(self.chunk_ids[i], float(scores[i])) for i in idx]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            pickle.dump({"k1": self.k1, "b": self.b,
                         "bm25": self.bm25, "chunk_ids": self.chunk_ids}, f)

    @classmethod
    def load(cls, path: Path) -> "BM25Retriever":
        with path.open("rb") as f:
            d = pickle.load(f)
        r = cls(k1=d["k1"], b=d["b"])
        r.bm25, r.chunk_ids = d["bm25"], d["chunk_ids"]
        return r
