# src/graphrag_eval/phase4_retrievers/dense_retriever.py
"""Dense retriever: bge-small-en-v1.5 cosine over chunk embeddings."""
from __future__ import annotations
import numpy as np
from pathlib import Path
from ..utils.embed_client import EmbedClient


class DenseRetriever:
    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5"):
        self.encoder = EmbedClient(model_name)
        self.chunk_ids: list[str] = []
        self.matrix: np.ndarray | None = None    # (N, 384), L2-normalized

    def fit(self, chunk_ids: list[str], texts: list[str], batch_size: int = 64) -> None:
        embs = self.encoder.encode(texts, normalize_embeddings=True,
                                    batch_size=batch_size, convert_to_numpy=True,
                                    show_progress_bar=True)
        self.chunk_ids, self.matrix = chunk_ids, embs.astype(np.float32)

    def search(self, query: str, top_k: int = 10) -> list[tuple[str, float]]:
        q = self.encoder.encode([query], normalize_embeddings=True,
                                 convert_to_numpy=True)[0].astype(np.float32)
        sims = self.matrix @ q
        idx = sims.argsort()[::-1][:top_k]
        return [(self.chunk_ids[i], float(sims[i])) for i in idx]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, matrix=self.matrix, ids=np.asarray(self.chunk_ids))

    @classmethod
    def load(cls, path: Path, model_name: str) -> "DenseRetriever":
        d = np.load(path, allow_pickle=True)
        r = cls(model_name=model_name)
        r.matrix, r.chunk_ids = d["matrix"], d["ids"].tolist()
        return r
