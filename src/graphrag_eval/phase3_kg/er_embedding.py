# src/graphrag_eval/phase3_kg/er_embedding.py
"""Embedding-based ER with type + token blocking, then cosine threshold tau_e."""
from __future__ import annotations
from collections import defaultdict
from typing import Any
import numpy as np
from .er_naive import _normalize


def _tokens(s: str) -> set[str]:
    return set(_normalize(s).split())


def resolve(
    mentions: list[dict],
    encoder: Any,
    tau_e: float = 0.86,
    require_token_overlap: bool = True,
    embedding_by_id: dict[str, np.ndarray] | None = None,
) -> dict[str, str]:
    by_type: dict[str, list[dict]] = defaultdict(list)
    for m in mentions:
        by_type[m["type"]].append(m)

    out: dict[str, str] = {}
    counters: dict[str, int] = defaultdict(int)

    for etype, group in by_type.items():
        if not group:
            continue
        if embedding_by_id is None:
            surfaces = [m["surface"] for m in group]
            embs = encoder.encode(surfaces, normalize_embeddings=True,
                                  convert_to_numpy=True, batch_size=64)
        else:
            embs = np.asarray(
                [embedding_by_id[m["mention_id"]] for m in group],
                dtype=np.float32,
            )
        canon_embs: list[np.ndarray] = []
        canon_tokens: list[set[str]] = []
        canon_ids:   list[str] = []
        token_to_canon: dict[str, set[int]] = defaultdict(set)

        for i, m in enumerate(group):
            vec = embs[i]
            tok = _tokens(m["surface"])
            best_idx, best_sim = -1, -1.0
            if require_token_overlap:
                candidates: set[int] = set()
                for token in tok:
                    candidates.update(token_to_canon[token])
            else:
                candidates = set(range(len(canon_embs)))
            for j in candidates:
                cvec = canon_embs[j]
                sim = float(np.dot(vec, cvec))   # already normalized
                if sim > best_sim:
                    best_sim, best_idx = sim, j
            if best_idx >= 0 and best_sim >= tau_e:
                out[m["mention_id"]] = canon_ids[best_idx]
            else:
                counters[etype] += 1
                cid = f"E::{etype}::{counters[etype]:06d}"
                canon_embs.append(vec)
                canon_tokens.append(tok)
                canon_ids.append(cid)
                for token in tok:
                    token_to_canon[token].add(len(canon_ids) - 1)
                out[m["mention_id"]] = cid
    return out
