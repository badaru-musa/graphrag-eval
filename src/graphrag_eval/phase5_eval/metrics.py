# src/graphrag_eval/phase5_eval/metrics.py
"""Retrieval metrics (recall@k, MRR, nDCG@k) and QA metrics (EM, token-F1)."""
from __future__ import annotations
import math, re, string
from collections import Counter
from typing import Iterable


def _unique(ranked: Iterable[str]) -> list[str]:
    """Order-preserving dedupe. A retriever that returns the same chunk twice
    has retrieved it once; without this guard a duplicated gold chunk would be
    double-counted by DCG (observed nDCG@10 > 1.0 in the pre-fix hybrid runs).
    """
    seen: set[str] = set()
    out: list[str] = []
    for doc in ranked:
        if doc not in seen:
            seen.add(doc)
            out.append(doc)
    return out


def recall_at_k(ranked: list[str], gold: set[str], k: int) -> float:
    if not gold:
        return 0.0
    return len(set(_unique(ranked)[:k]) & gold) / len(gold)


def mrr(ranked: list[str], gold: set[str]) -> float:
    for i, doc in enumerate(_unique(ranked), start=1):
        if doc in gold:
            return 1.0 / i
    return 0.0


def ndcg_at_k(ranked: list[str], gold: set[str], k: int = 10) -> float:
    dcg = sum(1.0 / math.log2(i + 1)
              for i, d in enumerate(_unique(ranked)[:k], start=1) if d in gold)
    ideal = sum(1.0 / math.log2(i + 1)
                for i in range(1, min(len(gold), k) + 1))
    return dcg / ideal if ideal > 0 else 0.0


# ----- QA metrics (SQuAD/HotpotQA style) -----
def _normalize(s: str) -> str:
    s = s.lower()
    s = "".join(c for c in s if c not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def exact_match(pred: str, gold: str) -> float:
    return float(_normalize(pred) == _normalize(gold))


def token_f1(pred: str, gold: str) -> float:
    pt, gt = _normalize(pred).split(), _normalize(gold).split()
    if not pt or not gt:
        return float(pt == gt)
    common = Counter(pt) & Counter(gt)
    n_same = sum(common.values())
    if n_same == 0:
        return 0.0
    precision = n_same / len(pt)
    recall    = n_same / len(gt)
    return 2 * precision * recall / (precision + recall)
