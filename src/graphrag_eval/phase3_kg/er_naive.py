# src/graphrag_eval/phase3_kg/er_naive.py
"""Naive ER: exact match on normalized surface form within same coarse type."""
from __future__ import annotations
import re, unicodedata
from collections import defaultdict


def _normalize(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).lower().strip()
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"[^a-z0-9 ]+", "", s)
    return s


def resolve(mentions: list[dict]) -> dict[str, str]:
    """
    mentions: [{"surface": str, "type": str, "mention_id": str}, ...]
    Returns mention_id -> canonical_id mapping.
    """
    buckets: dict[tuple[str, str], str] = {}
    out: dict[str, str] = {}
    counters: dict[str, int] = defaultdict(int)
    for m in mentions:
        key = (m["type"], _normalize(m["surface"]))
        if key not in buckets:
            counters[m["type"]] += 1
            buckets[key] = f"E::{m['type']}::{counters[m['type']]:06d}"
        out[m["mention_id"]] = buckets[key]
    return out
