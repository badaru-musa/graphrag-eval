# src/graphrag_eval/phase3_kg/er_fuzzy.py
"""Fuzzy ER using rapidfuzz.token_set_ratio with same-type blocking."""
from __future__ import annotations
from collections import defaultdict
from rapidfuzz import fuzz, process
from .er_naive import _normalize


def resolve(mentions: list[dict], tau_f: int = 90) -> dict[str, str]:
    by_type: dict[str, list[dict]] = defaultdict(list)
    for m in mentions:
        by_type[m["type"]].append(m)

    out: dict[str, str] = {}
    counters: dict[str, int] = defaultdict(int)

    for etype, group in by_type.items():
        # Sort longest-first so canonical chosen is the most informative surface
        group_sorted = sorted(group, key=lambda x: -len(x["surface"]))
        canon_surfaces: list[str] = []
        canon_ids: list[str] = []
        for m in group_sorted:
            norm = _normalize(m["surface"])
            if canon_surfaces:
                match = process.extractOne(
                    norm, canon_surfaces,
                    scorer=fuzz.token_set_ratio, score_cutoff=tau_f,
                )
                if match is not None:
                    _, _, idx = match
                    out[m["mention_id"]] = canon_ids[idx]
                    continue
            counters[etype] += 1
            cid = f"E::{etype}::{counters[etype]:06d}"
            canon_surfaces.append(norm)
            canon_ids.append(cid)
            out[m["mention_id"]] = cid
    return out
