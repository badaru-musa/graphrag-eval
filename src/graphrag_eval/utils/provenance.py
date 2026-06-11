"""Gold-evidence alignment helpers shared by tuning and evaluation."""
from __future__ import annotations

import re
from collections import defaultdict
from typing import Iterable

_SPACE = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    return _SPACE.sub(" ", str(text or "")).strip().lower()


def document_id_from_chunk_id(chunk_id: str) -> str:
    return chunk_id.rsplit("::c", 1)[0] if "::c" in chunk_id else chunk_id


def chunks_by_document(
    chunks: Iterable[tuple[str, str]],
) -> dict[str, list[tuple[str, str]]]:
    out: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for chunk_id, text in chunks:
        out[document_id_from_chunk_id(chunk_id)].append((chunk_id, text))
    return dict(out)


def gold_chunk_ids(
    query: dict,
    by_document: dict[str, list[tuple[str, str]]],
) -> set[str]:
    """Map each evidence fact to the chunk containing it."""
    gold: set[str] = set()
    evidence_rows = query.get("evidence_list")
    if evidence_rows is None:
        evidence_rows = []
    for evidence in evidence_rows:
        doc_id = evidence.get("url") or evidence.get("source_url")
        if not doc_id:
            continue
        candidates = by_document.get(doc_id, [])
        fact = normalize_text(evidence.get("fact", ""))
        matched = {
            chunk_id
            for chunk_id, text in candidates
            if fact and fact in normalize_text(text)
        }
        if matched:
            gold.update(matched)
        elif candidates:
            # Some evidence sentences cross a chunk boundary. Retain document
            # provenance rather than silently assigning an empty gold set.
            gold.update(chunk_id for chunk_id, _ in candidates)
    return gold
