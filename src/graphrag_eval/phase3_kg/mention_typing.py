# src/graphrag_eval/phase3_kg/mention_typing.py
"""Coarse entity typing for extracted mention surfaces via spaCy NER.

The ontology contract (config/ontology.yaml) requires every mention to carry one
of the coarse entity_types so that all three ER variants block within a type:

    naive:     exact-normalized match within type
    fuzzy:     token_set_ratio >= tau_f within type
    embedding: cos(e_a, e_b) >= tau_e AND type(a) == type(b)

REBEL emits untyped surfaces, so previously every mention was hardcoded MISC and
type blocking was vacuous. Here each chunk is NER-tagged once (en_core_web_sm,
pinned in the image) and every mention surface is typed against the spans
recognized in its OWN chunk — context-aware, unlike NER over a bare surface.
Surfaces with no matching span fall back to MISC, exactly as the ontology allows
("REBEL output is mapped here unless re-typed").
"""
from __future__ import annotations

from typing import Iterable

from .er_naive import _normalize

# Bumped whenever the typing logic or label mapping changes; part of the
# phase-3 base-cache fingerprint so stale typed mentions are never reused.
TYPER_VERSION = "spacy_en_core_web_sm:1"

# spaCy OntoNotes labels -> the ontology's coarse entity_types. Labels absent
# from this map (DATE, MONEY, NORP, CARDINAL, ...) deliberately fall to MISC:
# the ontology's closed type set must not grow implicitly.
SPACY_TO_COARSE: dict[str, str] = {
    "PERSON": "PERSON",
    "ORG": "ORG",
    "GPE": "GPE",
    "LOC": "LOC",
    "FAC": "LOC",          # facilities are non-GPE locations in this schema
    "EVENT": "EVENT",
    "PRODUCT": "PRODUCT",
    "WORK_OF_ART": "WORK_OF_ART",
}


def load_ner():
    """Load the pinned small English pipeline with only tok2vec + NER active."""
    import spacy

    return spacy.load(
        "en_core_web_sm",
        disable=["tagger", "parser", "attribute_ruler", "lemmatizer"],
    )


def chunk_entity_types(
    nlp, texts: Iterable[str], batch_size: int = 32
) -> list[dict[str, str]]:
    """NER-tag each chunk text; return one {normalized span -> coarse type} map per chunk."""
    out: list[dict[str, str]] = []
    for doc in nlp.pipe(texts, batch_size=batch_size):
        spans: dict[str, str] = {}
        for ent in doc.ents:
            coarse = SPACY_TO_COARSE.get(ent.label_)
            if coarse is None:
                continue
            spans.setdefault(_normalize(ent.text), coarse)
        out.append(spans)
    return out


def type_surface(surface: str, span_types: dict[str, str]) -> str:
    """Type one mention surface against the NER spans of its chunk.

    Exact normalized match first; then containment either way (REBEL surfaces
    and NER spans often differ by a determiner or a trailing token); MISC last.
    """
    s = _normalize(surface)
    if not s:
        return "MISC"
    hit = span_types.get(s)
    if hit is not None:
        return hit
    for span, coarse in span_types.items():
        if s in span or span in s:
            return coarse
    return "MISC"
