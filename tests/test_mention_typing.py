# tests/test_mention_typing.py
from graphrag_eval.phase3_kg.mention_typing import (
    SPACY_TO_COARSE,
    type_surface,
)


def test_label_map_stays_within_ontology_types():
    allowed = {"PERSON", "ORG", "GPE", "LOC", "EVENT", "PRODUCT",
               "WORK_OF_ART", "MISC"}
    assert set(SPACY_TO_COARSE.values()) <= allowed


def test_exact_normalized_match():
    spans = {"barack obama": "PERSON", "white house": "LOC"}
    assert type_surface("Barack Obama", spans) == "PERSON"


def test_containment_match():
    spans = {"apple inc": "ORG"}
    assert type_surface("Apple", spans) == "ORG"           # surface ⊂ span
    assert type_surface("Apple Inc. shares", spans) == "ORG"  # span ⊂ surface


def test_fallback_to_misc():
    assert type_surface("hydrogel", {"acme": "ORG"}) == "MISC"
    assert type_surface("", {"acme": "ORG"}) == "MISC"
