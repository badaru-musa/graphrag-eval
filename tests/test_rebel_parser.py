# tests/test_rebel_parser.py
from graphrag_eval.phase3_kg.extractor_rebel import Triple, _parse_rebel


def test_single_triplet():
    out = "<s><triplet> Apple <subj> Cupertino <obj> headquarters location </s>"
    assert _parse_rebel(out) == [
        Triple("Apple", "headquarters location", "Cupertino")
    ]


def test_multiple_triplets_same_head():
    # REBEL continues triples sharing one head with <subj> ... <obj> ... pairs
    # WITHOUT a new <triplet> marker — the pre-fix parser concatenated these
    # into one garbage triple ("rel1 rel2", "tail1 tail2").
    out = ("<s><triplet> Punta Cana <subj> Higuey <obj> located in the "
           "administrative territorial entity <subj> Dominican Republic "
           "<obj> country </s>")
    assert _parse_rebel(out) == [
        Triple("Punta Cana", "located in the administrative territorial entity",
               "Higuey"),
        Triple("Punta Cana", "country", "Dominican Republic"),
    ]


def test_multiple_triplet_groups():
    out = ("<s><triplet> Alice <subj> Acme <obj> employer "
           "<triplet> Acme <subj> Berlin <obj> headquarters location </s>")
    assert _parse_rebel(out) == [
        Triple("Alice", "employer", "Acme"),
        Triple("Acme", "headquarters location", "Berlin"),
    ]


def test_incomplete_tail_is_dropped():
    out = "<s><triplet> Apple <subj> <obj> headquarters location </s>"
    assert _parse_rebel(out) == []
