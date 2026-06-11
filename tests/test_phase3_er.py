# tests/test_phase3_er.py
from graphrag_eval.phase3_kg.er_naive import resolve as naive_resolve
from graphrag_eval.phase3_kg.er_fuzzy import resolve as fuzzy_resolve
from graphrag_eval.phase3_kg.er_embedding import resolve as embedding_resolve
import numpy as np


def _mentions(*surfaces):
    return [{"mention_id": f"m{i}", "surface": s, "type": "MISC"}
            for i, s in enumerate(surfaces)]


def test_naive_exact_match():
    mentions = _mentions("Apple Inc.", "apple inc.", "Google")
    m2c = naive_resolve(mentions)
    # "Apple Inc." and "apple inc." normalize to the same form
    assert m2c["m0"] == m2c["m1"]
    assert m2c["m0"] != m2c["m2"]


def test_naive_different_types_no_merge():
    mentions = [
        {"mention_id": "a", "surface": "Paris", "type": "GPE"},
        {"mention_id": "b", "surface": "Paris", "type": "PERSON"},
    ]
    m2c = naive_resolve(mentions)
    assert m2c["a"] != m2c["b"]


def test_fuzzy_high_tau_no_merge():
    mentions = _mentions("Barack Obama", "Michelle Obama")
    m2c = fuzzy_resolve(mentions, tau_f=95)
    assert m2c["m0"] != m2c["m1"]


def test_fuzzy_low_tau_merges():
    mentions = _mentions("Barack Obama", "Barack H. Obama")
    m2c = fuzzy_resolve(mentions, tau_f=70)
    assert m2c["m0"] == m2c["m1"]


def test_embedding_er_uses_precomputed_vectors():
    mentions = _mentions("Apple Inc", "Apple Incorporated", "Google")
    vectors = {
        "m0": np.array([1.0, 0.0], dtype=np.float32),
        "m1": np.array([0.99, 0.01], dtype=np.float32),
        "m2": np.array([0.0, 1.0], dtype=np.float32),
    }
    result = embedding_resolve(
        mentions,
        encoder=None,
        tau_e=0.9,
        require_token_overlap=True,
        embedding_by_id=vectors,
    )
    assert result["m0"] == result["m1"]
    assert result["m0"] != result["m2"]
