# tests/test_phase5_metrics.py
import math
from graphrag_eval.phase5_eval.metrics import (
    recall_at_k, mrr, ndcg_at_k, exact_match, token_f1
)


def test_recall_at_k_perfect():
    assert recall_at_k(["a", "b", "c"], {"a", "b"}, k=2) == 1.0


def test_recall_at_k_zero():
    assert recall_at_k(["x", "y"], {"a"}, k=2) == 0.0


def test_recall_at_k_partial():
    assert recall_at_k(["a", "x", "b"], {"a", "b"}, k=3) == 1.0
    assert recall_at_k(["a", "x", "b"], {"a", "b"}, k=1) == 0.5


def test_mrr_first_hit():
    assert mrr(["a", "b", "c"], {"a"}) == 1.0


def test_mrr_second_hit():
    assert mrr(["x", "a", "c"], {"a"}) == 0.5


def test_mrr_no_hit():
    assert mrr(["x", "y"], {"a"}) == 0.0


def test_ndcg_perfect():
    assert ndcg_at_k(["a", "b"], {"a", "b"}, k=2) == 1.0


def test_ndcg_partial():
    score = ndcg_at_k(["x", "a"], {"a"}, k=2)
    assert score < 1.0 and score > 0.0


def test_exact_match():
    assert exact_match("The Eiffel Tower", "the eiffel tower") == 1.0
    assert exact_match("Paris", "London") == 0.0


def test_token_f1_perfect():
    assert token_f1("hello world", "hello world") == 1.0


def test_token_f1_partial():
    f1 = token_f1("hello world", "hello there")
    assert 0.0 < f1 < 1.0


def test_token_f1_zero():
    assert token_f1("foo bar", "baz qux") == 0.0


def test_duplicate_chunks_cannot_inflate_metrics():
    # Pre-fix, a duplicated gold chunk was double-counted by DCG and nDCG
    # exceeded 1.0 (observed 1.18 in the buggy hybrid runs).
    assert ndcg_at_k(["g", "g"], {"g"}, k=10) == 1.0
    assert ndcg_at_k(["g", "g", "x"], {"g"}, k=10) <= 1.0
    assert recall_at_k(["g", "g"], {"g", "h"}, k=2) == 0.5
    assert mrr(["x", "x", "g"], {"g"}) == 0.5  # dup "x" occupies one rank
