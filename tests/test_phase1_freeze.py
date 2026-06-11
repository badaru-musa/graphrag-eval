# tests/test_phase1_freeze.py
from graphrag_eval.utils.hashing import sha256_json


def test_sha256_json_deterministic():
    obj = {"a": 1, "b": [2, 3]}
    assert sha256_json(obj) == sha256_json(obj)


def test_sha256_json_order_independent():
    a = {"x": 1, "y": 2}
    b = {"y": 2, "x": 1}
    assert sha256_json(a) == sha256_json(b)
