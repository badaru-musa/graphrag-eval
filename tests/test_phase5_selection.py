import numpy as np
import pandas as pd

from graphrag_eval.phase5_eval.stratified_run import (
    _aggregate_results,
    _reader_qids,
)


def test_reader_limit_is_deterministic_and_bounded():
    queries = [
        {
            "qid": f"q{i}",
            "question_type": "single_fact" if i % 2 else "comparison_query",
            "evidence_list": [],
        }
        for i in range(20)
    ]
    first = _reader_qids(queries, limit=7, seed=42)
    second = _reader_qids(queries, limit=7, seed=42)
    assert first == second
    assert len(first) == 7


def test_aggregate_uses_all_retrieval_rows():
    retrieval = pd.DataFrame([
        {
            "qid": f"q{i}",
            "retriever": "dense",
            "stratum": "comparison",
            "recall_at_10": float(i < 3),
            "mrr": 0.5,
            "ndcg_at_10": 0.25,
            "latency_ms": float(i + 1),
        }
        for i in range(4)
    ])
    qa = retrieval.iloc[:2].assign(
        em=[1.0, 0.0],
        f1=[1.0, 0.5],
        abstention_accuracy=[np.nan, np.nan],
        reader_error=[False, True],
    )

    result = _aggregate_results(retrieval, qa).iloc[0]

    assert result["recall_at_10"] == 0.75
    assert result["n_retrieval"] == 4
    assert result["n_retrieval_scored"] == 4
    assert result["n_reader"] == 2
    assert result["reader_errors"] == 1
