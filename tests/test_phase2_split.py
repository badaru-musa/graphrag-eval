# tests/test_phase2_split.py
from graphrag_eval.phase2_assemble import _quality_screen, _sample_corpus


def test_quarter_corpus_keeps_complete_evidence_only():
    articles = [{"url": f"http://example.com/{i}"} for i in range(8)]
    queries = [
        {
            "query": f"q{i}",
            "answer": "a",
            "question_type": "inference_query",
            "evidence_list": [{"url": f"http://example.com/{i}"}],
        }
        for i in range(8)
    ]
    sampled_articles, sampled_queries = _sample_corpus(
        articles, queries, fraction=0.25, seed=42
    )
    sampled_urls = {a["url"] for a in sampled_articles}
    assert len(sampled_articles) == 2
    assert sampled_queries
    assert all(
        {e["url"] for e in q["evidence_list"]} <= sampled_urls
        for q in sampled_queries
    )


def test_quality_screen_dedup():
    queries = [
        {"query": "Who is Alice?", "answer": "A person", "evidence_list": [{"source": "x"}]},
        {"query": "Who is Alice?", "answer": "A person", "evidence_list": [{"source": "x"}]},
        {"query": "Who is Bob?",   "answer": "A person", "evidence_list": [{"source": "y"}]},
    ]
    multihop, nulls = _quality_screen(queries)
    assert len(multihop) == 2
    assert nulls == []
