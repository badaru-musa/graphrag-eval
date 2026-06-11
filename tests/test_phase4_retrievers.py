# tests/test_phase4_retrievers.py
import tempfile
from pathlib import Path
from graphrag_eval.phase4_retrievers.bm25_retriever import BM25Retriever


DOCS = [
    "The quick brown fox jumps over the lazy dog",
    "Machine learning is a subset of artificial intelligence",
    "Neo4j is a graph database management system",
    "Python is a popular programming language",
]
IDS = ["d0", "d1", "d2", "d3"]


def test_bm25_returns_top_k():
    r = BM25Retriever()
    r.fit(IDS, DOCS)
    hits = r.search("graph database", top_k=2)
    assert len(hits) == 2


def test_bm25_most_relevant_first():
    r = BM25Retriever()
    r.fit(IDS, DOCS)
    hits = r.search("graph database Neo4j", top_k=4)
    assert hits[0][0] == "d2"


def test_bm25_save_load_roundtrip():
    r = BM25Retriever(k1=1.2, b=0.5)
    r.fit(IDS, DOCS)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "bm25.pkl"
        r.save(path)
        r2 = BM25Retriever.load(path)
    assert r2.k1 == 1.2
    assert r2.b == 0.5
    hits1 = r.search("artificial intelligence", top_k=2)
    hits2 = r2.search("artificial intelligence", top_k=2)
    assert [h[0] for h in hits1] == [h[0] for h in hits2]
