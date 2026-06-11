from graphrag_eval.phase6_portability import _selected_settings
from graphrag_eval.phase6_portability.graph_adapter import FrozenSeedExpandRetriever
from graphrag_eval.phase6_portability.twowikimqa_loader import (
    _normalize_example,
)


def test_normalize_twowiki_list_schema():
    result = _normalize_example({
        "_id": "q1",
        "question": "Who directed it?",
        "answer": "A Director",
        "type": "compositional",
        "supporting_facts": [["Film", 0], ["Director", 0]],
        "context": [
            ["Film", ["Film text."]],
            ["Director", ["Director text."]],
        ],
    })

    assert result["qid"] == "q1"
    assert result["context_titles"] == ["Film", "Director"]
    assert result["context_sents"] == [["Film text."], ["Director text."]]
    # Evidence carries the supporting sentence text for chunk-level gold.
    assert result["evidence_list"] == [
        {"url": "Film", "source": "Film", "fact": "Film text."},
        {"url": "Director", "source": "Director", "fact": "Director text."},
    ]


def test_normalize_twowiki_column_schema():
    result = _normalize_example({
        "id": "q2",
        "question": "Which came first?",
        "answer": "First Film",
        "supporting_facts": {
            "title": ["First Film", "Second Film"],
            "sent_id": [0, 0],
        },
        "context": {
            "title": ["First Film", "Second Film"],
            "sentences": [["First text."], ["Second text."]],
        },
    })

    assert result["qid"] == "q2"
    assert result["question_type"] == "compositional"
    assert result["context_titles"] == ["First Film", "Second Film"]
    assert result["evidence_list"][0]["fact"] == "First text."
    assert result["evidence_list"][1]["fact"] == "Second text."


def test_selected_settings_parses_variant_thresholds():
    tuning = {"selected_graph": {
        "naive": {"variant": "naive", "hop_depth": 1, "expand_weight": 0.05},
        "fuzzy": {"variant": "fuzzy_92", "hop_depth": 1, "expand_weight": 0.2},
        "embedding": {"variant": "embedding_89", "hop_depth": 2,
                      "expand_weight": 0.4},
    }}
    settings = _selected_settings(tuning)
    assert settings["naive"]["tau"] is None
    assert settings["fuzzy"]["tau"] == 92
    assert settings["embedding"]["tau"] == 0.89
    assert settings["embedding"]["hop_depth"] == 2
    assert settings["fuzzy"]["expand_weight"] == 0.2


class _StubDense:
    """Duck-typed stand-in for DenseRetriever in adapter tests."""

    def __init__(self, seeds):
        self._seeds = seeds

    def search(self, query, top_k=10):
        return self._seeds[:top_k]


def test_seed_expand_seed_dominates_its_own_neighbors():
    # beta-weighted decay: seed = s + beta, hop-1 neighbor = s + beta/2.
    dense = _StubDense([("c1", 0.9), ("c3", 0.5)])
    graph = FrozenSeedExpandRetriever(
        dense=dense,
        chunk_entities={"c1": {"e1"}, "c2": {"e1"}, "c3": {"e2"}},
        hop_depth=1,
        expand_weight=0.2,
    )
    ranked = dict(graph.search("q", top_k=10, seed_k=2))
    assert abs(ranked["c1"] - 1.1) < 1e-9   # 0.9 + 0.2
    assert abs(ranked["c2"] - 1.0) < 1e-9   # 0.9 + 0.2/2
    assert abs(ranked["c3"] - 0.7) < 1e-9   # 0.5 + 0.2
    # The seed always dominates its own expansion, but the strong seed's
    # neighbor outranks the weak seed because the gap (0.4) exceeds beta/2.
    order = [cid for cid, _ in graph.search("q", top_k=10, seed_k=2)]
    assert order == ["c1", "c2", "c3"]


def test_seed_expand_close_seeds_outrank_neighbors():
    # When seed scores are within beta/2 of each other, no neighbor can
    # displace a seed — the pre-fix flat +0.1 bonus violated exactly this.
    dense = _StubDense([("c1", 0.9), ("c3", 0.88)])
    graph = FrozenSeedExpandRetriever(
        dense=dense,
        chunk_entities={"c1": {"e1"}, "c2": {"e1"}, "c3": {"e2"}},
        hop_depth=1,
        expand_weight=0.2,
    )
    order = [cid for cid, _ in graph.search("q", top_k=10, seed_k=2)]
    assert order == ["c1", "c3", "c2"]


def test_seed_expand_two_hops_use_min_hop_distance():
    # Chain c1 -e1- c2 -e2- c3; seed only c1.
    dense = _StubDense([("c1", 0.8)])
    graph = FrozenSeedExpandRetriever(
        dense=dense,
        chunk_entities={"c1": {"e1"}, "c2": {"e1", "e2"}, "c3": {"e2"}},
        hop_depth=2,
        expand_weight=0.3,
    )
    ranked = dict(graph.search("q", top_k=10, seed_k=1))
    assert abs(ranked["c1"] - 1.1) < 1e-9            # 0.8 + 0.3
    assert abs(ranked["c2"] - 0.95) < 1e-9           # 0.8 + 0.3/2
    assert abs(ranked["c3"] - (0.8 + 0.1)) < 1e-9    # 0.8 + 0.3/3
