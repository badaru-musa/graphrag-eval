from graphrag_eval.utils.provenance import (
    chunks_by_document,
    document_id_from_chunk_id,
    gold_chunk_ids,
)


def test_document_id_from_chunk_id_preserves_url():
    chunk_id = "https://example.com/story::c0003"
    assert document_id_from_chunk_id(chunk_id) == "https://example.com/story"


def test_gold_chunk_ids_matches_fact_text():
    chunks = {
        "https://example.com/story": [
            ("https://example.com/story::c0000", "Unrelated opening."),
            (
                "https://example.com/story::c0001",
                "Sam Bankman-Fried faced fraud charges.",
            ),
        ]
    }
    query = {
        "evidence_list": [{
            "url": "https://example.com/story",
            "fact": "Sam Bankman-Fried faced fraud charges.",
        }]
    }
    assert gold_chunk_ids(query, chunks) == {
        "https://example.com/story::c0001"
    }


def test_single_fact_provenance_uses_same_schema():
    by_doc = chunks_by_document([
        ("https://example.com/a::c0000", "A single grounded fact."),
    ])
    query = {
        "question_type": "single_fact",
        "evidence_list": [{
            "url": "https://example.com/a",
            "fact": "A single grounded fact.",
        }],
    }
    assert gold_chunk_ids(query, by_doc) == {
        "https://example.com/a::c0000"
    }
