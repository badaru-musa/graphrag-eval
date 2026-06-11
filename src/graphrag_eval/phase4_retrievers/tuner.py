"""Phase 4: build flat indexes and tune graph/ER settings on dev queries."""
from __future__ import annotations

import itertools
import json
from pathlib import Path

import pandas as pd

from ..config import load_config
from ..logging_utils import configure_logging
from ..phase3_kg.chunker import TokenChunker
from ..phase5_eval.metrics import mrr, ndcg_at_k, recall_at_k
from ..seeds import pin_all_seeds
from ..utils.provenance import chunks_by_document, gold_chunk_ids
from .bm25_retriever import BM25Retriever
from .dense_retriever import DenseRetriever
from .vector_cypher import VectorCypherRetriever

log = configure_logging()


def _graph_variants(cfg) -> dict[str, list[str]]:
    return {
        "naive": ["naive"],
        "fuzzy": [
            f"fuzzy_{int(tau)}"
            for tau in cfg.entity_resolution["fuzzy"]["tau_f_grid"]
        ],
        "embedding": [
            f"embedding_{int(round(float(tau) * 100)):02d}"
            for tau in cfg.entity_resolution["embedding"]["tau_e_grid"]
        ],
    }


def _mean_metrics(retriever, queries, gold_by_qid, top_k=10, **search_kwargs):
    rows = []
    for query in queries:
        hits = [
            chunk_id
            for chunk_id, _ in retriever.search(
                query["query"], top_k=top_k, **search_kwargs
            )
        ]
        gold = gold_by_qid[query["qid"]]
        rows.append({
            "recall_at_10": recall_at_k(hits, gold, 10),
            "mrr": mrr(hits, gold),
            "ndcg_at_10": ndcg_at_k(hits, gold, 10),
        })
    if not rows:
        return {"recall_at_10": 0.0, "mrr": 0.0, "ndcg_at_10": 0.0}
    return {
        key: sum(row[key] for row in rows) / len(rows)
        for key in rows[0]
    }


def run(config_path: str) -> None:
    cfg = load_config(config_path)
    pin_all_seeds(cfg.experiment.global_seed)
    log.info("phase4.start")

    processed = Path(cfg.paths["processed_dir"])
    index_dir = Path(cfg.paths["indexes_dir"])
    tuning_dir = Path(cfg.paths["artifacts_dir"]) / "tuning"
    tuning_dir.mkdir(parents=True, exist_ok=True)

    articles = pd.read_parquet(processed / "articles.parquet").to_dict("records")
    multihop = pd.read_parquet(
        processed / "multihop_queries.parquet"
    ).to_dict("records")
    single_fact = pd.read_parquet(
        processed / "single_fact_queries.parquet"
    ).to_dict("records")
    dev_queries = [
        query for query in multihop + single_fact if query["split"] == "dev"
    ]
    log.info("phase4.dev_queries", n=len(dev_queries))

    chunker = TokenChunker(
        cfg.chunking["size_tokens"],
        cfg.chunking["overlap_tokens"],
        cfg.chunking["tokenizer"],
    )
    chunk_ids: list[str] = []
    chunk_texts: list[str] = []
    for article in articles:
        for chunk in chunker.chunk(article["url"], article["body"]):
            chunk_ids.append(chunk.chunk_id)
            chunk_texts.append(chunk.text)
    by_document = chunks_by_document(zip(chunk_ids, chunk_texts))
    gold_by_qid = {
        query["qid"]: gold_chunk_ids(query, by_document)
        for query in dev_queries
    }
    dev_queries = [q for q in dev_queries if gold_by_qid[q["qid"]]]
    log.info("phase4.scorable_dev_queries", n=len(dev_queries))

    bm25_results = []
    for k1, b in itertools.product(
        cfg.retrieval["bm25"]["k1_grid"],
        cfg.retrieval["bm25"]["b_grid"],
    ):
        retriever = BM25Retriever(k1=k1, b=b)
        retriever.fit(chunk_ids, chunk_texts)
        metrics = _mean_metrics(retriever, dev_queries, gold_by_qid)
        bm25_results.append({"k1": k1, "b": b, **metrics})
    best_bm25 = max(bm25_results, key=lambda row: row["ndcg_at_10"])
    bm25 = BM25Retriever(k1=best_bm25["k1"], b=best_bm25["b"])
    bm25.fit(chunk_ids, chunk_texts)
    bm25.save(index_dir / "bm25" / "bm25.pkl")

    dense = DenseRetriever(model_name=cfg.embedding["primary_model"])
    dense.fit(chunk_ids, chunk_texts)
    dense.save(index_dir / "dense" / "dense.npz")
    dense_metrics = _mean_metrics(dense, dev_queries, gold_by_qid)

    graph_results = []
    selected_graph: dict[str, dict] = {}
    expand_weights = cfg.retrieval["graph"].get("expand_weight_grid", [0.1])
    for family, variants in _graph_variants(cfg).items():
        family_rows = []
        for variant, hop_depth, expand_weight in itertools.product(
            variants,
            cfg.retrieval["graph"]["hop_depth_grid"],
            expand_weights,
        ):
            retriever = VectorCypherRetriever(
                uri=cfg.neo4j.uri,
                user=cfg.neo4j.user,
                password=cfg.neo4j.password,
                database=cfg.neo4j.database,
                index_name=cfg.neo4j.vector_index["chunk_index_name"],
                encoder_name=cfg.embedding["primary_model"],
                er_variant=variant,
            )
            try:
                metrics = _mean_metrics(
                    retriever,
                    dev_queries,
                    gold_by_qid,
                    seed_k=cfg.retrieval["graph"]["seed_k"],
                    hop_depth=hop_depth,
                    expand_weight=expand_weight,
                )
            finally:
                retriever.close()
            row = {
                "family": family,
                "variant": variant,
                "hop_depth": hop_depth,
                "expand_weight": expand_weight,
                **metrics,
            }
            graph_results.append(row)
            family_rows.append(row)
            log.info("phase4.graph_sweep", **row)
        selected_graph[family] = max(
            family_rows, key=lambda row: row["ndcg_at_10"]
        )

    artifact = {
        "bm25": bm25_results,
        "best_bm25": best_bm25,
        "dense": dense_metrics,
        "graph": graph_results,
        "selected_graph": selected_graph,
        "n_dev_queries": len(dev_queries),
    }
    (tuning_dir / "dev_sweep.json").write_text(
        json.dumps(artifact, indent=2) + "\n"
    )
    log.info(
        "phase4.done",
        best_bm25=best_bm25,
        selected_graph=selected_graph,
    )
