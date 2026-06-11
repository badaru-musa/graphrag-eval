"""Phase 5: held-out, stratified retrieval and frozen-reader evaluation."""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import load_config
from ..logging_utils import configure_logging
from ..phase3_kg.chunker import TokenChunker
from ..phase4_retrievers.bm25_retriever import BM25Retriever
from ..phase4_retrievers.dense_retriever import DenseRetriever
from ..phase4_retrievers.hybrid_cypher import HybridCypherRetriever
from ..phase4_retrievers.vector_cypher import VectorCypherRetriever
from ..seeds import pin_all_seeds
from ..utils.provenance import chunks_by_document, gold_chunk_ids
from .metrics import exact_match, mrr, ndcg_at_k, recall_at_k, token_f1
from .reader import FrozenReader
from .stats import paired_bootstrap_ci, permutation_test

log = configure_logging()


def _stratum(query: dict) -> str:
    question_type = str(query.get("question_type", "")).lower()
    if question_type == "single_fact":
        return "single_fact"
    if "null" in question_type:
        return "null"
    if "comparison" in question_type:
        return "comparison"
    if "temporal" in question_type:
        return "temporal"
    evidence_rows = query.get("evidence_list")
    return f"inference_ev{len(evidence_rows) if evidence_rows is not None else 0}"


def _run_retriever(name, retriever, queries, gold_by_qid, **search_kwargs):
    rows = []
    for query in queries:
        started = time.perf_counter()
        hits = retriever.search(query["query"], top_k=10, **search_kwargs)
        latency_ms = (time.perf_counter() - started) * 1000.0
        ranked = [chunk_id for chunk_id, _ in hits]
        gold = gold_by_qid.get(query["qid"], set())
        has_gold = bool(gold)
        rows.append({
            "qid": query["qid"],
            "query": query["query"],
            "retriever": name,
            "stratum": _stratum(query),
            "split": query.get("split", "test"),
            "recall_at_10": recall_at_k(ranked, gold, 10) if has_gold else np.nan,
            "mrr": mrr(ranked, gold) if has_gold else np.nan,
            "ndcg_at_10": ndcg_at_k(ranked, gold, 10) if has_gold else np.nan,
            "latency_ms": latency_ms,
            "retrieved_count": len(ranked),
            "top_chunks": ranked,
        })
    return rows


def _reader_qids(queries: list[dict], limit: int | None, seed: int) -> set[str]:
    if not limit or limit >= len(queries):
        return {q["qid"] for q in queries}
    buckets: dict[str, list[dict]] = {}
    for query in queries:
        buckets.setdefault(_stratum(query), []).append(query)
    for rows in buckets.values():
        rows.sort(
            key=lambda q: hashlib.sha1(
                f"{seed}|{q['qid']}".encode()
            ).hexdigest()
        )
    selected: set[str] = set()
    while len(selected) < limit:
        added = False
        for stratum in sorted(buckets):
            if buckets[stratum] and len(selected) < limit:
                selected.add(buckets[stratum].pop(0)["qid"])
                added = True
        if not added:
            break
    return selected


def _paired_stats(
    frame: pd.DataFrame,
    left: str,
    right: str,
    *,
    strata: set[str] | None,
    cfg,
) -> dict | None:
    subset = frame
    if strata is not None:
        subset = subset[subset["stratum"].isin(strata)]
    pivot = subset.pivot_table(
        index="qid", columns="retriever", values="ndcg_at_10", aggfunc="first"
    )
    if not {left, right}.issubset(pivot.columns):
        return None
    common = pivot.dropna(subset=[left, right])
    if common.empty:
        return None
    delta, low, high = paired_bootstrap_ci(
        common[left].values,
        common[right].values,
        n_resamples=cfg.evaluation["bootstrap_resamples"],
        alpha=cfg.evaluation["alpha"],
        seed=cfg.experiment.global_seed,
    )
    p_value = permutation_test(
        common[left].values,
        common[right].values,
        n_iter=cfg.evaluation["permutation_iterations"],
        seed=cfg.experiment.global_seed,
    )
    return {
        "left": left,
        "right": right,
        "metric": "ndcg_at_10",
        "delta_mean": delta,
        "ci_low": low,
        "ci_high": high,
        "p_value": p_value,
        "n_paired": int(len(common)),
    }


def _aggregate_results(
    retrieval_frame: pd.DataFrame,
    qa_frame: pd.DataFrame,
) -> pd.DataFrame:
    retrieval_aggregate = (
        retrieval_frame.groupby(["retriever", "stratum"], dropna=False)
        .agg(
            recall_at_10=("recall_at_10", "mean"),
            mrr=("mrr", "mean"),
            ndcg_at_10=("ndcg_at_10", "mean"),
            p50_ms=("latency_ms", lambda s: float(np.quantile(s, 0.50))),
            p95_ms=("latency_ms", lambda s: float(np.quantile(s, 0.95))),
            n_retrieval=("qid", "count"),
            n_retrieval_scored=("recall_at_10", "count"),
        )
        .reset_index()
    )
    reader_aggregate = (
        qa_frame.groupby(["retriever", "stratum"], dropna=False)
        .agg(
            em=("em", "mean"),
            f1=("f1", "mean"),
            abstention_accuracy=("abstention_accuracy", "mean"),
            n_reader=("qid", "count"),
            reader_errors=("reader_error", "sum"),
        )
        .reset_index()
    )
    aggregate = retrieval_aggregate.merge(
        reader_aggregate,
        on=["retriever", "stratum"],
        how="left",
    )
    for column in ("n_reader", "reader_errors"):
        aggregate[column] = aggregate[column].fillna(0).astype(int)
    return aggregate


def run(config_path: str) -> None:
    cfg = load_config(config_path)
    pin_all_seeds(cfg.experiment.global_seed)
    processed = Path(cfg.paths["processed_dir"])
    index_dir = Path(cfg.paths["indexes_dir"])
    results_dir = Path(cfg.paths["artifacts_dir"]) / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    multihop = pd.read_parquet(
        processed / "multihop_queries.parquet"
    ).to_dict("records")
    single_fact = pd.read_parquet(
        processed / "single_fact_queries.parquet"
    ).to_dict("records")
    null_path = processed / "null_queries.parquet"
    null_queries = (
        pd.read_parquet(null_path).to_dict("records") if null_path.exists() else []
    )
    test_queries = [
        query
        for query in multihop + single_fact + null_queries
        if query.get("split") == "test"
    ]
    log.info("phase5.test_size", n=len(test_queries))

    articles = pd.read_parquet(processed / "articles.parquet").to_dict("records")
    chunker = TokenChunker(
        cfg.chunking["size_tokens"],
        cfg.chunking["overlap_tokens"],
        cfg.chunking["tokenizer"],
    )
    text_map: dict[str, str] = {}
    for article in articles:
        for chunk in chunker.chunk(article["url"], article["body"]):
            text_map[chunk.chunk_id] = chunk.text
    by_document = chunks_by_document(text_map.items())
    gold_by_qid = {
        query["qid"]: gold_chunk_ids(query, by_document)
        for query in test_queries
    }

    tuning = json.loads(
        (Path(cfg.paths["artifacts_dir"]) / "tuning" / "dev_sweep.json").read_text()
    )
    bm25 = BM25Retriever.load(index_dir / "bm25" / "bm25.pkl")
    dense = DenseRetriever.load(
        index_dir / "dense" / "dense.npz",
        model_name=cfg.embedding["primary_model"],
    )

    rows = []
    rows.extend(_run_retriever("bm25", bm25, test_queries, gold_by_qid))
    rows.extend(_run_retriever("dense", dense, test_queries, gold_by_qid))

    for family in ("naive", "fuzzy", "embedding"):
        selected = tuning["selected_graph"][family]
        retriever = VectorCypherRetriever(
            uri=cfg.neo4j.uri,
            user=cfg.neo4j.user,
            password=cfg.neo4j.password,
            database=cfg.neo4j.database,
            index_name=cfg.neo4j.vector_index["chunk_index_name"],
            encoder_name=cfg.embedding["primary_model"],
            er_variant=selected["variant"],
        )
        try:
            rows.extend(_run_retriever(
                f"graph_{family}",
                retriever,
                test_queries,
                gold_by_qid,
                seed_k=cfg.retrieval["graph"]["seed_k"],
                hop_depth=selected["hop_depth"],
                expand_weight=selected.get("expand_weight", 0.1),
            ))
        finally:
            retriever.close()

    selected_embedding = tuning["selected_graph"]["embedding"]["variant"]
    hybrid = HybridCypherRetriever(
        uri=cfg.neo4j.uri,
        user=cfg.neo4j.user,
        password=cfg.neo4j.password,
        database=cfg.neo4j.database,
        vec_index=cfg.neo4j.vector_index["chunk_index_name"],
        ft_index=cfg.neo4j.fulltext_index["chunk_index_name"],
        encoder_name=cfg.embedding["primary_model"],
        er_variant=selected_embedding,
    )
    try:
        rows.extend(_run_retriever(
            "hybrid_embedding",
            hybrid,
            test_queries,
            gold_by_qid,
            seed_k=cfg.retrieval["graph"]["seed_k"],
            expand_weight=tuning["selected_graph"]["embedding"].get(
                "expand_weight", 0.1),
        ))
    finally:
        hybrid.close()

    retrieval_frame = pd.DataFrame(rows)
    retrieval_frame.to_parquet(
        results_dir / "retrieval_per_query.parquet", index=False
    )

    reader_limit = cfg.execution.get("max_reader_queries")
    selected_qids = _reader_qids(
        test_queries,
        int(reader_limit) if reader_limit is not None else None,
        cfg.experiment.global_seed,
    )
    query_by_id = {query["qid"]: query for query in test_queries}
    reader = FrozenReader(
        model=cfg.reader["model"],
        temperature=cfg.reader["temperature"],
        max_tokens=cfg.reader["max_tokens"],
    )
    qa_rows = []
    for row in rows:
        if row["qid"] not in selected_qids:
            continue
        query = query_by_id[row["qid"]]
        contexts = [
            text_map[chunk_id]
            for chunk_id in row["top_chunks"][:5]
            if chunk_id in text_map
        ]
        reader_error = False
        try:
            prediction = reader.answer(row["query"], contexts)
        except Exception as exc:
            log.warning("phase5.reader_error", qid=row["qid"], error=str(exc))
            prediction = ""
            reader_error = True
        is_null = row["stratum"] == "null"
        gold_answer = "I don't know." if is_null else str(query.get("answer", ""))
        abstained = exact_match(prediction, "I don't know.") == 1.0
        qa_rows.append({
            **row,
            "pred": prediction,
            "gold": gold_answer,
            "em": 0.0 if reader_error else exact_match(prediction, gold_answer),
            "f1": 0.0 if reader_error else token_f1(prediction, gold_answer),
            "abstention_accuracy": (
                float(abstained) if is_null and not reader_error else
                (0.0 if is_null else np.nan)
            ),
            "reader_error": reader_error,
        })

    qa_frame = pd.DataFrame(qa_rows)
    qa_frame.to_parquet(results_dir / "qa_per_query.parquet", index=False)
    aggregate = _aggregate_results(retrieval_frame, qa_frame)
    aggregate.to_csv(results_dir / "aggregate.csv", index=False)

    multi_strata = {
        stratum for stratum in retrieval_frame["stratum"].unique()
        if stratum not in {"single_fact", "null"}
    }
    comparisons = [
        _paired_stats(
            retrieval_frame, "graph_embedding", "bm25",
            strata=multi_strata, cfg=cfg
        ),
        _paired_stats(
            retrieval_frame, "graph_embedding", "dense",
            strata=multi_strata, cfg=cfg
        ),
        _paired_stats(
            retrieval_frame, "graph_embedding", "bm25",
            strata={"single_fact"}, cfg=cfg
        ),
        _paired_stats(
            retrieval_frame, "graph_embedding", "graph_naive",
            strata=multi_strata, cfg=cfg
        ),
    ]
    stats = [comparison for comparison in comparisons if comparison is not None]
    (results_dir / "statistical_tests.json").write_text(
        json.dumps(stats, indent=2) + "\n"
    )
    log.info(
        "phase5.done",
        n_retrieval_rows=len(retrieval_frame),
        n_reader_rows=len(qa_frame),
    )
