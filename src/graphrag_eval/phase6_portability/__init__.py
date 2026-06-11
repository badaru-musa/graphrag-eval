"""Phase 6: portability of the frozen retrieval stack to HotpotQA / 2WikiMultiHopQA.

This phase re-runs the SAME frozen components as the primary experiment with
no retuning (methodology: "rerun the exact same retrieval stack with no
retuning beyond schema adapters"):

  * TokenChunker        — 256-token cl100k chunks, 32-token overlap
  * RebelExtractor      — the frozen extractor (host MPS service or local)
  * mention typing      — same spaCy en_core_web_sm coarse typing as phase 3
  * er_naive/fuzzy/embedding — same resolvers, thresholds READ FROM the
                          phase-4 dev sweep (selected on the news dev split)
  * EmbedClient encoder — same frozen bge encoder for dense + ER
  * seed-and-expand     — FrozenSeedExpandRetriever mirrors the fixed
                          VectorCypher decay scoring s_seed / (1 + hops)
  * gold mapping        — chunk-level via utils.provenance.gold_chunk_ids,
                          exactly as in phases 4/5

The single substrate difference (documented in graph_adapter): the portability
KG lives in memory instead of Neo4j, because the global chunk vector index
cannot be corpus-filtered at query time and ingesting Wikipedia chunks would
contaminate the primary news-corpus experiment.

Documents are keyed by Wikipedia title; chunk ids are "<title>::cNNNN" so the
shared provenance helpers apply unchanged.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from ..config import load_config
from ..logging_utils import configure_logging
from ..phase3_kg import er_embedding, er_fuzzy, er_naive
from ..phase3_kg.chunker import TokenChunker
from ..phase3_kg.extractor_rebel import PARSER_VERSION, RebelExtractor
from ..phase3_kg.mention_typing import (
    TYPER_VERSION,
    chunk_entity_types,
    load_ner,
    type_surface,
)
from ..phase4_retrievers.bm25_retriever import BM25Retriever
from ..phase4_retrievers.dense_retriever import DenseRetriever
from ..phase5_eval.metrics import mrr, ndcg_at_k, recall_at_k
from ..seeds import pin_all_seeds
from ..utils.provenance import chunks_by_document, gold_chunk_ids
from .graph_adapter import FrozenSeedExpandRetriever
from .hotpotqa_loader import sample_hotpotqa
from .twowikimqa_loader import sample_twowikimqa

log = configure_logging()


# --------------------------------------------------------------------------
# Frozen settings from the phase-4 dev sweep (no retuning on portability data)
# --------------------------------------------------------------------------
def _selected_settings(tuning: dict) -> dict[str, dict]:
    """Parse the per-family ER variant selected on the news dev split.

    Variant names encode the threshold: "fuzzy_92" -> tau_f=92,
    "embedding_89" -> tau_e=0.89; "naive" has no threshold.
    """
    out: dict[str, dict] = {}
    for family, sel in tuning["selected_graph"].items():
        variant = sel["variant"]
        tau: float | int | None = None
        if family == "fuzzy":
            tau = int(variant.split("_")[1])
        elif family == "embedding":
            tau = int(variant.split("_")[1]) / 100.0
        out[family] = {
            "variant": variant,
            "tau": tau,
            "hop_depth": int(sel["hop_depth"]),
            "expand_weight": float(sel.get("expand_weight", 0.1)),
        }
    return out


def _load_tuning(cfg) -> dict:
    path = Path(cfg.paths["artifacts_dir"]) / "tuning" / "dev_sweep.json"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found — run phase4 first; phase 6 reuses its frozen "
            "BM25 parameters and selected ER variants (no retuning)."
        )
    return json.loads(path.read_text())


# --------------------------------------------------------------------------
# Corpus assembly: title-keyed documents -> frozen 256-token chunks
# --------------------------------------------------------------------------
def _build_chunks(cfg, queries: list[dict]) -> tuple[list[str], list[str]]:
    documents: dict[str, str] = {}
    for query in queries:
        for title, sentences in zip(
            query.get("context_titles", []),
            query.get("context_sents", []),
        ):
            text = " ".join(sentences) if isinstance(sentences, (list, np.ndarray)) \
                else str(sentences)
            if title and title not in documents and text.strip():
                documents[title] = text

    chunker = TokenChunker(
        cfg.chunking["size_tokens"],
        cfg.chunking["overlap_tokens"],
        cfg.chunking["tokenizer"],
    )
    chunk_ids: list[str] = []
    texts: list[str] = []
    for title, text in documents.items():
        for chunk in chunker.chunk(title, text):
            chunk_ids.append(chunk.chunk_id)
            texts.append(chunk.text)
    return chunk_ids, texts


# --------------------------------------------------------------------------
# Frozen extraction + typing, cached per dataset (REBEL is the slow step)
# --------------------------------------------------------------------------
def _mentions_fingerprint(cfg, dataset: str, chunk_ids: list[str],
                          texts: list[str]) -> str:
    payload = {
        "dataset": dataset,
        "chunks": hashlib.sha256(
            "\x1e".join(f"{i}\x1f{t}" for i, t in zip(chunk_ids, texts)).encode()
        ).hexdigest(),
        "chunking": cfg.chunking,
        "extractor_model": cfg.extraction["rebel_model"],
        "extractor_max_length": cfg.extraction["rebel_max_length"],
        "extractor_num_beams": cfg.extraction["rebel_num_beams"],
        "rebel_parser_version": PARSER_VERSION,
        "mention_typer_version": TYPER_VERSION,
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def _extract_mentions(cfg, dataset: str, chunk_ids: list[str],
                      texts: list[str]) -> list[dict]:
    cache_root = Path(cfg.paths["interim_dir"]) / f"phase6_{dataset}"
    manifest_path = cache_root / "manifest.json"
    mentions_path = cache_root / "mentions.parquet"
    fingerprint = _mentions_fingerprint(cfg, dataset, chunk_ids, texts)

    if (cfg.execution.get("cache_phase3_extraction", True)
            and manifest_path.exists() and mentions_path.exists()):
        manifest = json.loads(manifest_path.read_text())
        if manifest.get("fingerprint") == fingerprint:
            mentions = pd.read_parquet(mentions_path).to_dict("records")
            log.info("phase6.mentions_cache_hit", dataset=dataset,
                     n_mentions=len(mentions))
            return mentions

    extractor = RebelExtractor(
        model_name=cfg.extraction["rebel_model"],
        max_length=cfg.extraction["rebel_max_length"],
        num_beams=cfg.extraction["rebel_num_beams"],
    )
    mentions: list[dict] = []
    batch_size = int(cfg.execution.get("rebel_batch_size", 16))
    for start in tqdm(range(0, len(texts), batch_size),
                      desc=f"extracting[{dataset}]"):
        ids = chunk_ids[start:start + batch_size]
        batch = texts[start:start + batch_size]
        results = extractor.extract(batch)
        for chunk_id, triples in zip(ids, results):
            for index, triple in enumerate(triples):
                mentions.append({
                    "mention_id": f"{chunk_id}::m{index}h",
                    "surface": triple.head,
                    "chunk_id": chunk_id,
                })
                mentions.append({
                    "mention_id": f"{chunk_id}::m{index}t",
                    "surface": triple.tail,
                    "chunk_id": chunk_id,
                })

    # Same coarse typing as the phase-3 base (typing is part of extraction).
    nlp = load_ner()
    span_maps = chunk_entity_types(nlp, texts)
    by_chunk_id = dict(zip(chunk_ids, span_maps))
    for mention in mentions:
        mention["type"] = type_surface(
            mention["surface"], by_chunk_id.get(mention["chunk_id"], {})
        )

    # NB: guarded mkdir — see the virtiofs note in phase2_assemble.
    if not cache_root.exists():
        cache_root.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(mentions).to_parquet(mentions_path, index=False)
    manifest_path.write_text(json.dumps(
        {"fingerprint": fingerprint, "n_mentions": len(mentions)}, indent=2
    ) + "\n")
    log.info("phase6.extracted", dataset=dataset, n_mentions=len(mentions))
    return mentions


# --------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------
def _evaluate(retriever, queries, gold_by_qid, name, **search_kwargs):
    rows = []
    for query in queries:
        hits = retriever.search(query["query"], top_k=10, **search_kwargs)
        ranked = [chunk_id for chunk_id, _ in hits]
        gold = gold_by_qid[query["qid"]]
        rows.append({
            "qid": query["qid"],
            "dataset": query["dataset"],
            "retriever": name,
            "stratum": query.get("question_type", "unknown"),
            "recall_at_10": recall_at_k(ranked, gold, 10),
            "mrr": mrr(ranked, gold),
            "ndcg_at_10": ndcg_at_k(ranked, gold, 10),
        })
    return rows


def _run_dataset(cfg, queries: list[dict], tuning: dict) -> list[dict]:
    dataset = queries[0]["dataset"]
    chunk_ids, texts = _build_chunks(cfg, queries)
    if not chunk_ids:
        raise RuntimeError(f"No contexts loaded for {dataset}")

    by_document = chunks_by_document(zip(chunk_ids, texts))
    gold_by_qid = {
        query["qid"]: gold_chunk_ids(query, by_document) for query in queries
    }
    scorable = [q for q in queries if gold_by_qid[q["qid"]]]
    log.info("phase6.corpus", dataset=dataset, n_documents=len(by_document),
             n_chunks=len(chunk_ids), n_queries=len(queries),
             n_scorable=len(scorable))

    mentions = _extract_mentions(cfg, dataset, chunk_ids, texts)

    # Flat baselines — BM25 uses the k1/b tuned on the news dev split (frozen).
    best_bm25 = tuning["best_bm25"]
    bm25 = BM25Retriever(k1=best_bm25["k1"], b=best_bm25["b"])
    bm25.fit(chunk_ids, texts)
    dense = DenseRetriever(model_name=cfg.embedding["primary_model"])
    dense.fit(chunk_ids, texts)

    rows = []
    rows.extend(_evaluate(bm25, scorable, gold_by_qid, "bm25"))
    rows.extend(_evaluate(dense, scorable, gold_by_qid, "dense"))

    # Graph conditions — same ER resolvers at the dev-selected settings.
    embedding_by_id = None
    seed_k = cfg.retrieval["graph"]["seed_k"]
    for family, settings in _selected_settings(tuning).items():
        if family == "naive":
            mapping = er_naive.resolve(mentions)
        elif family == "fuzzy":
            mapping = er_fuzzy.resolve(mentions, tau_f=int(settings["tau"]))
        else:
            if embedding_by_id is None and mentions:
                vectors = dense.encoder.encode(
                    [m["surface"] for m in mentions],
                    normalize_embeddings=True, batch_size=64,
                    convert_to_numpy=True, show_progress_bar=False,
                )
                embedding_by_id = {
                    m["mention_id"]: vectors[i] for i, m in enumerate(mentions)
                }
            mapping = er_embedding.resolve(
                mentions,
                encoder=dense.encoder,
                tau_e=float(settings["tau"]),
                require_token_overlap=cfg.entity_resolution["embedding"][
                    "blocking"]["require_token_overlap"],
                embedding_by_id=embedding_by_id,
            )

        chunk_entities: dict[str, set[str]] = {}
        for mention in mentions:
            chunk_entities.setdefault(mention["chunk_id"], set()).add(
                mapping[mention["mention_id"]]
            )
        graph = FrozenSeedExpandRetriever(
            dense=dense,
            chunk_entities=chunk_entities,
            hop_depth=settings["hop_depth"],
            expand_weight=settings["expand_weight"],
        )
        rows.extend(_evaluate(
            graph, scorable, gold_by_qid, f"graph_{family}", seed_k=seed_k,
        ))
        log.info("phase6.graph_done", dataset=dataset, family=family,
                 variant=settings["variant"], hop_depth=settings["hop_depth"],
                 n_entities=len({c for ents in chunk_entities.values()
                                 for c in ents}))
    return rows


def run(config_path: str) -> None:
    cfg = load_config(config_path)
    pin_all_seeds(cfg.experiment.global_seed)
    tuning = _load_tuning(cfg)

    hotpot = sample_hotpotqa(
        cfg.portability["hotpotqa_sample_size"],
        cfg.portability["sample_seed"],
    )
    twowiki = sample_twowikimqa(
        cfg.portability["twowikimqa_sample_size"],
        cfg.portability["sample_seed"],
    )
    log.info("phase6.sampled", n_hotpot=len(hotpot), n_2wiki=len(twowiki))

    rows = _run_dataset(cfg, hotpot, tuning) + _run_dataset(cfg, twowiki, tuning)
    output_dir = Path(cfg.paths["artifacts_dir"]) / "results"
    if not output_dir.exists():
        output_dir.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    frame.to_parquet(output_dir / "portability_per_query.parquet", index=False)
    aggregate = (
        frame.groupby(["dataset", "retriever"])
        [["recall_at_10", "mrr", "ndcg_at_10"]]
        .mean()
        .reset_index()
    )
    aggregate.to_csv(output_dir / "portability_aggregate.csv", index=False)
    log.info("phase6.done", n_rows=len(frame))
