"""Phase 3: frozen extraction followed by isolated ER graph variants."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from tqdm import tqdm

from ..config import load_config
from ..logging_utils import configure_logging
from ..seeds import pin_all_seeds
from ..utils.embed_client import EmbedClient
from . import er_embedding, er_fuzzy, er_naive
from .chunker import TokenChunker
from .extractor_rebel import PARSER_VERSION, RebelExtractor
from .mention_typing import TYPER_VERSION, chunk_entity_types, load_ner, type_surface
from .neo4j_writer import clear_variant, init_schema, write_batches

log = configure_logging()


def _embed_texts(encoder: Any, texts: list[str]) -> list[list[float]]:
    if not texts:
        return []
    arr = encoder.encode(
        texts,
        normalize_embeddings=True,
        batch_size=64,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    return arr.tolist()


def _fingerprint(cfg, articles: list[dict]) -> str:
    payload = {
        "articles": [(a["url"], hashlib.sha256(a["body"].encode()).hexdigest())
                     for a in articles],
        "chunking": cfg.chunking,
        "extractor_model": cfg.extraction["rebel_model"],
        "extractor_max_length": cfg.extraction["rebel_max_length"],
        "extractor_num_beams": cfg.extraction["rebel_num_beams"],
        "rebel_parser_version": PARSER_VERSION,
        "mention_typer_version": TYPER_VERSION,
        "embedding_model": cfg.embedding["primary_model"],
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def _cache_paths(cfg) -> dict[str, Path]:
    root = Path(cfg.paths["interim_dir"]) / "phase3_base"
    root.mkdir(parents=True, exist_ok=True)
    return {
        "root": root,
        "manifest": root / "manifest.json",
        "documents": root / "documents.parquet",
        "chunks": root / "chunks.parquet",
        "mentions": root / "mentions.parquet",
        "relations": root / "relations.parquet",
    }


def _load_cached_base(paths: dict[str, Path], fingerprint: str) -> dict | None:
    required = ("documents", "chunks", "mentions", "relations")
    if not paths["manifest"].exists() or any(not paths[k].exists() for k in required):
        return None
    manifest = json.loads(paths["manifest"].read_text())
    if manifest.get("fingerprint") != fingerprint:
        return None
    return {
        key: pd.read_parquet(paths[key]).to_dict("records")
        for key in required
    }


def _write_cached_base(paths: dict[str, Path], fingerprint: str, base: dict) -> None:
    for key in ("documents", "chunks", "mentions", "relations"):
        pd.DataFrame(base[key]).to_parquet(paths[key], index=False)
    paths["manifest"].write_text(json.dumps({
        "fingerprint": fingerprint,
        "counts": {k: len(v) for k, v in base.items()},
    }, indent=2) + "\n")


def _type_mentions(chunks: list[dict], mentions: list[dict]) -> None:
    """Assign each mention a coarse entity type from its chunk's NER spans.

    Runs once on the frozen base (before caching) so all ER variants see
    identical types — typing is part of extraction, not of the ER axis.
    """
    if not mentions:
        return
    nlp = load_ner()
    span_maps = chunk_entity_types(nlp, [c["text"] for c in chunks])
    by_chunk_id = {c["chunk_id"]: m for c, m in zip(chunks, span_maps)}
    counts: dict[str, int] = {}
    for mention in tqdm(mentions, desc="typing"):
        etype = type_surface(
            mention["surface"], by_chunk_id.get(mention["chunk_id"], {})
        )
        mention["type"] = etype
        counts[etype] = counts.get(etype, 0) + 1
    log.info("phase3.mentions_typed", by_type=counts)


def _prepare_base(cfg, articles: list[dict], encoder: EmbedClient) -> dict:
    fingerprint = _fingerprint(cfg, articles)
    paths = _cache_paths(cfg)
    if cfg.execution.get("cache_phase3_extraction", True):
        cached = _load_cached_base(paths, fingerprint)
        if cached is not None:
            log.info("phase3.base_cache_hit", **{f"n_{k}": len(v)
                                                for k, v in cached.items()})
            return cached

    chunker = TokenChunker(
        cfg.chunking["size_tokens"],
        cfg.chunking["overlap_tokens"],
        cfg.chunking["tokenizer"],
    )
    documents: list[dict] = []
    chunks: list[dict] = []
    for article in tqdm(articles, desc="chunking"):
        doc_id = article["url"]
        documents.append({
            "doc_id": doc_id,
            "title": article.get("title", ""),
            "url": doc_id,
            "published": article.get("published_at", ""),
            "category": article.get("category", ""),
            "author": article.get("author", ""),
            "source_id": article.get("source", "unknown"),
            "source_name": article.get("source", "unknown"),
        })
        for chunk in chunker.chunk(doc_id, article["body"]):
            chunks.append({
                "chunk_id": chunk.chunk_id,
                "doc_id": chunk.doc_id,
                "text": chunk.text,
                "position": chunk.position,
                "token_start": chunk.token_start,
                "token_end": chunk.token_end,
            })

    embeddings = _embed_texts(encoder, [c["text"] for c in chunks])
    for chunk, embedding in zip(chunks, embeddings):
        chunk["embedding"] = embedding
    log.info("phase3.chunked", n_docs=len(documents), n_chunks=len(chunks))

    extractor = RebelExtractor(
        model_name=cfg.extraction["rebel_model"],
        max_length=cfg.extraction["rebel_max_length"],
        num_beams=cfg.extraction["rebel_num_beams"],
    )
    mentions: list[dict] = []
    relations: list[dict] = []
    batch_size = int(cfg.execution.get("rebel_batch_size", 16))
    for start in tqdm(range(0, len(chunks), batch_size), desc="extracting"):
        batch = chunks[start:start + batch_size]
        results = extractor.extract([c["text"] for c in batch])
        for chunk, triples in zip(batch, results):
            for index, triple in enumerate(triples):
                head_mid = f"{chunk['chunk_id']}::m{index}h"
                tail_mid = f"{chunk['chunk_id']}::m{index}t"
                mentions.extend([
                    {
                        "mention_id": head_mid,
                        "surface": triple.head,
                        "chunk_id": chunk["chunk_id"],
                    },
                    {
                        "mention_id": tail_mid,
                        "surface": triple.tail,
                        "chunk_id": chunk["chunk_id"],
                    },
                ])
                relations.append({
                    "head_mid": head_mid,
                    "tail_mid": tail_mid,
                    "head_surface": triple.head,
                    "tail_surface": triple.tail,
                    "rel": triple.rel,
                    "chunk_id": chunk["chunk_id"],
                    "triple_index": index,
                })

    _type_mentions(chunks, mentions)

    base = {
        "documents": documents,
        "chunks": chunks,
        "mentions": mentions,
        "relations": relations,
    }
    _write_cached_base(paths, fingerprint, base)
    log.info("phase3.extracted", n_mentions=len(mentions), n_triples=len(relations))
    return base


def _variant_specs(cfg, family: str) -> list[tuple[str, float | int | None]]:
    if family == "naive":
        return [("naive", None)]
    if family == "fuzzy":
        return [
            (f"fuzzy_{int(tau)}", int(tau))
            for tau in cfg.entity_resolution["fuzzy"]["tau_f_grid"]
        ]
    return [
        (f"embedding_{int(round(float(tau) * 100)):02d}", float(tau))
        for tau in cfg.entity_resolution["embedding"]["tau_e_grid"]
    ]


def _build_variant(
    cfg,
    family: str,
    variant: str,
    threshold: float | int | None,
    base: dict,
    encoder: EmbedClient,
    mention_embedding_by_id: dict[str, np.ndarray] | None,
) -> None:
    mentions = base["mentions"]
    if family == "naive":
        mapping = er_naive.resolve(mentions)
    elif family == "fuzzy":
        mapping = er_fuzzy.resolve(mentions, tau_f=int(threshold))
    else:
        mapping = er_embedding.resolve(
            mentions,
            encoder=encoder,
            tau_e=float(threshold),
            require_token_overlap=cfg.entity_resolution["embedding"]["blocking"][
                "require_token_overlap"
            ],
            embedding_by_id=mention_embedding_by_id,
        )

    prefixed = {
        mention_id: f"{variant}::{canonical_id}"
        for mention_id, canonical_id in mapping.items()
    }
    canonical_to_surfaces: dict[str, set[str]] = {}
    canonical_type: dict[str, str] = {}
    for mention in mentions:
        canonical_id = prefixed[mention["mention_id"]]
        canonical_to_surfaces.setdefault(canonical_id, set()).add(mention["surface"])
        # ER blocks within a type, so every member of a cluster shares it.
        canonical_type.setdefault(canonical_id, mention.get("type", "MISC"))

    names = [
        sorted(surfaces, key=len, reverse=True)[0]
        for surfaces in canonical_to_surfaces.values()
    ]
    entity_embeddings = _embed_texts(encoder, names)
    entity_rows = []
    for (canonical_id, surfaces), name, embedding in zip(
        canonical_to_surfaces.items(), names, entity_embeddings
    ):
        entity_rows.append({
            "canonical_id": canonical_id,
            "name": name,
            "type": canonical_type[canonical_id],
            "aliases": sorted(surfaces),
            "embedding": embedding,
            "er_variant": variant,
        })

    mention_rows = [{
        "chunk_id": mention["chunk_id"],
        "canonical_id": prefixed[mention["mention_id"]],
        "surface": mention["surface"],
        "mention_id": mention["mention_id"],
        "er_variant": variant,
    } for mention in mentions]

    relation_rows: list[dict] = []
    claim_rows: list[dict] = []
    topic_rows: list[dict] = []
    for index, relation in enumerate(base["relations"]):
        head = prefixed[relation["head_mid"]]
        tail = prefixed[relation["tail_mid"]]
        claim_id = f"{variant}::claim::{index:08d}"
        topic_hash = hashlib.sha1(relation["rel"].lower().encode()).hexdigest()[:12]
        topic_id = f"{variant}::topic::{topic_hash}"
        relation_rows.append({
            "head": head,
            "tail": tail,
            "rel": relation["rel"],
            "chunk_id": relation["chunk_id"],
            "er_variant": variant,
        })
        claim_rows.append({
            "claim_id": claim_id,
            "chunk_id": relation["chunk_id"],
            "text": (
                f"{relation['head_surface']} {relation['rel']} "
                f"{relation['tail_surface']}"
            ),
            "entities": [head, tail],
            "er_variant": variant,
        })
        topic_rows.append({
            "topic_id": topic_id,
            "name": relation["rel"],
            "claim_id": claim_id,
            "er_variant": variant,
        })

    clear_variant(cfg, variant)
    write_batches(cfg, {
        "documents": base["documents"],
        "chunks": base["chunks"],
        "entities": entity_rows,
        "mentions": mention_rows,
        "claims": claim_rows,
        "topics": topic_rows,
        "relations": relation_rows,
    })

    stats_dir = Path(cfg.paths["artifacts_dir"]) / "kg_stats"
    stats_dir.mkdir(parents=True, exist_ok=True)
    (stats_dir / f"stats_{variant}.json").write_text(json.dumps({
        "er_family": family,
        "er_variant": variant,
        "threshold": threshold,
        "n_documents": len(base["documents"]),
        "n_chunks": len(base["chunks"]),
        "n_mentions": len(mentions),
        "n_entities": len(entity_rows),
        "n_relations": len(relation_rows),
        "n_claims": len(claim_rows),
        "n_topics": len({r["topic_id"] for r in topic_rows}),
        "compression_ratio": 1 - (len(entity_rows) / max(len(mentions), 1)),
    }, indent=2) + "\n")
    log.info("phase3.variant_done", er_variant=variant, threshold=threshold)


def build(config_path: str, er_variant: str) -> None:
    cfg = load_config(config_path)
    pin_all_seeds(cfg.experiment.global_seed)
    if er_variant not in {"naive", "fuzzy", "embedding"}:
        raise ValueError(f"Unknown ER variant: {er_variant}")

    init_schema(config_path)
    articles = pd.read_parquet(
        Path(cfg.paths["processed_dir"]) / "articles.parquet"
    ).to_dict("records")
    encoder = EmbedClient(cfg.embedding["primary_model"])
    base = _prepare_base(cfg, articles, encoder)

    mention_embedding_by_id = None
    if er_variant == "embedding" and base["mentions"]:
        vectors = encoder.encode(
            [m["surface"] for m in base["mentions"]],
            normalize_embeddings=True,
            batch_size=64,
            convert_to_numpy=True,
            show_progress_bar=True,
        )
        mention_embedding_by_id = {
            mention["mention_id"]: vectors[index]
            for index, mention in enumerate(base["mentions"])
        }

    for variant, threshold in _variant_specs(cfg, er_variant):
        _build_variant(
            cfg,
            er_variant,
            variant,
            threshold,
            base,
            encoder,
            mention_embedding_by_id,
        )
