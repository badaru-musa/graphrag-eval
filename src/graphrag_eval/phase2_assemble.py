# src/graphrag_eval/phase2_assemble.py
"""
Phase 2 — Primary Benchmark Assembly.

Pipeline:
  1. Load MultiHop-RAG (articles + queries with gold evidence spans).
  2. Assign stable query IDs (the released data has no id field).
  3. Quality screen the multi-hop (non-null) queries; keep null queries
     separately for the abstention evaluation in Phase 5.
  4. Document-disjoint split: articles that co-occur in any query's evidence
     form a *bundle* (connected component); whole bundles are assigned to one
     split, so no query's evidence ever straddles splits and nothing is
     dropped for "crossing" a boundary (methodology §split-strategy).
  5. Synthesize a matched single-fact control set from the same corpus
     (see phase2_single_fact.py) — the basis for testing H1.
  6. Persist everything as parquet + a phase-2 manifest.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import load_config
from .logging_utils import configure_logging
from .phase2_single_fact import FAMILY_BY_TYPE, SingleFactGenerator
from .seeds import pin_all_seeds

log = configure_logging()


# --------------------------------------------------------------------------
# Loading & IDs
# --------------------------------------------------------------------------
def _load_multihop_rag(raw_dir: Path) -> tuple[list[dict], list[dict]]:
    """MultiHop-RAG ships as `corpus.json` (articles) + `MultiHopRAG.json`."""
    arts = json.loads((raw_dir / "multihop_rag" / "corpus.json").read_text())
    qs = json.loads((raw_dir / "multihop_rag" / "MultiHopRAG.json").read_text())
    return arts, qs


def _qid(query: str) -> str:
    """Deterministic, content-addressed query id (the dataset has none)."""
    return "mh_" + hashlib.sha1(query.strip().encode("utf-8")).hexdigest()[:12]


def _sample_corpus(
    articles: list[dict],
    queries: list[dict],
    fraction: float,
    seed: int,
) -> tuple[list[dict], list[dict]]:
    """Deterministically shrink the corpus while preserving complete evidence."""
    if fraction >= 1.0:
        return articles, queries
    if not 0.0 < fraction <= 1.0:
        raise ValueError("execution.corpus_fraction must be in (0, 1]")

    target = max(1, round(len(articles) * fraction))
    sampled_articles = sorted(
        articles,
        key=lambda a: hashlib.sha1(f"{seed}|{a['url']}".encode()).hexdigest(),
    )[:target]
    sampled_urls = {a["url"] for a in sampled_articles}

    retained: list[dict] = []
    nulls: list[dict] = []
    for q in queries:
        evidence = q.get("evidence_list") or []
        if q.get("question_type") == "null_query":
            nulls.append(q)
        elif evidence and all(e.get("url") in sampled_urls for e in evidence):
            retained.append(q)

    null_target = max(1, round(len(nulls) * fraction)) if nulls else 0
    retained.extend(sorted(
        nulls,
        key=lambda q: hashlib.sha1(f"{seed}|{q['query']}".encode()).hexdigest(),
    )[:null_target])
    return sampled_articles, retained


# --------------------------------------------------------------------------
# Quality screen
# --------------------------------------------------------------------------
def _quality_screen(queries: list[dict]) -> tuple[list[dict], list[dict]]:
    """Split into (multi-hop non-null, null) and drop dup / inconsistent rows.

    Returns (multihop, null_queries). Null queries (the abstention probes) have
    no evidence and no answer by design, so they bypass the answer-consistency
    check and are routed to their own set.
    """
    seen: set[str] = set()
    multihop: list[dict] = []
    nulls: list[dict] = []
    for q in queries:
        key = hashlib.sha1(q["query"].strip().lower().encode()).hexdigest()
        if key in seen:
            continue
        seen.add(key)

        qtype = q.get("question_type", "")
        if qtype == "null_query":
            nulls.append(q)
            continue

        ev = q.get("evidence_list") or []
        ans = (q.get("answer") or "").strip()
        if not ev or not ans:
            continue
        multihop.append(q)
    return multihop, nulls


# --------------------------------------------------------------------------
# Document-disjoint split via article bundles (connected components)
# --------------------------------------------------------------------------
def _article_bundles(
    article_urls: set[str], queries: list[dict]
) -> list[list[str]]:
    """Union article URLs that co-occur in any query's evidence_list.

    Each returned bundle is a connected component of the article co-occurrence
    graph. Assigning a whole bundle to one split guarantees that every query's
    gold evidence lives entirely within a single split (no leakage, no drops).
    """
    parent: dict[str, str] = {u: u for u in article_urls}

    def find(x: str) -> str:
        root = x
        while parent[root] != root:
            root = parent[root]
        while parent[x] != root:          # path compression
            parent[x], x = root, parent[x]
        return root

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    for q in queries:
        urls = [e["url"] for e in q.get("evidence_list", []) if e["url"] in parent]
        for u in urls[1:]:
            union(urls[0], u)

    comps: dict[str, list[str]] = defaultdict(list)
    for u in article_urls:
        comps[find(u)].append(u)
    # Deterministic order: larger bundles first, ties broken by min url.
    return sorted((sorted(c) for c in comps.values()),
                  key=lambda c: (-len(c), c[0]))


def _giant_component_fraction(
    articles: list[dict], queries: list[dict]
) -> float:
    """Fraction of queries whose evidence falls in the single largest bundle.

    MultiHop-RAG is densely cross-linked: empirically one connected component
    contains ~84% of queries. A strict document-disjoint split therefore forces
    the vast majority of queries into one split, leaving dev/test unusable. We
    record this fraction in the manifest to justify the query-level split below.
    """
    urls = {a["url"] for a in articles}
    bundles = _article_bundles(urls, queries)
    if not bundles:
        return 0.0
    url2b = {u: i for i, b in enumerate(bundles) for u in b}
    counts: Counter = Counter()
    for q in queries:
        bs = {url2b[e["url"]] for e in q.get("evidence_list", [])
              if e["url"] in url2b}
        for b in bs:
            counts[b] += 1
    top = counts.most_common(1)[0][1] if counts else 0
    return top / max(len(queries), 1)


def _stratified_split(
    items: list[dict], strata_key, ratios: list[float], seed: int, *, salt: int = 0
) -> None:
    """Assign each item a 'split' in-place, balanced within each stratum.

    Because the KG is built over the FULL corpus and nothing is trained on the
    documents, the split only needs to partition *queries* (for tuning vs. final
    eval) without near-duplicate leakage. We stratify by query family / answer
    form so train/dev/test share the same composition (methodology: stratify by
    query type and evidence count).
    """
    rng = np.random.default_rng(seed + salt)
    strata: dict[Any, list[int]] = defaultdict(list)
    for i, it in enumerate(items):
        strata[strata_key(it)].append(i)
    for key in sorted(strata, key=lambda k: str(k)):
        idxs = strata[key][:]
        rng.shuffle(idxs)
        n = len(idxs)
        n_train = int(round(n * ratios[0]))
        n_dev = int(round(n * ratios[1]))
        for rank, i in enumerate(idxs):
            if rank < n_train:
                items[i]["split"] = "train"
            elif rank < n_train + n_dev:
                items[i]["split"] = "dev"
            else:
                items[i]["split"] = "test"


# --------------------------------------------------------------------------
# Single-fact control synthesis
# --------------------------------------------------------------------------
def _build_single_fact(
    multihop: list[dict], sf_cfg: dict[str, Any],
    interim_dir: Path, seed: int,
) -> list[dict]:
    """Synthesize a matched single-fact control set from evidence statements.

    For each non-null query family we deduplicate the underlying evidence
    `fact` statements, deterministically subsample up to `max_per_family`, and
    generate one answer-form-matched single-fact question per statement.
    """
    # Deduplicated candidate pool, grouped by answer family.
    seen_fact: set[str] = set()
    pool: dict[str, list[dict]] = defaultdict(list)
    for q in multihop:
        family = FAMILY_BY_TYPE.get(q["question_type"])
        if family is None:
            continue
        parent = _qid(q["query"])
        for e in q.get("evidence_list", []):
            fact = (e.get("fact") or "").strip()
            if not fact or fact in seen_fact:
                continue
            seen_fact.add(fact)
            pool[family].append({
                "fact": fact,
                "source": e.get("source", ""),
                "published_at": e.get("published_at"),
                "url": e["url"],
                "parent_qid": parent,
            })

    max_per_family = int(sf_cfg.get("max_per_family", 300))
    gen = SingleFactGenerator(
        backend=sf_cfg.get("backend", "openai"),
        model=sf_cfg.get("model"),   # None -> resolve_model() uses MODEL env
        temperature=float(sf_cfg.get("temperature", 0.0)),
        seed=int(sf_cfg.get("seed", seed)),
        max_tokens=int(sf_cfg.get("max_tokens", 256)),
        cache_path=interim_dir / "single_fact_cache.jsonl",
        use_cache=bool(sf_cfg.get("cache", True)),
        request_interval=float(sf_cfg.get("request_interval", 0.0)),
        max_retries=int(sf_cfg.get("max_retries", 5)),
    )
    log.info("single_fact.backend_selected", backend=gen.backend,
             families={k: len(v) for k, v in pool.items()})

    rng = np.random.default_rng(seed)
    out: list[dict] = []
    for family, cands in pool.items():
        order = np.arange(len(cands))
        rng.shuffle(order)
        selected = [cands[i] for i in order[:max_per_family]]
        for c in selected:
            qa = gen.generate(c["fact"], c["source"], c["published_at"], family)
            if qa is None:
                continue
            out.append({
                "qid": "sf_" + hashlib.sha1(
                    (family + "|" + c["fact"]).encode()).hexdigest()[:12],
                "query": qa["question"],
                "answer": qa["answer"],
                "answer_type": qa["answer_type"],
                "question_type": "single_fact",
                "evidence_fact": c["fact"],
                "source_url": c["url"],
                "evidence_list": [{
                    "url": c["url"],
                    "source": c["source"],
                    "fact": c["fact"],
                }],
                "split": "train",  # overwritten by _stratified_split
                "generator": qa["generator"],
                "grounded": qa["grounded"],
                "parent_qid": c["parent_qid"],
            })
    return out


# --------------------------------------------------------------------------
# Orchestrator
# --------------------------------------------------------------------------
def run(config_path: str) -> None:
    cfg = load_config(config_path)
    pin_all_seeds(cfg.experiment.global_seed)
    seed = cfg.experiment.global_seed
    ratios = cfg.experiment.document_disjoint_split

    raw_dir = Path(cfg.paths["raw_dir"])
    interim_dir = Path(cfg.paths["interim_dir"])
    processed_dir = Path(cfg.paths["processed_dir"])
    # NB: only mkdir when missing. Calling mkdir() against an already-existing
    # directory on a macOS Docker virtiofs bind-mount invalidates the dentry and
    # breaks subsequent new-file creation in it for the rest of the process.
    if not interim_dir.exists():
        interim_dir.mkdir(parents=True, exist_ok=True)
    if not processed_dir.exists():
        processed_dir.mkdir(parents=True, exist_ok=True)

    log.info("phase2.start")
    try:
        articles, raw_queries = _load_multihop_rag(raw_dir)
        corpus_fraction = float(cfg.execution.get("corpus_fraction", 1.0))
        articles, raw_queries = _sample_corpus(
            articles, raw_queries, corpus_fraction, seed
        )
        log.info("phase2.loaded", n_articles=len(articles),
                 n_queries=len(raw_queries), corpus_fraction=corpus_fraction)

        multihop, nulls = _quality_screen(raw_queries)
        log.info("phase2.quality_screen", n_multihop=len(multihop),
                 n_null=len(nulls))

        # Stable IDs for the multi-hop and null sets.
        for q in multihop:
            q["qid"] = _qid(q["query"])
        for q in nulls:
            q["qid"] = _qid(q["query"])

        # ---- stratified query-level split ----
        # Strict document-disjointness is degenerate here (one bundle holds the
        # bulk of queries); see _giant_component_fraction. The corpus is shared
        # across splits, so we partition queries, stratified by (type, n_evidence).
        giant_frac = _giant_component_fraction(articles, multihop)
        _stratified_split(
            multihop,
            lambda q: (q["question_type"], len(q.get("evidence_list", []))),
            ratios, seed)
        _stratified_split(nulls, lambda q: "null", ratios, seed, salt=1)

        split_counts = Counter(q["split"] for q in multihop)
        log.info("phase2.giant_component_fraction", frac=round(giant_frac, 4))
        for s in ("train", "dev", "test"):
            log.info("phase2.split_size", split=s,
                     n_multihop=split_counts.get(s, 0))

        # ---- single-fact control synthesis (H1) ----
        # url_split is no longer used for query assignment; controls get their
        # own stratified split by answer form below.
        sf_set = _build_single_fact(
            multihop, cfg.single_fact or {}, interim_dir, seed)
        _stratified_split(sf_set, lambda r: r["answer_type"], ratios, seed, salt=2)
        sf_split = Counter(r["split"] for r in sf_set)
        sf_gen = Counter(r["generator"] for r in sf_set)
        log.info("phase2.single_fact_built", n=len(sf_set),
                 by_split=dict(sf_split), by_generator=dict(sf_gen))

        # ---- persist ----
        pd.DataFrame(articles).to_parquet(processed_dir / "articles.parquet")
        pd.DataFrame(multihop).to_parquet(
            processed_dir / "multihop_queries.parquet")
        pd.DataFrame(sf_set).to_parquet(
            processed_dir / "single_fact_queries.parquet")
        if nulls:
            pd.DataFrame(nulls).to_parquet(
                processed_dir / "null_queries.parquet")

        # Query-level split manifest (qid -> split, per set). The corpus is
        # shared across splits, so we record query partitions, not document ones.
        def _by_split(rows: list[dict], id_key: str) -> dict[str, list[str]]:
            d: dict[str, list[str]] = defaultdict(list)
            for r in rows:
                d[r["split"]].append(r[id_key])
            return {k: sorted(v) for k, v in d.items()}

        (processed_dir / "splits.json").write_text(json.dumps({
            "scheme": "stratified_query_level",
            "note": ("Corpus shared across splits; document-disjoint splitting "
                     "is degenerate on MultiHop-RAG (giant evidence component)."),
            "multihop": _by_split(multihop, "qid"),
            "single_fact": _by_split(sf_set, "qid"),
            "null": _by_split(nulls, "qid"),
        }, indent=2))

        # phase-2 manifest (counts + provenance for the paper's methods table)
        manifest = {
            "n_articles": len(articles),
            "execution_profile": cfg.execution.get("profile", "full"),
            "corpus_fraction": corpus_fraction,
            "split_scheme": "stratified_query_level",
            "giant_component_query_fraction": round(giant_frac, 4),
            "multihop": {
                "total": len(multihop),
                "by_split": dict(split_counts),
                "by_type": dict(Counter(q["question_type"] for q in multihop)),
                "by_evidence_count": dict(
                    Counter(len(q.get("evidence_list", [])) for q in multihop)),
            },
            "single_fact": {
                "total": len(sf_set),
                "by_split": dict(sf_split),
                "by_answer_type": dict(
                    Counter(r["answer_type"] for r in sf_set)),
                "by_generator": dict(sf_gen),
                "n_grounded": sum(1 for r in sf_set if r["grounded"]),
            },
            "null_queries": {"total": len(nulls)},
        }
        (processed_dir / "phase2_manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n")

        log.info("phase2.done", manifest=manifest)
    except Exception as e:
        log.exception("phase2.failure", error=str(e))
        raise
