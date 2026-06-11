# GraphRAG Evaluation: Query-Stratified Retrieval Study

A controlled evaluation framework comparing BM25, dense-vector, and Neo4j knowledge-graph (GraphRAG) retrieval across single-fact and multi-hop query families.

**Hypotheses under test:**

- **H1** — Graph retrieval improves recall on multi-hop questions but not single-fact lookup.
- **H2** — Better entity resolution (naive → fuzzy → embedding-based ER) increases the graph advantage on multi-hop questions.

**Corpus:** MultiHop-RAG (609 news articles, 2,556 queries) plus portability evaluation on HotpotQA and 2WikiMultiHopQA.

---

## Architecture

Six sequential, deterministic phases run inside a Docker container against a local Neo4j instance. Embedding and REBEL extraction offload to host-side MPS servers on Apple Silicon.

```
Phase 1  Freeze       Hash corpus + prompts; record resolved model versions and MPS server state
Phase 2  Assemble     Build benchmark, synthesise single-fact control set, stratified splits
Phase 3  KG           REBEL extraction → NER typing → 3 ER variants → Neo4j ingest
Phase 4  Index        BM25 + dense index build; dev sweep (k1/b, hop depth, β, ER thresholds)
Phase 5  Evaluate     Confirmatory retrieval metrics + QA reader + H1/H2 statistical tests
Phase 6  Portability  Frozen stack rerun on HotpotQA / 2WikiMultiHopQA, no retuning
```

### Retrieval conditions

| Retriever | Description |
|-----------|-------------|
| BM25 | Sparse lexical baseline — k1/b tuned on news dev split |
| Dense | BGE-small-en-v1.5 cosine similarity, frozen encoder |
| Graph (naive) | Seed-and-expand, trivial exact-string ER |
| Graph (fuzzy) | Seed-and-expand, rapidfuzz token-set-ratio ER |
| Graph (embedding) | Seed-and-expand, cosine ER with NER type blocking |
| Hybrid | BM25 + vector fusion via Neo4j full-text + vector index |

Graph scoring: `s(q, c) = max_v [ s_seed(q, v) + β / (1 + hops(v, c)) ]`  
where β (`expand_weight`) is selected on the dev split only.

---

## Prerequisites

| Requirement | Version | Purpose |
|-------------|---------|---------|
| Docker Desktop | 4.x+ with Compose V2 | Neo4j + runner containers |
| Apple Silicon Mac | M1/M2/M3/M4 | MPS GPU for REBEL extraction and BGE embedding |
| Miniconda (host) | Python 3.10/3.11 + PyTorch 2.x MPS | Host-side GPU servers |
| OpenRouter or OpenAI key | — | Reader LLM + single-fact synthesis |

> **Non-Mac alternative:** Remove `EMBEDDING_SERVICE_URL` and `REBEL_SERVICE_URL` from `.env` to run both inside the container on CPU. Expect Phase 3 to take 2–4× longer.

---

## Setup

### 1. Clone and configure

```bash
git clone https://github.com/<your-username>/graphrag-eval.git
cd graphrag-eval
cp .env.example .env
```

Edit `.env` with your credentials:

```dotenv
# Neo4j (must match docker-compose.yml)
NEO4J_PASSWORD=YourStrongPassword
NEO4J_AUTH=neo4j/YourStrongPassword

# LLM (OpenRouter recommended; any OpenAI-compatible endpoint works)
OPENAI_API_KEY=sk-or-v1-...
OPENAI_BASE_URL=https://openrouter.ai/api/v1
MODEL=google/gemma-4-31b-it          # resolved by config.resolve_model()

# MPS host servers — leave blank to run embedding/REBEL inside Docker on CPU
EMBEDDING_SERVICE_URL=http://host.docker.internal:8766
REBEL_SERVICE_URL=http://host.docker.internal:8767

# Unique identifier for this run (manifests and results use this as a prefix)
EXPERIMENT_RUN_ID=run_001
```

### 2. Install host-side Python environment (MPS servers)

```bash
# In your miniconda env (Python 3.10 or 3.11)
pip install torch torchvision torchaudio   # Apple MPS wheels
pip install sentence-transformers transformers flask
```

Verify MPS is available:

```bash
make accelerator-check
```

### 3. Build and start containers

```bash
make build        # builds graphrag-eval:0.1.0 runner image (~5 min first time)
make up           # starts gre-neo4j + gre-runner (docker compose up -d)
```

### 4. Download datasets

```bash
make download     # MultiHop-RAG, HotpotQA, 2WikiMultiHopQA via Hugging Face
```

---

## Running the pipeline

### Start the MPS servers (two persistent terminal tabs)

```bash
# Tab 1 — embedding server on port 8766
HOST_PYTHON=/opt/homebrew/Caskroom/miniconda/base/bin/python3 \
  bash scripts/start_embedding_server.sh

# Tab 2 — REBEL extraction server on port 8767
HOST_PYTHON=/opt/homebrew/Caskroom/miniconda/base/bin/python3 \
  bash scripts/start_rebel_server.sh
```

Verify: `curl -fsS http://127.0.0.1:8766/health` and `:8767/health` should return JSON with `"device": "mps"`.

### Run all phases end-to-end

```bash
make run-all      # equivalent to: make accelerator-check && bash scripts/run_all_phases.sh
```

Or run phases individually for more control:

```bash
docker compose exec runner gre init-schema
docker compose exec runner gre phase1
docker compose exec runner gre phase2
docker compose exec runner gre phase3 --er-variant naive
docker compose exec runner gre phase3 --er-variant fuzzy
docker compose exec runner gre phase3 --er-variant embedding
docker compose exec runner gre phase4
docker compose exec runner gre phase5
docker compose exec runner gre phase6
```

Each phase is idempotent and picks up from the previous phase's artifacts. Phase 3 uses a SHA-256 fingerprinted cache keyed on chunking params + extractor params + `PARSER_VERSION` + `TYPER_VERSION` + embedding model; cache hits complete in seconds.

> **Important:** `src/` and `tests/` are baked into the runner image, not mounted. After editing Python source, run `docker compose build runner && docker compose up -d runner` before re-running phases. Files under `config/` are live-mounted read-only — config edits take effect immediately.

---

## Configuration

All knobs live in [config/config.yaml](config/config.yaml).

### Quarter-scale profile (default — smoke test on a laptop)

```yaml
execution:
  profile: "quarter"
  corpus_fraction: 0.25
  max_reader_queries: 16   # caps the expensive LLM reader calls

single_fact:
  max_per_family: 75

portability:
  hotpotqa_sample_size: 62
  twowikimqa_sample_size: 62
```

### Full-scale profile (final results)

```yaml
execution:
  profile: "full"
  corpus_fraction: 1.0
  # max_reader_queries: 16    # delete or comment out to score all test queries
  rebel_batch_size: 16        # increase if you have ≥32 GB RAM on the Mac

single_fact:
  max_per_family: 300

portability:
  hotpotqa_sample_size: 250
  twowikimqa_sample_size: 250
```

After switching to full scale:

1. Bump the run ID in `.env` (`EXPERIMENT_RUN_ID=run_full_001`) so the manifest doesn't overwrite quarter-scale results.
2. Delete the Phase 3 extraction cache so it re-runs over the full corpus:
   ```bash
   docker compose exec runner rm -rf /app/data/interim/phase3_base/
   ```
3. Restart the runner (re-reads `.env`):
   ```bash
   docker compose up -d runner
   ```
4. `make run-all`

**Expected full-scale duration:** Phase 2 ≈ 20–40 min (single-fact synthesis); Phase 3 ≈ 30–40 min (REBEL on MPS); reader scoring ≈ 1.5–2.5 h (~4,100 LLM calls across 6 retrievers); total ≈ 3–5 h.

---

## Output artifacts

Results are written to `artifacts/results/` (gitignored by default; copy out what you want to keep):

| File | Contents |
|------|----------|
| `aggregate.csv` | Mean retrieval metrics per retriever × stratum |
| `statistical_tests.json` | H1/H2 paired bootstrap CIs and permutation p-values |
| `retrieval_per_query.parquet` | nDCG@10, MRR, Recall@10 for every query × retriever |
| `qa_per_query.parquet` | EM, token-F1, abstention accuracy for every query × retriever |
| `portability_aggregate.csv` | Mean metrics on HotpotQA and 2WikiMultiHopQA |
| `portability_per_query.parquet` | Per-query portability metrics |
| `manifests/manifest_<RUN_ID>.json` | Full reproducibility manifest (model hashes, MPS versions) |
| `tuning/dev_sweep.json` | Selected BM25 params, ER thresholds, β, hop depth |

---

## Tests

```bash
make test                           # all 44 unit tests inside the runner
docker compose exec runner pytest tests/ -v
```

Key test coverage: cache fingerprinting, split stratification, all three ER variants, BM25 save/load, metric dedup guard (nDCG cannot exceed 1.0), provenance helpers, reader prompt loading, REBEL multi-triplet parser, NER type assignment, Phase 6 adapter scoring (seed dominance, two-hop min-distance semantics).

---

## Makefile reference

| Target | Description |
|--------|-------------|
| `make build` | Build `graphrag-eval:0.1.0` runner image |
| `make up` | `docker compose up -d` (Neo4j + runner) |
| `make down` | Stop containers |
| `make embedding-server` | Start host-side BGE embedding server (port 8766) |
| `make rebel-server` | Start host-side REBEL extraction server (port 8767) |
| `make accelerator-check` | Verify both MPS servers respond with `"device": "mps"` |
| `make run-all` | `accelerator-check` → `run_all_phases.sh` |
| `make test` | Run pytest suite inside runner |
| `make clean` | Delete generated data/caches (destructive) |
| `make logs` | Stream runner container logs |

---

## Reproducibility

- All random seeds are set via `pin_all_seeds(global_seed=42)` at the entry point of every phase.
- Phase 1 writes a manifest recording: corpus SHA-256, prompt file hashes, all resolved model IDs, and the `/health` response from both MPS servers (Python, torch, transformers versions). Any run can be re-identified from this manifest.
- Phase 3 extraction uses a fingerprinted cache: changing chunking params, extractor params, `PARSER_VERSION`, `TYPER_VERSION`, or the embedding model name automatically invalidates the cache and triggers re-extraction.
- Dev-sweep parameters (BM25 k1/b, ER thresholds, β, hop depth) are selected exclusively on the dev split; Phase 5 and Phase 6 are confirmatory and touch no tuning knobs.
- The single-fact control set uses a generation cache (`data/interim/`) keyed on the source article and question-family; re-runs reuse cached generations deterministically.

---

## Project structure

```
.
├── config/
│   ├── config.yaml              # all experiment knobs (mounted live into container)
│   ├── prompts/
│   │   ├── reader_prompt.txt    # short-span answer prompt (hashed in manifest)
│   │   └── extraction_prompt.txt
│   └── neo4j/
│       ├── init.cypher          # schema + constraints + vector indexes
│       └── neo4j.conf
├── scripts/
│   ├── run_all_phases.sh        # sequential phase runner
│   ├── embedding_server.py      # host-side BGE server (Flask, MPS)
│   ├── rebel_server.py          # host-side REBEL server (Flask, MPS)
│   ├── start_embedding_server.sh
│   ├── start_rebel_server.sh
│   ├── download_datasets.sh
│   └── wait_for_neo4j.sh
├── src/graphrag_eval/
│   ├── cli.py                   # `gre` CLI entry point (Typer)
│   ├── config.py                # config loader + resolve_model()
│   ├── phase1_freeze.py         # manifest + MPS service snapshot
│   ├── phase2_assemble.py       # benchmark assembly, splits
│   ├── phase2_single_fact.py    # single-fact control-set synthesis
│   ├── phase3_kg/
│   │   ├── __init__.py          # orchestration: extract → type → ER → ingest
│   │   ├── chunker.py           # TokenChunker (256-token cl100k)
│   │   ├── extractor_rebel.py   # REBEL extractor + multi-triplet parser (v2)
│   │   └── mention_typing.py    # spaCy NER → coarse entity types
│   ├── phase4_retrievers/
│   │   ├── bm25_retriever.py
│   │   ├── dense_retriever.py
│   │   ├── vector_cypher.py     # Neo4j seed-and-expand (additive decay)
│   │   ├── hybrid_cypher.py     # Neo4j BM25 + vector fusion
│   │   └── tuner.py             # dev sweep across all conditions
│   ├── phase5_eval/
│   │   ├── stratified_run.py    # confirmatory evaluation
│   │   ├── metrics.py           # Recall@k, MRR, nDCG@k (with dedup guard)
│   │   ├── reader.py            # FrozenReader (OpenAI-compatible)
│   │   └── statistical_tests.py # paired bootstrap + permutation tests
│   ├── phase6_portability/
│   │   ├── __init__.py          # frozen stack rerun on Wikipedia QA datasets
│   │   ├── graph_adapter.py     # FrozenSeedExpandRetriever (in-memory)
│   │   ├── hotpotqa_loader.py
│   │   └── twowikimqa_loader.py
│   └── utils/
│       └── provenance.py        # chunk_id helpers, gold_chunk_ids()
├── tests/                       # 44 unit tests (pytest)
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
├── Makefile
├── .env.example                 # copy to .env and fill in secrets
└── .gitignore
```

---

## License

Apache 2.0 — see `pyproject.toml`.
