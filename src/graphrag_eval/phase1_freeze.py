# src/graphrag_eval/phase1_freeze.py
"""
Phase 1 — Corpus Freeze and Manifesting.
Snapshots MultiHop-RAG, freezes seeds, models, prompts, and emits a run manifest.
"""
from __future__ import annotations
import json, os, platform, subprocess, sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import load_config, resolve_model, EnvSettings
from .logging_utils import configure_logging
from .seeds import pin_all_seeds
from .utils.hashing import sha256_file, sha256_json

log = configure_logging()


def _git_revision() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL
        ).decode().strip()
    except Exception:
        return "unknown"


def _service_snapshot(url_env: str) -> dict[str, Any]:
    """Freeze the identity of a host-side accelerator service (model, device,
    library versions from /health). The MPS offload is part of the experimental
    apparatus, so the manifest must record what actually served the run."""
    url = os.environ.get(url_env, "").strip()
    if not url:
        return {"mode": "local-in-container", "url": None}
    import httpx
    try:
        resp = httpx.get(f"{url.rstrip('/')}/health", timeout=5.0)
        resp.raise_for_status()
        return {"mode": "remote", "url": url, "health": resp.json()}
    except Exception as exc:
        return {"mode": "remote", "url": url,
                "health": {"status": "unreachable", "error": str(exc)[:200]}}


def _hash_directory(d: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not d.exists():
        return out
    for f in sorted(d.rglob("*")):
        if f.is_file():
            out[str(f.relative_to(d))] = sha256_file(f)
    return out


def run(config_path: str) -> None:
    cfg = load_config(config_path)
    env = EnvSettings()
    pin_all_seeds(cfg.experiment.global_seed)

    raw_dir       = Path(cfg.paths["raw_dir"])
    manifests_dir = Path(cfg.paths["artifacts_dir"]) / "manifests"
    manifests_dir.mkdir(parents=True, exist_ok=True)

    log.info("phase1.start", run_id=env.EXPERIMENT_RUN_ID)

    try:
        # ---- 1. Snapshot raw corpus hashes (must be downloaded beforehand) ----
        corpus_dir = raw_dir / "multihop_rag"
        if not corpus_dir.exists():
            raise FileNotFoundError(
                f"MultiHop-RAG corpus not found at {corpus_dir}. "
                "Run scripts/download_datasets.sh first."
            )
        corpus_hashes = _hash_directory(corpus_dir)

        # ---- 2. Snapshot prompts and ontology files ----
        prompt_dir = Path("config/prompts")
        ontology   = Path("config/ontology.yaml")
        prompt_hashes = _hash_directory(prompt_dir)
        ontology_hash = sha256_file(ontology) if ontology.exists() else None

        # ---- 3. Capture model/version strings ----
        # resolve_model() gives the model that will actually serve the run
        # (MODEL env, e.g. an OpenRouter slug, overrides config.yaml); the
        # configured value is kept alongside so drift is visible.
        models = {
            "embedding_primary":   cfg.embedding["primary_model"],
            "embedding_secondary": cfg.embedding["secondary_model"],
            "extractor":           cfg.extraction["backend"],
            "extractor_model":     cfg.extraction.get(
                f"{cfg.extraction['backend'].split('_')[0]}_model",
                cfg.extraction.get("rebel_model"),
            ),
            "reader_backend":      cfg.reader["backend"],
            "reader_model_configured":    cfg.reader["model"],
            "reader_model_resolved":      resolve_model(cfg.reader["model"]),
            "single_fact_model_resolved": resolve_model(
                (cfg.single_fact or {}).get("model")),
            "llm_base_url":        env.OPENAI_BASE_URL,
        }

        # ---- 3b. Freeze the accelerator services actually used ----
        accelerators = {
            "embedding_service": _service_snapshot("EMBEDDING_SERVICE_URL"),
            "rebel_service":     _service_snapshot("REBEL_SERVICE_URL"),
        }

        # ---- 4. Build manifest ----
        manifest: dict[str, Any] = {
            "run_id":          env.EXPERIMENT_RUN_ID,
            "created_utc":     datetime.now(timezone.utc).isoformat(),
            "git_revision":    _git_revision(),
            "python_version":  sys.version,
            "platform":        platform.platform(),
            "global_seed":     cfg.experiment.global_seed,
            "split_ratios":    cfg.experiment.document_disjoint_split,
            "execution":       cfg.execution,
            "chunking":        cfg.chunking,
            "embedding":       cfg.embedding,
            "extraction":      cfg.extraction,
            "ontology_hash":   ontology_hash,
            "prompt_hashes":   prompt_hashes,
            "models":          models,
            "accelerators":    accelerators,
            "corpus_file_hashes": corpus_hashes,
        }
        manifest["manifest_self_hash"] = sha256_json(manifest)

        out_path = manifests_dir / f"manifest_{env.EXPERIMENT_RUN_ID}.json"
        out_path.write_text(json.dumps(manifest, indent=2))
        log.info("phase1.manifest_written",
                 path=str(out_path),
                 n_corpus_files=len(corpus_hashes),
                 self_hash=manifest["manifest_self_hash"])

    except Exception as e:
        log.exception("phase1.failure", error=str(e))
        raise
