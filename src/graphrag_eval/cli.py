# src/graphrag_eval/cli.py
from __future__ import annotations
import typer
from .logging_utils import configure_logging

app = typer.Typer(add_completion=False, help="Query-Stratified GraphRAG Evaluation CLI")
log = configure_logging()


@app.command("phase1")
def phase1(config: str = "config/config.yaml") -> None:
    """Phase 1 — Corpus Freeze & Manifesting."""
    from .phase1_freeze import run as run1
    run1(config)


@app.command("phase2")
def phase2(config: str = "config/config.yaml") -> None:
    """Phase 2 — Primary Benchmark Assembly (multi-hop + single-fact control)."""
    from .phase2_assemble import run as run2
    run2(config)


@app.command("phase3")
def phase3(
    config: str = "config/config.yaml",
    er_variant: str = typer.Option("naive", help="naive | fuzzy | embedding"),
) -> None:
    """Phase 3 — Knowledge Graph Construction (one ER variant per invocation)."""
    from .phase3_kg import build as run3
    run3(config, er_variant)


@app.command("phase4")
def phase4(config: str = "config/config.yaml") -> None:
    """Phase 4 — Retriever Implementation & Dev-Set Tuning."""
    from .phase4_retrievers.tuner import run as run4
    run4(config)


@app.command("phase5")
def phase5(config: str = "config/config.yaml") -> None:
    """Phase 5 — Confirmatory Testing on Held-Out Test Split."""
    from .phase5_eval.stratified_run import run as run5
    run5(config)


@app.command("phase6")
def phase6(config: str = "config/config.yaml") -> None:
    """Phase 6 — Portability Validation (HotpotQA + 2WikiMultiHopQA)."""
    from .phase6_portability import run as run6
    run6(config)


@app.command("init-schema")
def init_schema(config: str = "config/config.yaml") -> None:
    """One-time Neo4j schema bootstrap (constraints + vector + fulltext indexes)."""
    from .phase3_kg.neo4j_writer import init_schema as do
    do(config)


if __name__ == "__main__":
    app()
