# src/graphrag_eval/utils/io.py
"""General-purpose I/O helpers shared across phases.

Design goals (deep-research report §"Phased execution guide" — reproducibility):
  * Deterministic on disk. JSON artifacts are written with sorted keys and a
    trailing newline so byte-for-byte hashes (utils.hashing) are stable across
    runs and machines — the freeze/manifest step depends on this.
  * Atomic writes. Artifacts are written to a temp file in the same directory and
    os.replace()'d into place, so a crashed run never leaves a half-written
    manifest, parquet, or result file that a later phase would silently trust.
  * UTF-8 everywhere, ensure_ascii=False — news/Wikipedia text is full Unicode.
  * Transparent gzip by extension (".gz") for the larger per-query result dumps.

Keep this module dependency-light: stdlib + yaml (already a runtime dep). pandas
is imported lazily inside the parquet helpers so importing this module stays cheap.
"""
from __future__ import annotations

import gzip
import json
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterable, Iterator

__all__ = [
    "ensure_dir",
    "atomic_write_bytes",
    "atomic_write_text",
    "read_json",
    "write_json",
    "read_jsonl",
    "write_jsonl",
    "append_jsonl",
    "read_yaml",
    "read_text",
    "read_parquet",
    "write_parquet",
]


# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
def ensure_dir(path: str | Path) -> Path:
    """Create ``path`` (treated as a directory) and its parents; return it."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def _open(path: Path, mode: str):
    """Open a file, transparently gzip-ing when the suffix is ``.gz``."""
    if path.suffix == ".gz":
        # gzip text modes need an explicit encoding; binary modes pass through.
        if "b" in mode:
            return gzip.open(path, mode)
        return gzip.open(path, mode, encoding="utf-8")
    if "b" in mode:
        return path.open(mode)
    return path.open(mode, encoding="utf-8")


# --------------------------------------------------------------------------- #
# Atomic writes — temp file in the same dir, then os.replace (atomic on POSIX).
# --------------------------------------------------------------------------- #
def atomic_write_bytes(path: str | Path, data: bytes) -> Path:
    """Atomically write ``data`` to ``path`` (parents created as needed)."""
    p = Path(path)
    ensure_dir(p.parent)
    fd, tmp = tempfile.mkstemp(dir=p.parent, prefix=f".{p.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, p)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return p


def atomic_write_text(path: str | Path, text: str) -> Path:
    """Atomically write a UTF-8 string to ``path``."""
    return atomic_write_bytes(path, text.encode("utf-8"))


# --------------------------------------------------------------------------- #
# JSON (single object / artifact)
# --------------------------------------------------------------------------- #
def read_json(path: str | Path) -> Any:
    """Load a single JSON document (optionally gzip-compressed)."""
    with _open(Path(path), "rt") as f:
        return json.load(f)


def write_json(path: str | Path, obj: Any, *, sort_keys: bool = True,
               indent: int = 2) -> Path:
    """Atomically write ``obj`` as JSON.

    Defaults (sorted keys, trailing newline) make the output deterministic so it
    can be content-hashed for the run manifest. Pass ``sort_keys=False`` only
    when key order is semantically meaningful and stability is not required.
    """
    text = json.dumps(obj, sort_keys=sort_keys, indent=indent,
                      ensure_ascii=False) + "\n"
    return atomic_write_text(path, text)


# --------------------------------------------------------------------------- #
# JSON Lines (streamed records: queries, per-query results, manifests of many)
# --------------------------------------------------------------------------- #
def read_jsonl(path: str | Path) -> Iterator[dict]:
    """Yield one JSON object per non-blank line (optionally gzip-compressed)."""
    with _open(Path(path), "rt") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_jsonl(path: str | Path, records: Iterable[dict]) -> Path:
    """Atomically write ``records`` to a ``.jsonl`` file, one object per line."""
    p = Path(path)
    ensure_dir(p.parent)
    buf = "".join(
        json.dumps(rec, ensure_ascii=False, sort_keys=True) + "\n"
        for rec in records
    )
    if p.suffix == ".gz":
        return atomic_write_bytes(p, gzip.compress(buf.encode("utf-8")))
    return atomic_write_text(p, buf)


def append_jsonl(path: str | Path, record: dict) -> None:
    """Append a single record to a ``.jsonl`` file (non-atomic, for streaming).

    Useful for long retriever sweeps where partial progress should survive an
    interruption. Not gzip-aware — use a plain ``.jsonl`` path for append logs.
    """
    p = Path(path)
    ensure_dir(p.parent)
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")


# --------------------------------------------------------------------------- #
# YAML / plain text (read-only convenience; configs are written by hand)
# --------------------------------------------------------------------------- #
def read_yaml(path: str | Path) -> Any:
    """Safe-load a YAML file (config.yaml, ontology.yaml, ...)."""
    import yaml  # runtime dep; imported lazily to keep import cost low
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def read_text(path: str | Path) -> str:
    """Read a UTF-8 text file (e.g. a prompt template)."""
    return Path(path).read_text(encoding="utf-8")


# --------------------------------------------------------------------------- #
# Parquet (tabular artifacts: articles, queries, per-query results)
# pandas is imported lazily so this module stays importable without it.
# --------------------------------------------------------------------------- #
def read_parquet(path: str | Path):
    """Read a parquet file into a pandas DataFrame."""
    import pandas as pd
    return pd.read_parquet(path)


def write_parquet(path: str | Path, df) -> Path:
    """Write a pandas DataFrame to parquet, creating parent dirs as needed.

    Parquet's own writer is not redirected through the atomic helper (it streams
    its own footer), so we write directly but still guarantee the directory.
    """
    p = ensure_dir(Path(path).parent) / Path(path).name
    df.to_parquet(p, index=False)
    return p


@contextmanager
def jsonl_writer(path: str | Path):
    """Context manager yielding a ``write(record)`` callable for streaming JSONL.

    Example
    -------
    >>> with jsonl_writer("artifacts/results/run.jsonl") as write:
    ...     for rec in results:
    ...         write(rec)
    """
    p = Path(path)
    ensure_dir(p.parent)
    f = p.open("w", encoding="utf-8")
    try:
        def write(record: dict) -> None:
            f.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
        yield write
    finally:
        f.close()
