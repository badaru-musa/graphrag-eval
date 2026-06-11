#!/usr/bin/env python3
"""
scripts/embedding_server.py
============================
Host-side embedding microservice.  Run this DIRECTLY on your Mac — it loads
BAAI/bge-small-en-v1.5 onto the MPS GPU (Apple Silicon) and serves encode()
calls over a plain HTTP API so the Docker runner never needs to load the model.

Start (from the project root):
    bash scripts/start_embedding_server.sh

Or manually:
    EMBEDDING_MODEL=BAAI/bge-small-en-v1.5 EMBEDDING_PORT=8766 \
      EMBEDDING_DEVICE=mps python scripts/embedding_server.py

The runner container reaches it at http://host.docker.internal:8766.
Set EMBEDDING_SERVICE_URL=http://host.docker.internal:8766 in your .env.
"""
from __future__ import annotations

import json
import os
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np

# ── Config ──────────────────────────────────────────────────────────────────
MODEL_NAME = os.environ.get("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
PORT       = int(os.environ.get("EMBEDDING_PORT", "8766"))
REQUESTED_DEVICE = os.environ.get("EMBEDDING_DEVICE", "mps").lower()


# ── Device detection ────────────────────────────────────────────────────────
def _select_device() -> str:
    import torch

    if REQUESTED_DEVICE == "mps":
        if torch.backends.mps.is_built() and torch.backends.mps.is_available():
            return "mps"
        raise RuntimeError("MPS was requested but is not available to PyTorch.")
    if REQUESTED_DEVICE == "cuda":
        if torch.cuda.is_available():
            return "cuda"
        raise RuntimeError("CUDA was requested but is not available to PyTorch.")
    if REQUESTED_DEVICE == "cpu":
        return "cpu"
    if REQUESTED_DEVICE == "auto":
        if torch.backends.mps.is_built() and torch.backends.mps.is_available():
            return "mps"
        if torch.cuda.is_available():
            return "cuda"
        return "cpu"
    raise RuntimeError(f"Unsupported EMBEDDING_DEVICE={REQUESTED_DEVICE!r}")


# ── Model load (once, at startup) ────────────────────────────────────────────
try:
    DEVICE = _select_device()
    print(f"[embedding_server] device={DEVICE}  model={MODEL_NAME}", flush=True)
    print("[embedding_server] Loading — this can take ~30 s the first time …", flush=True)
    import platform as _platform
    import torch as _torch
    import sentence_transformers as _st
    from sentence_transformers import SentenceTransformer
    _ENCODER = SentenceTransformer(MODEL_NAME, device=DEVICE)
    # Warm-up: surfaces any slow first-call overhead (MPS JIT, lazy init, etc.)
    _ENCODER.encode(["warmup"], normalize_embeddings=True, convert_to_numpy=True)
    # Reported via /health and frozen into the phase-1 run manifest.
    VERSIONS = {
        "python": _platform.python_version(),
        "torch": _torch.__version__,
        "sentence_transformers": _st.__version__,
    }
    print(f"[embedding_server] Ready — listening on 0.0.0.0:{PORT}", flush=True)
except Exception as exc:
    print(f"[embedding_server] FATAL: {exc}", file=sys.stderr)
    sys.exit(1)


# ── HTTP handler ─────────────────────────────────────────────────────────────
class _Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args) -> None:
        pass   # suppress per-request access log

    def _send_json(self, code: int, body: dict) -> None:
        payload = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self) -> None:
        if self.path == "/health":
            self._send_json(200, {"status": "ok", "model": MODEL_NAME,
                                  "device": DEVICE, "versions": VERSIONS})
        else:
            self._send_json(404, {"error": "not found"})

    def do_POST(self) -> None:
        if self.path != "/embed":
            self._send_json(404, {"error": "not found"})
            return
        length = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(length)
        try:
            body = json.loads(raw)
        except json.JSONDecodeError as exc:
            self._send_json(400, {"error": str(exc)})
            return

        texts      = body.get("texts", [])
        normalize  = bool(body.get("normalize", False))
        batch_size = int(body.get("batch_size", 64))
        model_name = body.get("model", MODEL_NAME)

        if model_name != MODEL_NAME:
            self._send_json(409, {
                "error": f"server model is {MODEL_NAME!r}, requested {model_name!r}"
            })
            return

        if not texts:
            self._send_json(200, {"embeddings": []})
            return

        try:
            embs: np.ndarray = _ENCODER.encode(
                texts,
                normalize_embeddings=normalize,
                batch_size=batch_size,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
            self._send_json(200, {"embeddings": embs.tolist()})
        except Exception as exc:
            self._send_json(500, {"error": str(exc)})


# ── Entry-point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    server = HTTPServer(("0.0.0.0", PORT), _Handler)
    print(f"[embedding_server] Serving on http://0.0.0.0:{PORT} — Ctrl-C to stop", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[embedding_server] Stopped.", flush=True)
