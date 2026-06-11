#!/usr/bin/env python3
"""Host-side REBEL extraction service for Apple Silicon."""
from __future__ import annotations

import json
import os
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer

MODEL_NAME = os.environ.get("REBEL_MODEL", "Babelscape/rebel-large")
PORT = int(os.environ.get("REBEL_PORT", "8767"))
REQUESTED_DEVICE = os.environ.get("REBEL_DEVICE", "mps").lower()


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
    raise RuntimeError(f"Unsupported REBEL_DEVICE={REQUESTED_DEVICE!r}")


try:
    import platform

    import torch
    import transformers
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    DEVICE = _select_device()
    print(f"[rebel_server] device={DEVICE} model={MODEL_NAME}", flush=True)
    print("[rebel_server] Loading model...", flush=True)
    TOKENIZER = AutoTokenizer.from_pretrained(MODEL_NAME)
    MODEL = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME).to(DEVICE)
    MODEL.eval()
    # Reported via /health and frozen into the phase-1 run manifest.
    VERSIONS = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
    }
    print(f"[rebel_server] Ready on 0.0.0.0:{PORT}", flush=True)
except Exception as exc:
    print(f"[rebel_server] FATAL: {exc}", file=sys.stderr)
    sys.exit(1)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args) -> None:
        pass

    def _send(self, code: int, body: dict) -> None:
        payload = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self) -> None:
        if self.path == "/health":
            self._send(
                200,
                {"status": "ok", "model": MODEL_NAME, "device": DEVICE,
                 "versions": VERSIONS},
            )
            return
        self._send(404, {"error": "not found"})

    def do_POST(self) -> None:
        if self.path != "/extract":
            self._send(404, {"error": "not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length))
            if body.get("model", MODEL_NAME) != MODEL_NAME:
                self._send(409, {"error": "requested model does not match server model"})
                return
            texts = body.get("texts") or []
            max_length = int(body.get("max_length", 256))
            num_beams = int(body.get("num_beams", 3))
            if not texts:
                self._send(200, {"outputs": []})
                return

            encoded = TOKENIZER(
                texts,
                return_tensors="pt",
                truncation=True,
                padding=True,
                max_length=max_length,
            ).to(DEVICE)
            with torch.inference_mode():
                generated = MODEL.generate(
                    **encoded,
                    max_length=max_length,
                    num_beams=num_beams,
                    length_penalty=1.0,
                    early_stopping=True,
                )
            outputs = TOKENIZER.batch_decode(generated, skip_special_tokens=False)
            self._send(200, {"outputs": outputs})
        except Exception as exc:
            self._send(500, {"error": str(exc)})


if __name__ == "__main__":
    server = HTTPServer(("0.0.0.0", PORT), Handler)
    print(f"[rebel_server] Serving on http://0.0.0.0:{PORT}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[rebel_server] Stopped.", flush=True)
