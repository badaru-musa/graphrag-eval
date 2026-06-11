#!/usr/bin/env bash
# scripts/start_embedding_server.sh
# ===================================
# Run the host-side MPS embedding service on your Mac.
# Keep this terminal open for the full duration of the pipeline.
#
# Usage (from project root):
#   bash scripts/start_embedding_server.sh
#
# Env overrides:
#   EMBEDDING_MODEL=BAAI/bge-small-en-v1.5  (default)
#   EMBEDDING_PORT=8766                      (default)
#   EMBEDDING_DEVICE=mps                      (default; no CPU fallback)
#   HOST_PYTHON=python3                       (default)
set -euo pipefail

MODEL="${EMBEDDING_MODEL:-BAAI/bge-small-en-v1.5}"
PORT="${EMBEDDING_PORT:-8766}"
DEVICE="${EMBEDDING_DEVICE:-mps}"
PYTHON="${HOST_PYTHON:-python3}"

echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo " GraphRAG-eval — Host Embedding Server"
echo " Model : $MODEL"
echo " Port  : $PORT"
echo " Device: ${DEVICE}"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

# Check Python dependencies on the host env.
echo "[*] Checking host dependencies …"
"$PYTHON" -c "import sentence_transformers" 2>/dev/null || {
    echo "[*] Installing sentence-transformers …"
    "$PYTHON" -m pip install "sentence-transformers==3.0.1" --quiet
}
"$PYTHON" -c "import torch" 2>/dev/null || {
    echo "[*] Installing torch …"
    "$PYTHON" -m pip install torch --quiet
}
"$PYTHON" -c "import numpy" 2>/dev/null || {
    echo "[*] Installing numpy …"
    "$PYTHON" -m pip install numpy --quiet
}

export EMBEDDING_DEVICE="$DEVICE"
"$PYTHON" - <<'PY'
import os
import platform
import torch

device = os.environ.get("EMBEDDING_DEVICE", "mps")
if device == "mps":
    if platform.machine() != "arm64":
        raise SystemExit("MPS requires an arm64 Python process on Apple Silicon.")
    if not torch.backends.mps.is_built() or not torch.backends.mps.is_available():
        raise SystemExit(
            "PyTorch cannot access MPS. Run this script from a native arm64 "
            "terminal with an MPS-enabled PyTorch installation."
        )
print(f"[*] PyTorch {torch.__version__}; selected device={device}")
PY

echo ""
echo "[*] Starting server — the Docker runner will connect via:"
echo "    http://host.docker.internal:${PORT}"
echo ""
echo "    Make sure your .env contains:"
echo "    EMBEDDING_SERVICE_URL=http://host.docker.internal:${PORT}"
echo ""

export EMBEDDING_MODEL="$MODEL"
export EMBEDDING_PORT="$PORT"

# Run from the project root (handles relative imports in the server script).
cd "$(dirname "$0")/.."
"$PYTHON" scripts/embedding_server.py
