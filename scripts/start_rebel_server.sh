#!/usr/bin/env bash
# Run REBEL directly on macOS so PyTorch can use Apple MPS.
set -euo pipefail

MODEL="${REBEL_MODEL:-Babelscape/rebel-large}"
PORT="${REBEL_PORT:-8767}"
DEVICE="${REBEL_DEVICE:-mps}"
PYTHON="${HOST_PYTHON:-python3}"

export PYTORCH_ENABLE_MPS_FALLBACK=1
export REBEL_MODEL="$MODEL"
export REBEL_PORT="$PORT"
export REBEL_DEVICE="$DEVICE"

echo "REBEL host service"
echo "  model:  $MODEL"
echo "  port:   $PORT"
echo "  device: $DEVICE"

# Pin to the same transformers as the runner image (frozen-extractor parity);
# the active version is reported via /health and frozen into the run manifest.
"$PYTHON" -c "import torch, transformers" 2>/dev/null || {
    "$PYTHON" -m pip install "torch>=2.3" "transformers==4.42.4"
}

"$PYTHON" - <<'PY'
import os
import platform
import torch

if os.environ["REBEL_DEVICE"] == "mps":
    if platform.machine() != "arm64":
        raise SystemExit("MPS requires a native arm64 Python process.")
    if not torch.backends.mps.is_built() or not torch.backends.mps.is_available():
        raise SystemExit("PyTorch cannot access Apple MPS.")
print(f"PyTorch {torch.__version__}; MPS is available")
PY

cd "$(dirname "$0")/.."
"$PYTHON" scripts/rebel_server.py
