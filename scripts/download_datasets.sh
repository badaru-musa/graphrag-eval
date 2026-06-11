#!/usr/bin/env bash
# scripts/download_datasets.sh — one-shot dataset downloader.
#
# MultiHop-RAG ships corpus.json + MultiHopRAG.json via Git LFS. A plain
# `git clone` without git-lfs only fetches ~132-byte pointer stubs, which then
# explode downstream as `JSONDecodeError: Expecting value`. To stay robust
# regardless of whether git-lfs is installed, we pull the resolved blobs
# straight from GitHub's LFS media endpoint and verify each is real JSON.
set -euo pipefail

RAW=${1:-./data/raw}
MHR_DIR="$RAW/multihop_rag"
MEDIA_BASE="https://media.githubusercontent.com/media/yixuantt/MultiHop-RAG/main/dataset"

mkdir -p "$MHR_DIR"

fetch_json() {
  # fetch_json <filename>
  local name="$1"
  local dest="$MHR_DIR/$name"
  local tmp="$dest.tmp"
  echo "[*] Fetching $name ..."
  curl -fsSL "$MEDIA_BASE/$name" -o "$tmp"
  # Reject LFS pointer stubs and any non-JSON payload before committing.
  if head -c 64 "$tmp" | grep -q "git-lfs.github.com"; then
    echo "[!] $name came back as a Git LFS pointer, not content." >&2
    rm -f "$tmp"; exit 1
  fi
  python3 -c "import json,sys; json.load(open(sys.argv[1]))" "$tmp" \
    || { echo "[!] $name failed JSON validation." >&2; rm -f "$tmp"; exit 1; }
  mv "$tmp" "$dest"
  echo "    -> $(wc -c < "$dest") bytes OK"
}

echo "[*] Downloading MultiHop-RAG dataset (LFS-resolved) ..."
fetch_json corpus.json
fetch_json MultiHopRAG.json

echo "[*] HotpotQA + 2WikiMultiHopQA are pulled lazily by the HF datasets cache."
echo "[✓] Done. Raw data at $RAW"
