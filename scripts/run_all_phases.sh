#!/usr/bin/env bash
# scripts/run_all_phases.sh — sequential execution of all 6 phases
set -euo pipefail
GRE=/opt/venv/bin/gre

bash scripts/wait_for_neo4j.sh
"$GRE" init-schema
"$GRE" phase1
"$GRE" phase2
"$GRE" phase3 --er-variant naive
"$GRE" phase3 --er-variant fuzzy
"$GRE" phase3 --er-variant embedding
"$GRE" phase4
"$GRE" phase5
"$GRE" phase6
echo "[✓] All phases complete. See artifacts/results/."
