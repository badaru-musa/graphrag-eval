#!/usr/bin/env bash
# scripts/wait_for_neo4j.sh — block until bolt is reachable
set -euo pipefail
URI=${1:-bolt://neo4j:7687}
for i in {1..60}; do
  if python -c "from neo4j import GraphDatabase; GraphDatabase.driver('$URI', auth=('neo4j','$NEO4J_PASSWORD')).verify_connectivity()" 2>/dev/null; then
    echo "[✓] Neo4j ready"; exit 0
  fi
  echo "  waiting for Neo4j... ($i/60)"; sleep 2
done
echo "[!] Neo4j did not become ready"; exit 1
