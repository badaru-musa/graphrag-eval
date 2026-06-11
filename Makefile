# Makefile
SHELL := /bin/bash
COMPOSE := docker compose

.PHONY: build up down logs neo4j-shell embedding-server embedding-check rebel-server rebel-check accelerator-check run-all clean test lint

build:
	$(COMPOSE) build

up:
	$(COMPOSE) up -d neo4j runner

down:
	$(COMPOSE) down

logs:
	$(COMPOSE) logs -f runner

neo4j-shell:
	$(COMPOSE) exec neo4j cypher-shell -u neo4j -p $$NEO4J_PASSWORD

embedding-server:
	bash scripts/start_embedding_server.sh

embedding-check:
	curl -fsS http://127.0.0.1:8766/health
	$(COMPOSE) exec -T runner python -c "from graphrag_eval.utils.embed_client import EmbedClient; c = EmbedClient('BAAI/bge-small-en-v1.5'); print(c.health())"

rebel-server:
	bash scripts/start_rebel_server.sh

rebel-check:
	curl -fsS http://127.0.0.1:8767/health
	$(COMPOSE) exec -T runner python -c "from graphrag_eval.phase3_kg.extractor_rebel import RebelExtractor; print(RebelExtractor().health())"

accelerator-check: embedding-check rebel-check

download:
	$(COMPOSE) exec runner bash scripts/download_datasets.sh

run-all: accelerator-check
	$(COMPOSE) exec runner bash scripts/run_all_phases.sh

test:
	$(COMPOSE) exec runner pytest -q -o addopts=''

lint:
	$(COMPOSE) exec runner ruff check src tests

clean:
	rm -rf data/interim/* data/processed/* data/indexes/* artifacts/*
