# src/graphrag_eval/config.py
"""Pydantic-typed loader for config/config.yaml + .env."""
from __future__ import annotations
import os
from pathlib import Path
from typing import Any
import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Neo4jCfg(BaseModel):
    uri: str
    user: str
    password: str
    database: str = "neo4j"
    vector_index: dict[str, Any]
    fulltext_index: dict[str, Any]


class ExperimentCfg(BaseModel):
    name: str
    global_seed: int
    document_disjoint_split: list[float]


class FullConfig(BaseModel):
    experiment: ExperimentCfg
    paths: dict[str, str]
    chunking: dict[str, Any]
    embedding: dict[str, Any]
    extraction: dict[str, Any]
    ontology: dict[str, Any]
    entity_resolution: dict[str, Any]
    retrieval: dict[str, Any]
    neo4j: Neo4jCfg
    reader: dict[str, Any]
    evaluation: dict[str, Any]
    portability: dict[str, Any]
    single_fact: dict[str, Any] = Field(default_factory=dict)
    execution: dict[str, Any] = Field(default_factory=dict)


class EnvSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")
    NEO4J_PASSWORD: str = "neo4j"
    OPENAI_API_KEY: str | None = None
    OPENAI_BASE_URL: str = "https://api.openai.com/v1"
    MODEL: str | None = None
    OLLAMA_HOST: str = "http://ollama:11434"
    EXPERIMENT_RUN_ID: str = "run_dev"


def resolve_model(config_model: str | None = None,
                  default: str = "gpt-4o-mini") -> str:
    """Resolve the active LLM model id.

    Precedence: the MODEL env var (the deployment's single source of truth, e.g.
    an OpenRouter slug like ``google/gemma-4-31b-it:free``) wins over any model
    pinned in config.yaml, which in turn wins over the hard default.
    """
    return os.environ.get("MODEL") or config_model or default


def load_config(path: str | Path = "config/config.yaml") -> FullConfig:
    raw = yaml.safe_load(Path(path).read_text())
    # ${NEO4J_PASSWORD} interpolation
    env = EnvSettings()
    raw["neo4j"]["password"] = env.NEO4J_PASSWORD
    return FullConfig(**raw)
