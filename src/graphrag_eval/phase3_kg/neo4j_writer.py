# src/graphrag_eval/phase3_kg/neo4j_writer.py
"""Bulk-loads chunks, entities, claims, and relations into Neo4j with provenance."""
from __future__ import annotations
from pathlib import Path
from typing import Iterable
from neo4j import GraphDatabase, Driver
from ..config import load_config
from ..logging_utils import configure_logging

log = configure_logging()


def _driver(cfg) -> Driver:
    return GraphDatabase.driver(cfg.neo4j.uri, auth=(cfg.neo4j.user, cfg.neo4j.password))


def init_schema(config_path: str) -> None:
    cfg = load_config(config_path)
    cypher = Path("config/neo4j/init.cypher").read_text()
    with _driver(cfg) as drv, drv.session(database=cfg.neo4j.database) as s:
        for stmt in [x.strip() for x in cypher.split(";") if x.strip()]:
            s.run(stmt)
    log.info("phase3.schema_initialized")


def clear_variant(cfg, er_variant: str) -> None:
    """Remove one ER condition while retaining shared documents and chunks."""
    with _driver(cfg) as drv, drv.session(database=cfg.neo4j.database) as s:
        s.run(
            "MATCH ()-[r]->() WHERE r.er_variant = $er_variant DELETE r",
            er_variant=er_variant,
        ).consume()
        s.run(
            "MATCH (n) WHERE n.er_variant = $er_variant DETACH DELETE n",
            er_variant=er_variant,
        ).consume()


WRITE_DOC = """
UNWIND $rows AS row
MERGE (d:Document {doc_id: row.doc_id})
  SET d.title=row.title, d.url=row.url, d.published=row.published,
      d.category=row.category, d.author=row.author
MERGE (s:Source {source_id: row.source_id})
  SET s.name=row.source_name
MERGE (d)-[:PUBLISHED_BY]->(s)
"""

WRITE_CHUNK = """
UNWIND $rows AS row
MATCH (d:Document {doc_id: row.doc_id})
MERGE (c:Chunk {chunk_id: row.chunk_id})
  SET c.text=row.text, c.position=row.position,
      c.token_start=row.token_start, c.token_end=row.token_end,
      c.embedding=row.embedding
MERGE (d)-[:HAS_CHUNK]->(c)
"""

WRITE_ENTITY = """
UNWIND $rows AS row
MERGE (e:Entity {canonical_id: row.canonical_id})
  SET e.name=row.name, e.type=row.type,
      e.aliases=row.aliases, e.embedding=row.embedding,
      e.er_variant=row.er_variant
"""

WRITE_MENTIONS = """
UNWIND $rows AS row
MATCH (c:Chunk  {chunk_id: row.chunk_id})
MATCH (e:Entity {canonical_id: row.canonical_id})
MERGE (c)-[m:MENTIONS {
  er_variant: row.er_variant,
  mention_id: row.mention_id
}]->(e)
  SET m.surface=row.surface
"""

WRITE_CLAIMS = """
UNWIND $rows AS row
MATCH (c:Chunk {chunk_id: row.chunk_id})
MERGE (cl:Claim {claim_id: row.claim_id})
  SET cl.text=row.text, cl.er_variant=row.er_variant
MERGE (c)-[:ASSERTS {er_variant: row.er_variant}]->(cl)
WITH cl, row
UNWIND row.entities AS eid
  MATCH (e:Entity {canonical_id: eid})
  MERGE (cl)-[:ABOUT {er_variant: row.er_variant}]->(e)
"""

WRITE_TOPICS = """
UNWIND $rows AS row
MERGE (t:Topic {topic_id: row.topic_id})
  SET t.name=row.name, t.er_variant=row.er_variant
WITH t, row
MATCH (cl:Claim {claim_id: row.claim_id})
MERGE (cl)-[:ABOUT {er_variant: row.er_variant}]->(t)
"""

WRITE_RELATIONS = """
UNWIND $rows AS row
MATCH (h:Entity {canonical_id: row.head})
MATCH (t:Entity {canonical_id: row.tail})
MERGE (h)-[r:RELATED_TO {
  rel: row.rel,
  er_variant: row.er_variant,
  provenance_chunk: row.chunk_id
}]->(t)
"""


def write_batches(cfg, payload: dict[str, list[dict]]) -> None:
    with _driver(cfg) as drv, drv.session(database=cfg.neo4j.database) as s:
        if payload.get("documents"):   s.run(WRITE_DOC,       rows=payload["documents"])
        if payload.get("chunks"):      s.run(WRITE_CHUNK,     rows=payload["chunks"])
        if payload.get("entities"):    s.run(WRITE_ENTITY,    rows=payload["entities"])
        if payload.get("mentions"):    s.run(WRITE_MENTIONS,  rows=payload["mentions"])
        if payload.get("claims"):      s.run(WRITE_CLAIMS,    rows=payload["claims"])
        if payload.get("topics"):      s.run(WRITE_TOPICS,    rows=payload["topics"])
        if payload.get("relations"):   s.run(WRITE_RELATIONS, rows=payload["relations"])
        s.run("CALL db.awaitIndexes(300)").consume()
