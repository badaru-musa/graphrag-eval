# src/graphrag_eval/phase4_retrievers/vector_cypher.py
"""Neo4j VectorCypherRetriever — seed by vector NN, expand via graph traversal.

Scoring (the report's seed-and-expand formalization, alpha=1, gamma=0):

    s(q, c) = max over seeds v of  s_seed(q, v) + beta * 1 / (1 + pathlen(v, c))

A seed scores s + beta (pathlen 0), its 1-hop neighbors s + beta/2, 2-hop
s + beta/3: a seed always dominates its own expansion and the bonus decays
monotonically with distance, but a strong seed's neighbor may outrank a weaker
seed when their score gap exceeds beta/2 — the multi-hop mechanism under test.
beta ($expand_weight) is tuned on the dev split (phase 4) per the methodology
("tune ... hop depth ... and any graph score weights" on validation only).
"""
from __future__ import annotations
from neo4j import GraphDatabase
from ..utils.embed_client import EmbedClient


HOP_ONE = """
CALL db.index.vector.queryNodes($index, $seed_k, $qvec) YIELD node AS seed, score
OPTIONAL MATCH
  (seed)-[:MENTIONS {er_variant: $er_variant}]->(:Entity)
  <-[:MENTIONS {er_variant: $er_variant}]-(n1:Chunk)
WHERE n1 <> seed
WITH seed, score, collect(DISTINCT n1) AS hop1
UNWIND ([{chunk: seed, hops: 0}] + [c IN hop1 | {chunk: c, hops: 1}]) AS row
WITH row.chunk AS chunk,
     max(score + $expand_weight / (1.0 + row.hops)) AS final_score
RETURN chunk.chunk_id AS chunk_id, final_score
ORDER BY final_score DESC
LIMIT $limit
"""

HOP_TWO = """
CALL db.index.vector.queryNodes($index, $seed_k, $qvec) YIELD node AS seed, score
OPTIONAL MATCH
  (seed)-[:MENTIONS {er_variant: $er_variant}]->(:Entity)
  <-[:MENTIONS {er_variant: $er_variant}]-(n1:Chunk)
WHERE n1 <> seed
OPTIONAL MATCH
  (n1)-[:MENTIONS {er_variant: $er_variant}]->(:Entity)
  <-[:MENTIONS {er_variant: $er_variant}]-(n2:Chunk)
WHERE n2 <> seed AND n2 <> n1
WITH seed, score, collect(DISTINCT n1) AS hop1, collect(DISTINCT n2) AS hop2raw
WITH seed, score, hop1, [c IN hop2raw WHERE NOT c IN hop1] AS hop2
UNWIND ([{chunk: seed, hops: 0}] +
        [c IN hop1 | {chunk: c, hops: 1}] +
        [c IN hop2 | {chunk: c, hops: 2}]) AS row
WITH row.chunk AS chunk,
     max(score + $expand_weight / (1.0 + row.hops)) AS final_score
RETURN chunk.chunk_id AS chunk_id, final_score
ORDER BY final_score DESC
LIMIT $limit
"""


class VectorCypherRetriever:
    def __init__(self, uri: str, user: str, password: str,
                 database: str = "neo4j",
                 index_name: str = "chunk_embedding_idx",
                 encoder_name: str = "BAAI/bge-small-en-v1.5",
                 er_variant: str = "naive"):
        self.driver = GraphDatabase.driver(uri, auth=(user, password))
        self.database = database
        self.index_name = index_name
        self.encoder = EmbedClient(encoder_name)
        self.er_variant = er_variant

    def close(self) -> None:
        self.driver.close()

    def search(self, query: str, top_k: int = 10,
               seed_k: int = 10, hop_depth: int = 1,
               expand_weight: float = 0.1) -> list[tuple[str, float]]:
        qvec = self.encoder.encode([query], normalize_embeddings=True,
                                    convert_to_numpy=True)[0].tolist()
        if hop_depth >= 2:
            cypher = HOP_TWO
        elif hop_depth == 1:
            cypher = HOP_ONE
        else:
            cypher = """
        CALL db.index.vector.queryNodes($index, $limit, $qvec)
        YIELD node, score
        RETURN node.chunk_id AS chunk_id, score AS final_score
        """
        with self.driver.session(database=self.database) as s:
            rows = s.run(cypher, index=self.index_name, qvec=qvec,
                         seed_k=seed_k, limit=top_k,
                         expand_weight=float(expand_weight),
                         er_variant=self.er_variant).data()
        return [(r["chunk_id"], float(r["final_score"])) for r in rows]
