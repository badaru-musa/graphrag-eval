# src/graphrag_eval/phase4_retrievers/hybrid_cypher.py
"""HybridCypherRetriever — seed by vector + fulltext, then traverse.

Vector scores are cosine-derived in [0, 1] while Lucene fulltext scores are
unbounded, so each source is max-normalized before fusion (the same scheme the
official neo4j-graphrag HybridRetriever uses); a seed found by both sources
takes its best normalized score. Expansion then follows the same
beta-weighted path-length decay as VectorCypherRetriever (over normalized seed
scores), and scores are aggregated per chunk so a chunk can never appear twice
in one result list.
"""
from __future__ import annotations
from neo4j import GraphDatabase
from ..utils.embed_client import EmbedClient


HYBRID_CYPHER = """
CALL {
  CALL db.index.vector.queryNodes($vec_idx, $seed_k, $qvec)
       YIELD node, score
  RETURN node AS seed, score AS s, 'vector' AS src
  UNION ALL
  CALL db.index.fulltext.queryNodes($ft_idx, $qtext)
       YIELD node, score
  RETURN node AS seed, score AS s, 'fulltext' AS src LIMIT $seed_k
}
WITH src, max(s) AS smax, collect({seed: seed, s: s}) AS rows
UNWIND rows AS r
WITH r.seed AS seed,
     max(CASE WHEN smax > 0 THEN r.s / smax ELSE 0.0 END) AS s
OPTIONAL MATCH
  (seed)-[:MENTIONS {er_variant: $er_variant}]->(:Entity)
  <-[:MENTIONS {er_variant: $er_variant}]-(n1:Chunk)
WHERE n1 <> seed
WITH seed, s, collect(DISTINCT n1) AS hop1
UNWIND ([{chunk: seed, hops: 0}] + [c IN hop1 | {chunk: c, hops: 1}]) AS row
WITH row.chunk AS chunk,
     max(s + $expand_weight / (1.0 + row.hops)) AS final_score
RETURN chunk.chunk_id AS chunk_id, final_score
ORDER BY final_score DESC
LIMIT $limit
"""


class HybridCypherRetriever:
    def __init__(self, uri: str, user: str, password: str,
                 database: str = "neo4j",
                 vec_index: str = "chunk_embedding_idx",
                 ft_index:  str = "chunk_fulltext_idx",
                 encoder_name: str = "BAAI/bge-small-en-v1.5",
                 er_variant: str = "naive"):
        self.driver = GraphDatabase.driver(uri, auth=(user, password))
        self.database = database
        self.vec_idx, self.ft_idx = vec_index, ft_index
        self.encoder = EmbedClient(encoder_name)
        self.er_variant = er_variant

    def close(self) -> None:
        self.driver.close()

    def search(self, query: str, top_k: int = 10,
               seed_k: int = 10,
               expand_weight: float = 0.1) -> list[tuple[str, float]]:
        qvec = self.encoder.encode([query], normalize_embeddings=True,
                                    convert_to_numpy=True)[0].tolist()
        with self.driver.session(database=self.database) as s:
            rows = s.run(HYBRID_CYPHER,
                         vec_idx=self.vec_idx, ft_idx=self.ft_idx,
                         qvec=qvec, qtext=query,
                         seed_k=seed_k, limit=top_k,
                         expand_weight=float(expand_weight),
                         er_variant=self.er_variant).data()
        return [(r["chunk_id"], float(r["final_score"])) for r in rows]
