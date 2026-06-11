# src/graphrag_eval/phase6_portability/graph_adapter.py
"""In-memory seed-and-expand retriever mirroring VectorCypherRetriever.

Scoring is identical to the fixed Neo4j Cypher (phase4_retrievers.vector_cypher):

    s(q, c) = max over seeds v of  s_seed(q, v) + beta * 1 / (1 + hops(v, c))

where hops counts chunk->entity->chunk steps over canonical (post-ER) entity
mentions, with per-seed min-hop semantics (a chunk reachable at hop 1 is never
also scored as a hop-2 neighbor of the same seed). beta (expand_weight) is the
value selected on the news dev split — frozen here, per the no-retuning rule.

Why not Neo4j here: the portability corpora would have to share the single
global chunk vector index with the news corpus — `db.index.vector.queryNodes`
cannot be corpus-filtered at query time, so ingesting Wikipedia chunks would
contaminate the primary experiment's graph retrieval. The storage substrate is
the only difference; chunker, extractor, ER variants, encoder, and scoring are
the frozen primary-stack components.
"""
from __future__ import annotations

from collections import defaultdict


class FrozenSeedExpandRetriever:
    """Seed with a dense retriever, expand over shared canonical entities."""

    def __init__(
        self,
        dense,                                   # any .search(query, top_k) -> [(chunk_id, score)]
        chunk_entities: dict[str, set[str]],     # chunk_id -> canonical entity ids
        hop_depth: int = 1,
        expand_weight: float = 0.1,
    ) -> None:
        self.dense = dense
        self.chunk_entities = chunk_entities
        self.hop_depth = int(hop_depth)
        self.expand_weight = float(expand_weight)
        self.entity_chunks: dict[str, set[str]] = defaultdict(set)
        for chunk_id, entities in chunk_entities.items():
            for entity in entities:
                self.entity_chunks[entity].add(chunk_id)

    def _neighbors(self, chunk_id: str) -> set[str]:
        out: set[str] = set()
        for entity in self.chunk_entities.get(chunk_id, ()):
            out |= self.entity_chunks[entity]
        out.discard(chunk_id)
        return out

    def search(self, query: str, top_k: int = 10,
               seed_k: int = 10) -> list[tuple[str, float]]:
        seeds = self.dense.search(query, top_k=seed_k)
        beta = self.expand_weight
        best: dict[str, float] = {}
        for seed_id, score in seeds:
            seeded = score + beta            # hops = 0
            if seeded > best.get(seed_id, float("-inf")):
                best[seed_id] = seeded
            frontier, visited = {seed_id}, {seed_id}
            for hops in range(1, self.hop_depth + 1):
                reached: set[str] = set()
                for chunk_id in frontier:
                    reached |= self._neighbors(chunk_id)
                reached -= visited
                if not reached:
                    break
                expanded = score + beta / (1.0 + hops)
                for chunk_id in reached:
                    if expanded > best.get(chunk_id, float("-inf")):
                        best[chunk_id] = expanded
                visited |= reached
                frontier = reached
        ranked = sorted(best.items(), key=lambda kv: (-kv[1], kv[0]))
        return ranked[:top_k]
