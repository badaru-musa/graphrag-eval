# src/graphrag_eval/phase3_kg/chunker.py
"""Deterministic 256-token chunker (cl100k_base) with 32-token overlap."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Iterable
import tiktoken


@dataclass(frozen=True, slots=True)
class Chunk:
    chunk_id: str
    doc_id:   str
    text:     str
    token_start: int
    token_end:   int
    position:    int     # 0-based index within the document


class TokenChunker:
    def __init__(self, size_tokens: int = 256, overlap_tokens: int = 32,
                 tokenizer: str = "cl100k_base"):
        if overlap_tokens >= size_tokens:
            raise ValueError("overlap must be smaller than size")
        self.size, self.overlap = size_tokens, overlap_tokens
        self.enc = tiktoken.get_encoding(tokenizer)

    def chunk(self, doc_id: str, text: str) -> Iterable[Chunk]:
        ids = self.enc.encode(text)
        step = self.size - self.overlap
        pos = 0
        for start in range(0, len(ids), step):
            end = min(start + self.size, len(ids))
            piece_ids = ids[start:end]
            piece_txt = self.enc.decode(piece_ids)
            yield Chunk(
                chunk_id=f"{doc_id}::c{pos:04d}",
                doc_id=doc_id,
                text=piece_txt,
                token_start=start,
                token_end=end,
                position=pos,
            )
            pos += 1
            if end == len(ids):
                break
