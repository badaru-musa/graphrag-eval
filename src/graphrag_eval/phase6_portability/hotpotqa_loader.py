# src/graphrag_eval/phase6_portability/hotpotqa_loader.py
"""Sample HotpotQA (distractor) dev questions with fixed seed.

Each supporting fact (title, sent_id) is emitted as one evidence row
{"url": title, "fact": <sentence text>} so chunk-level gold can be mapped with
the SAME utils.provenance.gold_chunk_ids logic as the primary benchmark:
the gold chunk is the one containing the supporting sentence, falling back to
all chunks of the gold document when the sentence crosses a chunk boundary.
"""
from __future__ import annotations
from datasets import load_dataset
import numpy as np


def sample_hotpotqa(n: int = 250, seed: int = 42) -> list[dict]:
    ds = load_dataset("hotpot_qa", "distractor", split="validation")
    rng = np.random.default_rng(seed)
    indices = rng.choice(len(ds), size=n, replace=False)
    out = []
    for i in indices:
        ex = ds[int(i)]
        titles = ex["context"]["title"]
        sentences = ex["context"]["sentences"]
        sent_lookup = {t: s for t, s in zip(titles, sentences)}
        evidence = []
        for title, sent_id in zip(ex["supporting_facts"]["title"],
                                  ex["supporting_facts"]["sent_id"]):
            sents = sent_lookup.get(title, [])
            fact = sents[sent_id] if 0 <= sent_id < len(sents) else ""
            evidence.append({"url": title, "source": title, "fact": fact})
        out.append({
            "qid": ex["id"],
            "query": ex["question"],
            "answer": ex["answer"],
            "evidence_list": evidence,
            "question_type": ex["type"],   # comparison | bridge
            "level": ex["level"],
            "context_titles": titles,
            "context_sents":  sentences,
            "split": "test",
            "dataset": "hotpotqa",
        })
    return out
