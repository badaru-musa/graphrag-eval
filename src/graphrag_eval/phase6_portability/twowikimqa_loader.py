# src/graphrag_eval/phase6_portability/twowikimqa_loader.py
"""Sample 2WikiMultiHopQA development questions with deterministic seeding."""
from __future__ import annotations

import json

from huggingface_hub import hf_hub_download
import numpy as np


def _normalize_example(ex: dict) -> dict:
    """Normalize either upstream schema (list-of-pairs or column dict) into one
    record whose evidence rows carry the supporting *sentence text*, so gold can
    be mapped to chunks with the same provenance logic as the primary benchmark.
    """
    supporting = ex.get("supporting_facts", [])
    if isinstance(supporting, dict):
        gold_pairs = list(zip(supporting.get("title", []),
                              supporting.get("sent_id", [])))
    else:
        gold_pairs = [(row[0], row[1] if len(row) > 1 else -1)
                      for row in supporting if row]

    context = ex.get("context", [])
    if isinstance(context, dict):
        context_titles = list(context.get("title", []))
        context_sents = list(context.get("sentences", []))
    else:
        context_titles = [row[0] for row in context if len(row) >= 2]
        context_sents = [row[1] for row in context if len(row) >= 2]
    sent_lookup = {t: s for t, s in zip(context_titles, context_sents)}

    evidence = []
    for title, sent_id in gold_pairs:
        sents = sent_lookup.get(title, [])
        fact = ""
        if isinstance(sent_id, int) and 0 <= sent_id < len(sents):
            fact = sents[sent_id]
        evidence.append({"url": title, "source": title, "fact": fact})

    return {
        "qid": ex.get("_id") or ex.get("id"),
        "query": ex["question"],
        "answer": ex["answer"],
        "evidence_list": evidence,
        "question_type": ex.get("type", "compositional"),
        "context_titles": context_titles,
        "context_sents": context_sents,
        "split": "test",
        "dataset": "2wikimqa",
    }


def sample_twowikimqa(n: int = 250, seed: int = 42) -> list[dict]:
    # Loading through datasets converts every repository split. The upstream
    # train JSON contains mixed shapes in ``evidences``, so read dev directly.
    path = hf_hub_download(
        repo_id="voidful/2WikiMultihopQA",
        filename="dev.json",
        repo_type="dataset",
    )
    with open(path, encoding="utf-8") as handle:
        examples = json.load(handle)
    if n > len(examples):
        raise ValueError(
            f"Requested {n} 2Wiki samples, but dev.json has {len(examples)}"
        )

    rng = np.random.default_rng(seed)
    indices = rng.choice(len(examples), size=n, replace=False)
    return [_normalize_example(examples[int(index)]) for index in indices]
