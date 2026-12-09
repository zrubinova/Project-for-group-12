"""SQuAD-style EM/F1 and project metrics, without network downloads."""
import re
import string
from collections import Counter

import numpy as np


def normalize(text: str) -> str:
    text = text.lower()
    text = "".join(c for c in text if c not in string.punctuation)
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


def scores(prediction: str, answers: list[str]) -> tuple[float, float]:
    pred = normalize(prediction)
    golds = [normalize(a) for a in answers if normalize(a)] or [""]
    exact, f1 = 0.0, 0.0
    for gold in golds:
        exact = max(exact, float(pred == gold))
        p, g = pred.split(), gold.split()
        overlap = sum((Counter(p) & Counter(g)).values())
        value = float(p == g) if not p or not g else 2 * overlap / (len(p) + len(g))
        f1 = max(f1, value)
    return exact, f1


def summarize(rows: list[dict], system: str) -> dict:
    if not rows:
        raise ValueError("No completed predictions to score")
    em_f1 = [scores("" if r["refused"] else r["answer"], r["answers"]) for r in rows]
    impossible = [r for r in rows if r["is_impossible"]]
    answerable = [r for r in rows if not r["is_impossible"]]
    answered = [r for r in rows if not r["refused"]]

    def citation_correct(row):
        # The supplied gold title identifies the source article.
        return any(h["chunk_id"] in row["citations"] and
                   (h["chunk_id"] == row["gold_chunk_id"] or h["title"] == row["title"])
                   for h in row["hits"])

    return {
        "system": system, "n": len(rows),
        "exact_match": 100 * float(np.mean([s[0] for s in em_f1])),
        "f1": 100 * float(np.mean([s[1] for s in em_f1])),
        "hallucination_rate": (sum(not r["refused"] for r in impossible) / len(impossible)
                               if impossible else None),
        "recall_at_5": (sum(any(h["chunk_id"] == r["gold_chunk_id"] for h in r["hits"][:5])
                           for r in answerable) / len(answerable)
                        if answerable and system != "A" else None),
        "citation_rate": (sum(not r["is_impossible"] and citation_correct(r) for r in answered)
                          / len(answered) if answered and system != "A" else None),
        "latency_p50_s": float(np.percentile([r["latency_s"] for r in rows], 50)),
        "latency_p95_s": float(np.percentile([r["latency_s"] for r in rows], 95)),
        "local_api_cost_usd": 0.0,
    }
