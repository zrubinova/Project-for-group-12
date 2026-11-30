"""Step 5 (Member 3): evaluate Systems A, B, C on the 1,000 test questions. STUB.

Input:   data/eval/test_questions.parquet (made by 01_prepare_data.py)
Outputs: results/answers_{A,B,C}.jsonl  (one line per question, resumable)
         results/eval_summary.csv
         results/figures/*.png

Metrics
  EM, F1           evaluate.load("squad_v2"); a refusal is predicted as ""
  hallucination    share of unanswerable questions that got an answer
  recall@5         gold_chunk_id among the retrieved chunk_ids (B and C)
  citation rate    share of answers citing the gold chunk or its article
  latency          p50 / p95 of Result.latency_s
  cost             $0 locally vs. a paid API's published price x tokens
"""

import wikirag  # noqa: F401


def main() -> None:
    raise NotImplementedError


if __name__ == "__main__":
    main()
