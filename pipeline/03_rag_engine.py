<<<<<<< HEAD
"""Step 3 (Member 2): calibrate the similarity threshold of the RAG engine (System C).

The engine itself lives in src/wikirag/rag.py (a file name starting with a digit
cannot be imported). This script picks SIM_THRESHOLD, the score below which the
system says "I don't know" without even asking the LLM.

Method (dev questions only - never the test set)
  * For each dev question, take the cosine similarity of the best retrieved chunk.
  * Compare the scores of answerable and unanswerable questions (ROC AUC: 0.5 means
    the score cannot tell them apart, 1.0 means it separates them perfectly).
  * Choose the threshold that keeps KEEP_ANSWERABLE (98%) of answerable questions,
    so the shortcut never costs more than ~2% of the answers we could give, and
    report how many unanswerable questions it catches.

Outputs
  results/threshold_calibration.csv   per-question top-1 scores
  results/threshold_summary.csv       AUC, chosen threshold, what it catches
  results/figures/threshold_hist.png

Run
  uv run pipeline/03_rag_engine.py
Then copy the printed value into SIM_THRESHOLD in src/wikirag/config.py.
"""

import wikirag  # noqa: F401  (must be first: sets the OpenMP fix before faiss/torch load)

import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from wikirag.config import DEFAULT_INDEX, DEFAULT_SIZE, RESULTS_DIR, questions_path
from wikirag.retrieval import embed_queries, get_retriever

KEEP_ANSWERABLE = 0.98


def roc_auc(pos: np.ndarray, neg: np.ndarray) -> float:
    """Probability that a random answerable question scores higher than a random unanswerable one."""
    diff = pos[:, None] - neg[None, :]
    return float((diff > 0).mean() + 0.5 * (diff == 0).mean())


def main() -> None:
    dev = pl.read_parquet(questions_path("dev"))
    retriever = get_retriever(DEFAULT_SIZE, DEFAULT_INDEX)
    scores, ids = retriever.search_vectors(embed_queries(dev["question"].to_list()), k=1)
    dev = dev.with_columns(top1_score=scores[:, 0], gold_is_top1=ids[:, 0] == dev["gold_chunk_id"].to_numpy())

    ans = dev.filter(~pl.col("is_impossible"))["top1_score"].to_numpy()
    unans = dev.filter(pl.col("is_impossible"))["top1_score"].to_numpy()
    auc = roc_auc(ans, unans)
    threshold = float(np.quantile(ans, 1 - KEEP_ANSWERABLE))
    caught = float((unans < threshold).mean())
    lost = float((ans < threshold).mean())

    print(f"dev questions: {len(ans)} answerable, {len(unans)} unanswerable  (size={DEFAULT_SIZE}, index={DEFAULT_INDEX})")
    print(f"top-1 score  answerable:   mean {ans.mean():.3f}  min {ans.min():.3f}")
    print(f"top-1 score  unanswerable: mean {unans.mean():.3f}  min {unans.min():.3f}")
    print(f"ROC AUC (score separates answerable from unanswerable): {auc:.3f}")
    print(f"threshold keeping {KEEP_ANSWERABLE:.0%} of answerable: {threshold:.3f}")
    print(f"  -> refuses {caught:.1%} of unanswerable and {lost:.1%} of answerable dev questions")
    print(f"\nSet SIM_THRESHOLD = {threshold:.2f} in src/wikirag/config.py")

    RESULTS_DIR.mkdir(exist_ok=True)
    dev.select("qid", "is_impossible", "top1_score", "gold_is_top1").write_csv(RESULTS_DIR / "threshold_calibration.csv")
    with open(RESULTS_DIR / "threshold_summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["size", "index", "auc", "keep_answerable", "threshold", "refused_unanswerable", "refused_answerable"])
        w.writerow([DEFAULT_SIZE, DEFAULT_INDEX, round(auc, 4), KEEP_ANSWERABLE, round(threshold, 4),
                    round(caught, 4), round(lost, 4)])

    fig_dir = RESULTS_DIR / "figures"
    fig_dir.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 3.5))
    bins = np.linspace(min(ans.min(), unans.min()), max(ans.max(), unans.max()), 30)
    ax.hist(ans, bins=bins, alpha=0.6, label="answerable")
    ax.hist(unans, bins=bins, alpha=0.6, label="unanswerable")
    ax.axvline(threshold, color="black", linestyle="--", label=f"threshold {threshold:.2f}")
    ax.set_xlabel("cosine similarity of the best retrieved chunk")
    ax.set_ylabel("dev questions")
    ax.set_title(f"Top-1 retrieval score (AUC {auc:.2f})")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "threshold_hist.png", dpi=150)


if __name__ == "__main__":
    main()
=======
"""Step 3 (Member 2): System C - our RAG engine. STUB, to be implemented.

Must expose:
    answer(question: str) -> wikirag.contracts.Result

Plan
  1. hits = wikirag.retrieval.retrieve(question, k=5)
  2. If hits[0].score < SIM_THRESHOLD: refuse without calling the LLM.
  3. Prompt: numbered passages [1]-[5] with titles; answer with a SHORT phrase and
     cite like [2], or reply exactly "I don't know".
  4. LLM: llama_index.llms.ollama.Ollama(model=OLLAMA_MODEL, temperature=0, request_timeout=120)
  5. Parse citations [n] -> chunk_ids; drop numbers that do not exist.
  6. Calibrate SIM_THRESHOLD on data/eval/dev_questions.parquet only (never on test).

Note: a file whose name starts with a digit cannot be imported. Put the real code in
src/wikirag/rag.py (answer, prompt, citation parser) so cli.py, 04 and 05 can import it,
and use this script only to run the threshold calibration on the dev set.
"""

import wikirag  # noqa: F401
from wikirag.contracts import Result


def answer(question: str) -> Result:
    raise NotImplementedError
>>>>>>> 7047b61fb041a1de592d5fa83a7c54aec5aec50f
