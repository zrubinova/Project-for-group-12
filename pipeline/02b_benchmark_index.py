"""Step 2b (Member 1): search speed vs. retrieval quality for every size and index.

For each corpus size, compares the exact index (flat) with the approximate one (IVF)
at several nprobe values (how many of the IVF clusters are searched per query).

Metrics (on the test questions from 01_prepare_data.py)
  recall@1, recall@5     share of answerable questions whose gold chunk is in the top 1 / top 5
  ann_overlap@5          share of the exact top 5 that IVF also returns (1.0 = same as flat)
  search_ms_p50 / p95    FAISS search time per single query
  embed_ms_p50           time to embed one question (the same for every index)

Output: results/retrieval_bench.csv

Run
  uv run pipeline/02b_benchmark_index.py
"""
import wikirag  # noqa: F401  (must be first: sets the OpenMP fix before faiss/torch load)

import argparse
import csv
import time

import faiss
import numpy as np
import polars as pl

from wikirag.config import RESULTS_DIR, SIZES, TOP_K, index_path, questions_path
from wikirag.retrieval import embed_queries

NPROBES = (1, 4, 16, 64)


def per_query_ms(index: faiss.Index, q: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Search one query at a time (as a user would) and time each search."""
    ids = np.empty((len(q), k), dtype=np.int64)
    ms = np.empty(len(q))
    for i in range(len(q)):
        t = time.perf_counter()
        _, ids[i : i + 1] = index.search(q[i : i + 1], k)
        ms[i] = (time.perf_counter() - t) * 1000
    return ids, ms


def recall_at(ids: np.ndarray, gold: np.ndarray, k: int) -> float:
    return float((ids[:, :k] == gold[:, None]).any(axis=1).mean())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sizes", nargs="+", choices=list(SIZES))
    ap.add_argument("--threads", type=int, default=1, help="FAISS threads (1 = one user's query)")
    args = ap.parse_args()
    faiss.omp_set_num_threads(args.threads)

    sizes = args.sizes or [s for s in SIZES if index_path(s, "flat").exists()]
    qs = pl.read_parquet(questions_path("test")).filter(~pl.col("is_impossible"))
    questions, gold = qs["question"].to_list(), qs["gold_chunk_id"].to_numpy()
    print(f"{len(questions)} answerable test questions")

    q = embed_queries(questions)  # batch, for the searches below
    embed_ms = []
    for text in questions[:100]:  # single-question embedding latency
        t = time.perf_counter()
        embed_queries([text])
        embed_ms.append((time.perf_counter() - t) * 1000)
    embed_p50 = float(np.median(embed_ms))

    rows = []
    for size in sizes:
        flat = faiss.read_index(str(index_path(size, "flat")))
        exact_ids, ms = per_query_ms(flat, q, TOP_K)
        configs = [("flat", None, exact_ids, ms)]
        ivf = faiss.read_index(str(index_path(size, "ivf")))
        for nprobe in NPROBES:
            if nprobe > ivf.nlist:
                continue
            ivf.nprobe = nprobe
            ids, ms = per_query_ms(ivf, q, TOP_K)
            configs.append(("ivf", nprobe, ids, ms))

        for kind, nprobe, ids, ms in configs:
            overlap = np.mean([len(set(a) & set(b)) / TOP_K for a, b in zip(ids, exact_ids)])
            rows.append(
                {
                    "size": size,
                    "index": kind,
                    "nprobe": nprobe,
                    "recall@1": round(recall_at(ids, gold, 1), 4),
                    "recall@5": round(recall_at(ids, gold, 5), 4),
                    "ann_overlap@5": round(float(overlap), 4),
                    "search_ms_p50": round(float(np.median(ms)), 3),
                    "search_ms_p95": round(float(np.percentile(ms, 95)), 3),
                    "embed_ms_p50": round(embed_p50, 2),
                }
            )
            r = rows[-1]
            label = kind if nprobe is None else f"ivf/{nprobe}"
            print(f"  {size:>4} {label:<7} R@5={r['recall@5']:.3f}  overlap={r['ann_overlap@5']:.3f}  "
                  f"p50={r['search_ms_p50']:.2f}ms  p95={r['search_ms_p95']:.2f}ms")

    RESULTS_DIR.mkdir(exist_ok=True)
    with open(RESULTS_DIR / "retrieval_bench.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("done. Pick DEFAULT_NPROBE in src/wikirag/config.py from this table.")


if __name__ == "__main__":
    main()
