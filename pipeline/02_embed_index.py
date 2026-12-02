"""Step 2 (Member 1): embed the chunks and build the FAISS indexes.

Outputs
  data/embeddings/part_XXXX.npy (+ .json)   checkpointed embeddings (float32, normalised)
  data/index_{size}_{flat,ivf}.faiss
  results/embed_stats.csv                   embedding time and throughput per size
  results/index_build.csv                   build time, peak RAM and file size per index

Because the corpora are nested, only the largest one is embedded; the index for a
smaller size uses the first N embeddings. Parts are cut at every size boundary, so
the embedding time for each size can be read off directly.

Embedding is resumable: a finished part is never redone, so after a crash or Ctrl+C
just run the script again.

Run
  uv run pipeline/02_embed_index.py                  # all sizes that 01 produced
  uv run pipeline/02_embed_index.py --sizes 10k      # quick run
"""
import wikirag  # noqa: F401  (must be first: sets the OpenMP fix before faiss/torch load)

import argparse
import csv
import hashlib
import json
import math

import faiss
import numpy as np
import polars as pl

from wikirag.config import (
    EMB_DIR,
    EMBED_BATCH,
    EMBED_DIM,
    EMBED_FP16,
    EMBED_MODEL,
    RESULTS_DIR,
    SEED,
    SIZES,
    chunks_path,
    index_path,
)
from wikirag.measure import measure
from wikirag.retrieval import embedding_model

PART_ROWS = 50_000


def part_boundaries(n_total: int) -> list[tuple[int, int]]:
    """[start, end) ranges of at most PART_ROWS rows that also break at every size."""
    cuts = set(range(0, n_total, PART_ROWS)) | {n for n in SIZES.values() if n < n_total} | {n_total}
    cuts = sorted(cuts)
    return list(zip(cuts[:-1], cuts[1:]))


def fingerprint(texts: list[str]) -> str:
    """Identifies the exact chunk texts + model settings of one part, so a cached part
    is reused only if neither the chunks nor the embedding settings have changed."""
    h = hashlib.sha1(f"{EMBED_MODEL}|fp16={EMBED_FP16}".encode())
    for t in texts:
        h.update(t.encode("utf-8"))
        h.update(b"\0")
    return h.hexdigest()


def embed_all(texts: list[str], batch_size: int) -> tuple[np.ndarray, list[dict]]:
    EMB_DIR.mkdir(parents=True, exist_ok=True)
    model = None
    parts, timings = [], []
    for i, (lo, hi) in enumerate(part_boundaries(len(texts))):
        npy, meta = EMB_DIR / f"part_{i:04d}.npy", EMB_DIR / f"part_{i:04d}.json"
        fp = fingerprint(texts[lo:hi])
        info = json.loads(meta.read_text()) if meta.exists() else {}
        if npy.exists() and info.get("rows") == [lo, hi] and info.get("fingerprint") == fp:
            print(f"  part {i} [{lo:,}, {hi:,}) cached")
        else:
            if model is None:
                model = embedding_model()
                print(f"  loaded {EMBED_MODEL} on {model.device} (fp16={EMBED_FP16})")
            with measure() as m:
                emb = model.encode(
                    texts[lo:hi], batch_size=batch_size, convert_to_numpy=True, show_progress_bar=False
                ).astype(np.float32)
                emb /= np.linalg.norm(emb, axis=1, keepdims=True)  # normalise in float32
            np.save(npy, emb)
            info = {"rows": [lo, hi], "fingerprint": fp, "seconds": m.seconds,
                    "peak_rss_mb": m.peak_rss_mb, "device": str(model.device)}
            meta.write_text(json.dumps(info))
            print(f"  part {i} [{lo:,}, {hi:,}) {m.seconds:.1f}s ({(hi - lo) / m.seconds:,.0f} chunks/s)", flush=True)
        parts.append(np.load(npy))
        timings.append(info)
    return np.concatenate(parts), timings


def ivf_nlist(n: int) -> int:
    # Rule of thumb ~4*sqrt(N) lists, but keep >= 39 training points per list (FAISS warns below that).
    return max(1, min(int(4 * math.sqrt(n)), n // 39))


def build_flat(emb: np.ndarray) -> faiss.Index:
    index = faiss.IndexFlatIP(EMBED_DIM)
    index.add(emb)
    return index


def build_ivf(emb: np.ndarray) -> faiss.Index:
    nlist = ivf_nlist(len(emb))
    quantizer = faiss.IndexFlatIP(EMBED_DIM)
    index = faiss.IndexIVFFlat(quantizer, EMBED_DIM, nlist, faiss.METRIC_INNER_PRODUCT)
    rng = np.random.default_rng(SEED)
    n_train = min(len(emb), max(nlist * 64, 50_000))
    index.train(emb[rng.choice(len(emb), n_train, replace=False)])
    index.add(emb)
    return index


def write_csv(name: str, rows: list[dict]) -> None:
    with open(RESULTS_DIR / name, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sizes", nargs="+", choices=list(SIZES), help="default: every size 01 produced")
    ap.add_argument("--batch-size", type=int, default=EMBED_BATCH)
    args = ap.parse_args()
    RESULTS_DIR.mkdir(exist_ok=True)

    sizes = args.sizes or [s for s in SIZES if chunks_path(s).exists()]
    if not sizes:
        raise SystemExit("no chunks_*.parquet found - run 01_prepare_data.py first")
    sizes = sorted(sizes, key=SIZES.get)
    largest = sizes[-1]

    print(f"embedding {SIZES[largest]:,} chunks from {chunks_path(largest).name}")
    texts = pl.read_parquet(chunks_path(largest), columns=["text"])["text"].to_list()
    emb, timings = embed_all(texts, args.batch_size)

    embed_rows, build_rows = [], []
    for size in sizes:
        n = SIZES[size]
        done = [t for t in timings if t["rows"][1] <= n]
        secs = sum(t["seconds"] for t in done)
        embed_rows.append(
            {
                "size": size,
                "chunks": n,
                "embed_seconds": round(secs, 1),
                "chunks_per_s": round(n / secs) if secs else None,
                "peak_rss_mb": round(max(t["peak_rss_mb"] for t in done)),
                "embeddings_mb": round(n * EMBED_DIM * 4 / 2**20, 1),
                "device": done[-1]["device"],
            }
        )
        for kind, build in (("flat", build_flat), ("ivf", build_ivf)):
            with measure() as m:
                index = build(emb[:n])
            path = index_path(size, kind)
            faiss.write_index(index, str(path))
            build_rows.append(
                {
                    "size": size,
                    "index": kind,
                    "nlist": getattr(index, "nlist", None),
                    "build_seconds": round(m.seconds, 2),
                    "peak_rss_mb": round(m.peak_rss_mb),
                    "index_mb": round(path.stat().st_size / 2**20, 1),
                }
            )
            print(f"  {path.name}: {m.seconds:.1f}s, {build_rows[-1]['index_mb']} MB")

    write_csv("embed_stats.csv", embed_rows)
    write_csv("index_build.csv", build_rows)
    print("done.")


if __name__ == "__main__":
    main()
