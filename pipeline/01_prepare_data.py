"""Step 1 (Member 1): build the chunk corpus and the evaluation question sets.

Outputs
  data/chunks_{10k,100k,1m}.parquet   chunk_id, title, url, text, source, squad_context_id
  data/eval/{dev,test}_questions.parquet
  results/prepare_log.csv             time and chunk count after every batch
  results/prepare_stats.csv           one row per corpus size

How the corpus is built
  * Every SQuAD v2 validation paragraph becomes one chunk (source="squad"). These are
    the gold passages: SQuAD was written on 2016 Wikipedia, so its paragraphs do not
    appear verbatim in the 2023 dump, and inserting them is the only way to know which
    chunk holds the answer.
  * The rest are 2023 Wikipedia chunks (source="wiki") that act as distractors.
    Articles whose title is a SQuAD validation article are skipped, so there are no
    near-duplicate copies of the gold paragraphs.
  * Sizes are nested: chunks_10k is the first 10k rows of chunks_100k, which is the
    first 100k rows of chunks_1m. So a chunk_id means the same chunk at every size,
    and 02_embed_index.py only has to embed the 1M corpus once.

Run
  uv run pipeline/01_prepare_data.py                 # all sizes up to 1M
  uv run pipeline/01_prepare_data.py --max-size 10k  # quick run for the team
"""
import wikirag  # noqa: F401  (must be first: sets the OpenMP fix before faiss/torch load)

import argparse
import csv
import time

import polars as pl
import pyarrow.parquet as pq
from datasets import load_dataset
from huggingface_hub import HfApi, hf_hub_download

from wikirag.chunking import chunk_articles, clean_articles
from wikirag.config import (
    CHUNK_OVERLAP,
    CHUNK_WORDS,
    INTERIM_DIR,
    N_DEV_QUESTIONS,
    N_TEST_QUESTIONS,
    RAW_DIR,
    RESULTS_DIR,
    SEED,
    SIZES,
    SQUAD_DATASET,
    WIKI_CONFIG,
    WIKI_DATASET,
    chunks_path,
    questions_path,
    squad_context_id,
    wiki_url,
)
from wikirag.measure import measure

CHUNK_SCHEMA = {
    "title": pl.String,
    "url": pl.String,
    "text": pl.String,
    "source": pl.String,
    "squad_context_id": pl.String,
}


# --------------------------------------------------------------------------- SQuAD
def load_squad_validation() -> pl.DataFrame:
    ds = load_dataset(SQUAD_DATASET, split="validation")
    df = pl.from_arrow(ds.data.table)
    return df.select(
        pl.col("id").alias("qid"),
        pl.col("title").str.replace_all("_", " "),
        "context",
        "question",
        pl.col("answers").struct.field("text").alias("answers"),
        pl.col("answers").struct.field("answer_start").alias("answer_starts"),
    ).with_columns(
        is_impossible=pl.col("answers").list.len() == 0,
        squad_context_id=pl.col("context").map_elements(squad_context_id, return_dtype=pl.String),
    )


def squad_chunks(squad: pl.DataFrame) -> pl.DataFrame:
    return (
        squad.unique("squad_context_id", keep="first", maintain_order=True)
        .select(
            "title",
            pl.col("title").map_elements(wiki_url, return_dtype=pl.String).alias("url"),
            pl.col("context").str.replace_all(r"\s+", " ").str.strip_chars().alias("text"),
            pl.lit("squad").alias("source"),
            "squad_context_id",
        )
        .cast(CHUNK_SCHEMA)
    )


def make_question_sets(squad: pl.DataFrame, gold: pl.DataFrame) -> dict[str, pl.DataFrame]:
    """Disjoint dev and test sets, each half answerable and half unanswerable."""
    q = squad.join(gold, on="squad_context_id", how="left").select(
        "qid", "title", "question", "answers", "answer_starts", "is_impossible",
        "squad_context_id", "gold_chunk_id",
    )
    sets: dict[str, list[pl.DataFrame]] = {"test": [], "dev": []}
    for impossible in (False, True):
        pool = q.filter(pl.col("is_impossible") == impossible).sample(
            fraction=1.0, shuffle=True, seed=SEED
        )
        n_test, n_dev = N_TEST_QUESTIONS // 2, N_DEV_QUESTIONS // 2
        sets["test"].append(pool.slice(0, n_test))
        sets["dev"].append(pool.slice(n_test, n_dev))
    return {
        name: pl.concat(parts).sample(fraction=1.0, shuffle=True, seed=SEED)
        for name, parts in sets.items()
    }


# ----------------------------------------------------------------------- Wikipedia
def wiki_shard_files() -> list[str]:
    files = HfApi().list_repo_files(WIKI_DATASET, repo_type="dataset")
    return sorted(f for f in files if f.startswith(WIKI_CONFIG + "/") and f.endswith(".parquet"))


def chunk_wikipedia(needed: int, exclude_titles: set[str], batch_rows: int, log_rows: list) -> int:
    """Stream Wikipedia shard by shard, batch by batch, writing chunk parts to
    data/interim/wiki_chunks/. Stops once `needed` chunks exist. Returns the count."""
    out_dir = INTERIM_DIR / "wiki_chunks"
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.parquet"):
        old.unlink()

    total, part = 0, 0
    t0, download_s = time.perf_counter(), 0.0  # logged time excludes downloading
    exclude = sorted(exclude_titles)
    for shard in wiki_shard_files():
        print(f"downloading {shard} ...", flush=True)
        t_dl = time.perf_counter()
        local = hf_hub_download(WIKI_DATASET, shard, repo_type="dataset", local_dir=RAW_DIR / "wikipedia")
        download_s += time.perf_counter() - t_dl
        for batch in pq.ParquetFile(local).iter_batches(batch_size=batch_rows, columns=["title", "text"]):
            articles = pl.from_arrow(batch).filter(~pl.col("title").is_in(exclude))
            chunks = (
                chunk_articles(clean_articles(articles))
                .select(
                    "title",
                    pl.col("title").map_elements(wiki_url, return_dtype=pl.String).alias("url"),
                    "text",
                    pl.lit("wiki").alias("source"),
                    pl.lit(None, dtype=pl.String).alias("squad_context_id"),
                )
                .cast(CHUNK_SCHEMA)
            )
            chunks.write_parquet(out_dir / f"part_{part:05d}.parquet")
            part += 1
            total += chunks.height
            log_rows.append(
                {"elapsed_s": round(time.perf_counter() - t0 - download_s, 2), "articles": articles.height, "wiki_chunks": total}
            )
            print(f"  {total:>9,} chunks", end="\r", flush=True)
            if total >= needed:
                print()
                return total
        print()
    return total


# ------------------------------------------------------------------------------ main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--max-size", choices=list(SIZES), default="1m", help="largest corpus to build")
    ap.add_argument("--batch-rows", type=int, default=2_000, help="articles per Polars batch")
    args = ap.parse_args()

    RESULTS_DIR.mkdir(exist_ok=True)
    questions_path("test").parent.mkdir(parents=True, exist_ok=True)
    sizes = {k: v for k, v in SIZES.items() if v <= SIZES[args.max_size]}

    print("loading SQuAD v2 validation ...")
    squad = load_squad_validation()
    gold = squad_chunks(squad)
    print(f"  {squad.height:,} questions, {gold.height:,} gold paragraphs")

    print("chunking Wikipedia ...")
    log_rows: list[dict] = []
    needed = max(sizes.values()) - gold.height
    with measure() as m_chunk:
        n_wiki = chunk_wikipedia(needed, set(squad["title"].unique()), args.batch_rows, log_rows)
    print(f"  {n_wiki:,} wiki chunks in {m_chunk.seconds:.0f}s, peak RAM {m_chunk.peak_rss_mb:,.0f} MB")

    # Shuffle once with a fixed seed; every size is then a prefix -> nested corpora.
    wiki = (
        pl.read_parquet((INTERIM_DIR / "wiki_chunks" / "*.parquet").as_posix())
        .sample(fraction=1.0, shuffle=True, seed=SEED)
        .head(needed)
    )
    corpus = pl.concat([gold, wiki]).with_row_index("chunk_id").with_columns(pl.col("chunk_id").cast(pl.Int64))

    gold_ids = corpus.filter(pl.col("source") == "squad").select("squad_context_id", gold_chunk_id="chunk_id")
    for name, qs in make_question_sets(squad, gold_ids).items():
        qs.write_parquet(questions_path(name))
        print(f"  {name}: {qs.height} questions ({qs['is_impossible'].sum()} unanswerable)")

    stats = []
    for size, n in sizes.items():
        if corpus.height < n:
            print(f"  skipping {size}: only {corpus.height:,} chunks available")
            continue
        path = chunks_path(size)
        sub = corpus.head(n)
        sub.write_parquet(path)
        # Chunking time for this size: first log entry where enough wiki chunks existed.
        need_wiki = n - gold.height
        t = next((r["elapsed_s"] for r in log_rows if r["wiki_chunks"] >= need_wiki), None)
        stats.append(
            {
                "size": size,
                "chunks": n,
                "squad_chunks": gold.height,
                "wiki_chunks": need_wiki,
                "chunk_seconds": t,
                "avg_words": round(sub["text"].str.count_matches(" ").mean() + 1, 1),
                "parquet_mb": round(path.stat().st_size / 2**20, 1),
                "peak_rss_mb": round(m_chunk.peak_rss_mb),
                "chunk_words": CHUNK_WORDS,
                "chunk_overlap": CHUNK_OVERLAP,
            }
        )
        print(f"  wrote {path.name}: {n:,} chunks, {stats[-1]['parquet_mb']} MB")

    for name, rows in (("prepare_log.csv", log_rows), ("prepare_stats.csv", stats)):
        with open(RESULTS_DIR / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    print("done.")


if __name__ == "__main__":
    main()
