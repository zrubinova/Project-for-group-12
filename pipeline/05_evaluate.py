"""Run A/B/C with durable per-question checkpoints and reproducible settings."""
import argparse
from dataclasses import asdict
from functools import partial
import hashlib
import json
import os
from pathlib import Path

import wikirag  # noqa: F401
import polars as pl
from wikirag import config
from wikirag.metrics import summarize


def file_hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_checkpoint(path: Path) -> list[dict]:
    """Recover a truncated final write; reject corruption anywhere else."""
    if not path.exists():
        return []
    rows = []
    with path.open("rb+") as stream:
        while True:
            start = stream.tell()
            line = stream.readline()
            if not line:
                break
            if not line.endswith(b"\n"):
                stream.truncate(start)
                break
            rows.append(json.loads(line))
    ids = [row["qid"] for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError(f"Duplicate question IDs in {path}")
    return rows


def run(args) -> None:
    questions_file = config.questions_path(args.split)
    questions = pl.read_parquet(questions_file)
    if args.limit:
        # Fixed, approximately balanced subset; never adjust settings from test answers.
        half = args.limit // 2
        questions = pl.concat([
            questions.filter(~pl.col("is_impossible")).head(args.limit - half),
            questions.filter(pl.col("is_impossible")).head(half),
        ])
    if questions.is_empty() or questions["qid"].n_unique() != questions.height:
        raise ValueError("Question set must be nonempty with unique IDs")
    questions = questions.to_dicts()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    inputs = [questions_file]
    if any(s in args.systems for s in ("B", "C")):
        inputs.append(config.chunks_path(args.size))
    if "C" in args.systems:
        inputs.append(config.index_path(args.size, args.index))
    if "B" in args.systems:
        inputs.extend(sorted(config.bm25_path(args.size).glob("*")))
        if not config.bm25_path(args.size).is_dir():
            raise FileNotFoundError("Build BM25 first: python pipeline/04_baselines.py --size " + args.size)
    manifest = {
        "schema_version": 1, "split": args.split, "size": args.size, "index": args.index,
        "systems": args.systems, "threshold": config.SIM_THRESHOLD,
        "nprobe": config.DEFAULT_NPROBE, "k": config.TOP_K, "model": config.OLLAMA_MODEL,
        "question_ids": [q["qid"] for q in questions],
        "inputs": {str(p.resolve()): file_hash(p) for p in inputs if p.is_file()},
        "source": {p.name: file_hash(p) for p in sorted(Path(config.__file__).parent.glob("*.py"))},
        "runner_sha256": file_hash(Path(__file__)),
    }
    manifest_path = output / "manifest.json"
    if manifest_path.exists():
        if json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
            raise ValueError("Run settings, inputs or code changed. Choose a new --output directory.")
    else:
        if list(output.glob("answers_*.jsonl")):
            raise ValueError("Refusing to reuse predictions without a manifest")
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    from wikirag.baselines import answer_bm25, answer_llm_only, get_bm25
    from wikirag.rag import answer, llm
    if "C" in args.systems:
        from wikirag.retrieval import get_retriever, embed_queries

    functions = {"A": answer_llm_only, "B": partial(answer_bm25, size=args.size),
                 "C": partial(answer, size=args.size, index=args.index)}
    summaries = []
    for system in args.systems:
        path = output / f"answers_{system}.jsonl"
        rows = read_checkpoint(path)
        done = {r["qid"] for r in rows}
        if not done.issubset(set(manifest["question_ids"])):
            raise ValueError("Checkpoint contains questions outside this run")
        if len(done) < len(questions):
            # Initialization and a model warm-up are excluded from per-question latency.
            if system == "B":
                get_bm25(args.size)
            if system == "C":
                get_retriever(args.size, args.index)
                embed_queries(["warm up"])
            llm().complete("Reply with OK.")
            with path.open("a", encoding="utf-8") as stream:
                for question in questions:
                    if question["qid"] in done:
                        continue
                    result = functions[system](question["question"])
                    row = {**question, **asdict(result)}
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                    stream.flush()
                    os.fsync(stream.fileno())
                    rows.append(row)
                    print(f"{system}: {len(rows)}/{len(questions)}", flush=True)
        summaries.append(summarize(rows, system))
    pl.DataFrame(summaries).write_csv(output / "eval_summary.csv")
    print(output / "eval_summary.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", choices=config.SIZES, default=config.DEFAULT_SIZE)
    parser.add_argument("--index", choices=config.INDEX_KINDS, default=config.DEFAULT_INDEX)
    parser.add_argument("--split", choices=["dev", "test"], default="test")
    parser.add_argument("--systems", nargs="+", choices=["A", "B", "C"], default=["A", "B", "C"])
    parser.add_argument("--limit", type=int, help="Balanced smoke-test subset; omit for full split")
    parser.add_argument("--output", required=True, help="Separate directory for each experiment")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if len(set(args.systems)) != len(args.systems):
        parser.error("--systems must not contain duplicates")
    run(args)


if __name__ == "__main__":
    main()
