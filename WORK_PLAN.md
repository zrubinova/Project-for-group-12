# Work plan – Group 12 (Wikipedia RAG)

## Setup (everyone)

```bash
brew install ollama && brew services start ollama && ollama pull phi3:mini
uv sync          # creates .venv with Python 3.12 and all packages
```

Run any script with `uv run <script>`. In every new script, `import wikirag` must come
**before** `faiss` / `torch` (macOS OpenMP fix, see `src/wikirag/__init__.py`).

Data never goes into git (`data/` is ignored). Share `data/chunks_*.parquet`,
`data/index_*.faiss` and `data/eval/` through the shared drive.

## Shared contract – agree before changing

All paths and constants live in `src/wikirag/config.py`; the types in `src/wikirag/contracts.py`.

| File | Owner | Contents |
|---|---|---|
| `data/chunks_{10k,100k,1m}.parquet` | M1 | `chunk_id` (= FAISS row), `title`, `url`, `text`, `source` (`squad`/`wiki`), `squad_context_id` |
| `data/index_{size}_{flat,ivf}.faiss` | M1 | normalised MiniLM embeddings, inner product |
| `data/eval/{dev,test}_questions.parquet` | M1 (made in step 01) | `qid`, `question`, `answers`, `answer_starts`, `is_impossible`, `squad_context_id`, `gold_chunk_id` |

```python
from wikirag.retrieval import retrieve        # retrieve(question, k=5, size="1m", index="ivf") -> list[Hit]
answer(question: str) -> Result               # Systems A, B and C all expose this
```

Sizes are nested (10k ⊂ 100k ⊂ 1m), so `chunk_id` and `gold_chunk_id` mean the same at every size.
The ~1.2k SQuAD v2 validation paragraphs are inserted as chunks (they are the gold passages);
the rest are 2023 Wikipedia distractors.

**Dev vs test:** tune the threshold and prompt on `dev` (300). Report final numbers on `test` (1,000) only.

## Member 1 – data and scaling

| Step | Command | Output |
|---|---|---|
| Prepare | `uv run pipeline/01_prepare_data.py [--max-size 10k]` | chunks, question sets, `results/prepare_*.csv` |
| Embed + index | `uv run pipeline/02_embed_index.py` | FAISS indexes, `results/embed_stats.csv`, `results/index_build.csv` |
| Benchmark | `uv run pipeline/02b_benchmark_index.py` | `results/retrieval_bench.csv` (Recall@5 and latency, flat vs IVF nprobe) |

Then set `DEFAULT_NPROBE` in `config.py` and write the "scaling beyond the demo" section.

## Member 2 – RAG engine and CLI

Code in `src/wikirag/rag.py`; `pipeline/03_rag_engine.py` runs threshold calibration; `cli.py` is the demo.
See the docstrings in those files.

## Member 3 – baselines, evaluation, charts

Code in `src/wikirag/baselines.py`; `pipeline/04_baselines.py` builds the BM25 index;
`pipeline/05_evaluate.py` runs A/B/C on the test set and makes the charts.
Do a 50-question dry run early – the full run is ~3,000 Phi-3 calls.
