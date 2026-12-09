# Work plan – Group 12 (Wikipedia RAG)

## Setup

You need three things: **Git**, **uv** (installs Python 3.12 and all packages for you,
so you do not need to install Python yourself) and **Ollama** (runs the Phi-3 model).

### Windows (PowerShell)

```powershell
winget install --id Git.Git -e
winget install --id astral-sh.uv -e
winget install --id Ollama.Ollama -e
```

If `winget` is not available, use the installers instead: <https://git-scm.com/download/win>,
<https://docs.astral.sh/uv/getting-started/installation/> and <https://ollama.com/download/windows>.

Close and reopen PowerShell so the new commands are found. Ollama starts by itself in
the background after installing (llama icon in the system tray). Then:

```powershell
git clone https://github.com/zrubinova/Project-for-group-12.git
cd Project-for-group-12
ollama pull phi3:mini      # ~2.3 GB
uv sync                    # creates .venv with Python 3.12 and all packages
```

### macOS

```bash
brew install uv ollama
brew services start ollama   # keeps the Ollama server running in the background
git clone https://github.com/zrubinova/Project-for-group-12.git
cd Project-for-group-12
ollama pull phi3:mini
uv sync
```

### Check that it works (both systems)

```
ollama run phi3:mini "What is the capital of Luxembourg?"
uv run python -c "import wikirag, faiss, torch, polars; print('ok')"
```

### Notes

- Run any script with `uv run <script>`, e.g. `uv run pipeline/01_prepare_data.py`. Same command on Windows and macOS.
- In every new script, `import wikirag` must come **before** `faiss` / `torch`
  (needed on macOS, harmless on Windows – see `src/wikirag/__init__.py`).
- **Embedding speed:** on Windows, `uv sync` installs the CPU-only version of PyTorch,
  so embedding the 1M corpus would take many hours. **Windows users should copy the
  finished data files from the shared drive instead of running `02_embed_index.py`.**
  Running `01_prepare_data.py --max-size 10k` and embedding 10k on CPU is fine (a few minutes).
  Asking questions (one embedding per question) is fast on any laptop.
- Phi-3 on a laptop CPU takes several seconds per answer; on a laptop with an NVIDIA
  GPU, Ollama uses it automatically.

### Data files

Data never goes into git (`data/` is ignored). Copy the `data/` folder from the shared
drive into the project folder so that the paths look like this:

```
Project-for-group-12/data/chunks_10k.parquet
Project-for-group-12/data/index_10k_flat.faiss
Project-for-group-12/data/eval/test_questions.parquet
```

For development the 10k files (~35 MB) are enough; the 1M index is ~1.5 GB per index type.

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

<<<<<<< HEAD
Done (first version): `src/wikirag/rag.py` (prompt, Phi-3 call, citation parser, `answer()`),
`pipeline/03_rag_engine.py` (threshold calibration on dev → `SIM_THRESHOLD = 0.49`) and `cli.py`:

```
uv run cli.py "How many general principles does the Social Charter declare?"
uv run cli.py            # interactive
```

Open: improve refusals on unanswerable questions (Phi-3 rarely says "I don't know"; see the PR).
=======
Code in `src/wikirag/rag.py`; `pipeline/03_rag_engine.py` runs threshold calibration; `cli.py` is the demo.
See the docstrings in those files.
>>>>>>> 7047b61fb041a1de592d5fa83a7c54aec5aec50f

## Member 3 – baselines, evaluation, charts

Code in `src/wikirag/baselines.py`; `pipeline/04_baselines.py` builds the BM25 index;
`pipeline/05_evaluate.py` runs A/B/C on the test set and makes the charts.
Do a 50-question dry run early – the full run is ~3,000 Phi-3 calls.
