# Big Data project for group 12

Grounded question answering over Wikipedia with RAG. Answers come only from Wikipedia
passages. The assistant is prompted to cite sources and refuse when evidence is insufficient.

- Setup, the shared data contract and who does what: [WORK_PLAN.md](WORK_PLAN.md)
- Pipeline scripts: `pipeline/01_…` to `pipeline/05_…`, run with `uv run`
- Shared code: `src/wikirag/`

## Terminal demo: short vs. detailed answers

By default `cli.py` returns a short phrase (the style the evaluation scores). Add `--detailed`
(or `-d`) for a longer, multi-sentence answer, still grounded only in the retrieved passages:

```bash
uv run cli.py "Who was Bosman?"              # short answer
uv run cli.py --detailed "Who was Bosman?"   # detailed answer (slower: more tokens generated)
```

Detailed mode uses its own prompt and token limit (`DETAILED_SYSTEM_PROMPT`,
`DETAILED_MAX_TOKENS` in `src/wikirag/rag.py`). It is opt-in and never used by the
evaluation pipeline, so the saved A/B/C results are unaffected. If the passages only contain
a bare fact, the answer stays short: the model cannot add what the passages do not say.

## Baselines and evaluation (Member 3)

The implementation is on a branch based on Member 2's RAG engine. System A uses
Phi-3 without passages. System B uses BM25 and imports the same prompt and parser
as System C. The cosine threshold applies only to C; BM25 scores use another scale.

Run from the repository root after installing dependencies with `uv sync`.
Data normally lives in `data/`. Obtain `chunks_1m.parquet`, `index_1m_flat.faiss` and `eval/test_questions.parquet` from the team data folder for the 1M run. For threshold calibration, also obtain `eval/dev_questions.parquet`. Install Ollama and run `ollama pull phi3:mini`. The following example uses an external data folder and assumes the 100k corpus and IVF index are available:

```powershell
$env:WIKIRAG_DATA_DIR = "C:/path/to/shared/data"
uv run pipeline/04_baselines.py --size 100k
uv run pipeline/05_evaluate.py --size 100k --index ivf --limit 50 --output results/smoke_100k
uv run pipeline/06_charts.py results/smoke_100k
```

For the final experiment, obtain the 1M chunks and matching index, build the 1M
BM25 index, and omit `--limit`:

```powershell
uv run pipeline/04_baselines.py --size 1m
uv run pipeline/05_evaluate.py --size 1m --index flat --output results/reproduction_1m
uv run pipeline/06_charts.py results/reproduction_1m
```

Repeat the exact evaluation command after an interruption. Every completed answer
is flushed to `answers_A.jsonl`, `answers_B.jsonl`, or `answers_C.jsonl`. A partial
last line is discarded on resume. Failed model calls stop the run and are not
counted as refusals. The manifest checks code, input hashes, selected questions,
model name, threshold and retrieval settings; use a new output directory if these
change. Initialization and an unscored model warm-up are excluded from latency.
Keep the same installed Ollama model version across resumed runs.

Metrics:
- EM/F1 are percentages, using SQuAD normalization and the best reference answer.
  The implementation is local, so scoring does not require downloading a metric.
  Refusals are scored as empty answers.
- Hallucination rate is the fraction of unanswerable questions answered anyway.
  This is the project's operational definition, not an assessment of every claim.
- Recall@5 uses answerable questions only; A has no retrieval score.
- Citation rate divides answers citing a correct gold chunk or article by all
  non-refused answers. Unanswerable questions cannot earn citation credit.
- Median/p95 latency uses all completed answers, including refusals.
- Local API charges are zero; hardware and electricity are excluded. Paid API
  cost is not estimated without measured token counts and a dated price source.

A smoke test is a pipeline check, not a final result. Do not tune prompts or
thresholds from its test-set answers. Use the separate dev set for tuning.
The charts combine results from the selected run with the recorded Member 1
scaling measurements, which were collected on different hardware.

Run the automated metric/checkpoint tests with:
`uv run python -m unittest discover -s tests -v`.

On Windows, if native SciPy imports stall, set these before launching Python
(they were required on the validation machine):

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
```

If PyArrow stalls while importing its S3 support on a local-only machine, also
set `$env:AWS_EC2_METADATA_DISABLED = "true"` for that PowerShell session.
This disables automatic EC2 metadata lookup; the project uses local Parquet files.

Validation on 2026-12-08: all four automated tests passed. A balanced 50-question
test subset (25 answerable, 25 unanswerable) completed for each of A/B/C using the
100k corpus and IVF for C. All 150 predictions are saved in
`results/smoke_abc_100k/`; repeating the command produced no duplicate records.
These are smoke-test results, not the final 1M/1,000-question evaluation.
The full evaluation is complete. See the [final report](REPORT.md), [results](results/final_1m/eval_summary.csv), and [demo guide](DEMO.md).
