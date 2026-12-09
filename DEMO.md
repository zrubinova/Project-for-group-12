# Terminal demo

Run from the repository root with Ollama running, phi3:mini installed, and the 1M Parquet and flat FAISS files in data/ or the directory specified by WIKIRAG_DATA_DIR.

If the program crashes silently (exit code 139) on macOS or Windows, set `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1` and `KMP_DUPLICATE_LIB_OK=TRUE` before running (on macOS/Linux: `export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE`).

```powershell
uv run cli.py --size 1m --index flat "In which year did the newspaper define southern California?"
uv run cli.py --size 1m --index flat "What does comprise 69 percent of?"
uv run cli.py --size 1m --index flat --show-passages "Which Belgian footballer claimed that he should be allowed to transfer from one football club to another when his contract was fulfilled?"
```

1. **Answer and link.** System C answered **1900** and cited *Southern California*.
2. **Refusal.** System C returned **I don't know** because the best similarity score fell below the cutoff.
3. **Dense versus keyword search.** System C cited the gold passage in *European Union law* and answered **Jean-Marc Bosman**. In the saved comparison, BM25 missed that paragraph and System B answered **Boubacar Barry**. BM25 still had higher Recall@5 overall.

These examples come from the saved final predictions. Keep the saved outputs handy for rehearsal, and show the [comparison chart](results/final_1m/figures/comparison.png) and the [report](REPORT.md) to put the examples in context. 4. **Detailed answers.** Add `--detailed` (or `-d`) for a longer answer grounded in the same passages, for example `uv run cli.py --detailed "Who was Bosman?"` (about 20 s). The short-answer mode above is what was evaluated; detailed mode is for demonstration only.

**Known limitation to mention if asked.** `uv run cli.py --detailed "Who was Juan Manuel Fangio?"` describes Fangio II, the nephew, because the five-time champion's own article is not in the 1M corpus (only a disambiguation line mentions him). The system answers from the best passage it has and cannot know the intended person is missing.

To take a question from the audience, open interactive mode with `uv run cli.py` and press Enter on an empty line to exit.
