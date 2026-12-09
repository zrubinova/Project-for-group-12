# Wikipedia question answering with retrieval-augmented generation

**Big Data project, Group 12**
Zuzana Rubinová, Konrad Sarba, Oliwer Miller

## Purpose

This project tests whether retrieving Wikipedia passages improves a local question-answering model. The assistant presents source links so readers can inspect the evidence. It can refuse when retrieval finds no sufficiently similar passage or when Phi-3 says the passages do not answer the question.

## Data preparation and scaling

The pipeline combines 1,204 distinct SQuAD v2 validation paragraphs with English Wikipedia distractors from the November 2023 snapshot. Wikipedia articles with SQuAD titles were excluded to reduce duplicate gold passages. The same gold chunk IDs are available in the nested 10k, 100k and 1M corpora. Wikipedia chunks target 150 words with 25 words of overlap. Chunks are stored as Parquet, and normalized 384-dimensional MiniLM embeddings are searched by inner product in FAISS.

| Chunks | Chunking (s) | Embedding (s) | Peak embedding RAM (MiB) | Exact search median (ms) | Exact Recall@5 |
|---:|---:|---:|---:|---:|---:|
| 10,000 | 2.13 | 61.6 | 2,585 | 0.40 | 84.2% |
| 100,000 | 3.74 | 603.7 | 3,005 | 4.04 | 76.8% |
| 1,000,000 | 34.41 | 6,116.7 | 3,307 | 41.56 | 64.4% |

At 1M chunks, Parquet occupied 370.4 MiB and the flat FAISS index occupied 1,464.8 MiB. The flat build took 1.46 seconds after embeddings were available. IVF with 64 probes lowered median search time to 1.40 ms and retrieved the gold passage on 59.0% of answerable questions. Its 92.8% overlap with exact top-five results measures agreement with the flat index, a different metric from gold-passage recall. We chose flat search for the final run. Beyond the demo, GPU batches could reduce embedding time, and sharding across a vector database such as Qdrant or Milvus could distribute storage and search. These are design options for larger workloads.

[Preparation](results/prepare_stats.csv) · [Embedding](results/embed_stats.csv) · [Index build](results/index_build.csv) · [Retrieval](results/retrieval_bench.csv)

## RAG engine and terminal interface

System C retrieves five passages, then uses a cosine similarity cutoff of 0.49 to refuse low-scoring questions before calling Phi-3 Mini through Ollama and LlamaIndex. The prompt asks for a short phrase grounded in the numbered passages, with sources, or an explicit refusal. The parser drops invalid citation numbers and maps valid ones back to their chunk IDs and article URLs. The terminal interface displays answers and links and can show the retrieved passages. An optional `--detailed` flag switches to a second prompt that asks for a 3 to 6 sentence answer built only from the passages, with a larger output limit. It is a demonstration feature: all reported results use the short-answer prompt, and detailed answers were not scored. Its answer is limited by the retrieved text, so it can describe the wrong entity when the right article is missing from the corpus (for example, "Who was Juan Manuel Fangio?" retrieves the 1956-born nephew, because the champion's own article is not in the 1M corpus).

We calibrated the threshold on 300 development questions with no overlap with the test set. At the fitted cutoff of 0.4884, the gate refused 7.3% of unanswerable and 2.0% of answerable development questions. The score had an AUC of 0.657, so the gate separates the two groups only weakly. A plausible but irrelevant passage can still pass it. The model can also answer without a valid citation or cite a passage that does not support its answer.

[Calibration results](results/threshold_summary.csv) · [Score distributions](results/figures/threshold_hist.png)

## Final evaluation

All three systems answered the same 1,000 held-out SQuAD v2 questions, balanced between answerable and unanswerable examples. A used Phi-3 alone. B retrieved five BM25 hits from the 1M corpus and reused C's prompt and citation parser. C used flat dense search and the similarity gate. B and C therefore differ in retrieval and in whether that gate is applied. Predictions were saved after each question and verified against the test manifest.

| System | Exact match | F1 | Answered unanswerable | Recall@5 | Correct citation | Median / p95 latency |
|---|---:|---:|---:|---:|---:|---:|
| A · Phi-3 only | 17.4% | 21.9% | 73.4% | — | — | 0.14 / 0.40 s |
| B · BM25 + Phi-3 | 26.5% | 33.7% | 91.6% | 74.4% | 37.4% | 1.13 / 1.99 s |
| C · Dense RAG | 28.8% | 35.4% | 84.4% | 64.4% | 37.9% | 1.12 / 3.23 s |

EM and F1 use SQuAD normalization and score refusals as empty strings. Recall@5 uses answerable questions. Correct citation rate uses all non-refused answers as its denominator and credits the gold passage or article on answerable questions. The unanswerable response rate measures failure to refuse on these questions. Local inference incurred zero API fees. Hardware and electricity costs were not measured, and the experiment did not collect the token totals needed for a paid API estimate.

System C improved F1 by 13.5 percentage points over A and by 1.7 over B. BM25 recovered the gold passage 10 percentage points more often than dense retrieval. C had the best answer accuracy in this run, but A refused unanswerable questions most often. These comparisons describe the tested configurations. The experiment does not isolate a causal effect of the similarity gate or establish that a cited passage supports every claim. The results describe SQuAD v2 questions with known gold paragraphs inserted into the corpus, so performance on unrestricted Wikipedia questions may differ.

![Comparison of answer accuracy and latency](results/final_1m/figures/comparison.png)

[Full metrics](results/final_1m/eval_summary.csv) · [Scaling chart](results/final_1m/figures/scaling.png) · [IVF trade-off](results/final_1m/figures/ivf_tradeoff.png)

## Data and software

The evaluation uses SQuAD v2 and the Wikimedia English snapshot, with MiniLM, FAISS, BM25S, Phi-3 Mini, Ollama and LlamaIndex. See the [README](README.md) for reproduction commands and the [demo guide](DEMO.md) for verified examples.
