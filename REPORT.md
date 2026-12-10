# Wikipedia question answering with retrieval-augmented generation

**Big Data project, Group 12**
Zuzana Rubinová, Konrad Sarba, Oliwer Miller

## Purpose

We built an AI assistant for Wikipedia. A user types a question and gets an answer taken from Wikipedia, so they do not have to search through articles themselves. The assistant also links to the articles it used, so the user can check the answer or read more, and it can say "I don't know" when it does not find the information.

We did not train our own AI model. We used an existing language model, Phi-3 Mini, and built a system around it that first searches Wikipedia and then asks the model to answer using what was found. This method is called retrieval-augmented generation (RAG). We also tested whether it gives better answers than the language model on its own.

## Data preparation and scaling

The pipeline combines 1,204 distinct SQuAD v2 validation paragraphs with English Wikipedia distractors from the November 2023 snapshot. Wikipedia articles with SQuAD titles were excluded to reduce duplicate gold passages. The same gold chunk IDs are available in the nested 10k, 100k and 1M corpora. Wikipedia chunks target 150 words with 25 words of overlap. Our proposal said about 200 words, but we changed this. The embedding model only reads the first 256 tokens of a text, and with 200-word chunks 59% of them were cut off, so part of the text was ignored in the search. Chunks are stored as Parquet, and normalized 384-dimensional MiniLM embeddings are searched by inner product in FAISS.

| Chunks | Chunking (s) | Embedding (s) | Peak embedding RAM (MiB) | Exact search median (ms) | Exact Recall@5 |
|---:|---:|---:|---:|---:|---:|
| 10,000 | 2.13 | 61.6 | 2,585 | 0.40 | 84.2% |
| 100,000 | 3.74 | 603.7 | 3,005 | 4.04 | 76.8% |
| 1,000,000 | 34.41 | 6,116.7 | 3,307 | 41.56 | 64.4% |

At 1M chunks, Parquet occupied 370.4 MiB and the flat FAISS index occupied 1,464.8 MiB. The flat build took 1.46 seconds after embeddings were available. IVF with 64 probes lowered median search time to 1.40 ms and retrieved the gold passage on 59.0% of answerable questions. Its 92.8% overlap with exact top-five results measures agreement with the flat index, a different metric from gold-passage recall. We chose flat search for the final run. Beyond the demo, GPU batches could reduce embedding time, and sharding across a vector database such as Qdrant or Milvus could distribute storage and search. These are design options for larger workloads.

[Preparation](results/prepare_stats.csv) · [Embedding](results/embed_stats.csv) · [Index build](results/index_build.csv) · [Retrieval](results/retrieval_bench.csv)

## RAG engine and terminal interface

For each question, our system finds the five most relevant passages. It then uses a cosine similarity cutoff of 0.49: if even the best passage scores lower, it refuses to answer. Otherwise, it passes the passages to Phi-3 Mini through Ollama and LlamaIndex. The prompt asks for a short phrase grounded in the numbered passages, with sources, or an explicit refusal. The parser drops invalid citation numbers and maps valid ones back to their chunk IDs and article URLs. The terminal interface displays answers and links and can show the retrieved passages. We also added an optional `--detailed` flag, which asks for a longer answer of 3 to 6 sentences using only the passages. It is only meant for the demo: all our results use short answers, and we did not score the long ones. A long answer can still be about the wrong thing. For example, "Who was Juan Manuel Fangio?" describes his nephew (born 1956), because the article about the famous racing driver is not among our 1M chunks.

We calibrated the threshold on 300 development questions with no overlap with the test set. At the fitted cutoff of 0.4884, the gate refused 7.3% of unanswerable and 2.0% of answerable development questions. The score had an AUC of 0.657, so the gate separates the two groups only weakly. A plausible but irrelevant passage can still pass it. The model can also answer without a valid citation, or cite a passage that does not support its answer.

We saw this in one of our demo questions, about the Belgian footballer behind a famous transfer case. The system correctly answered Jean-Marc Bosman and cited the *European Union law* passage, but it also cited a passage about a different footballer, Abdessalam Benjelloun, which does not help answer the question. The source links show what the model says it used, so readers should still open them and check.

[Calibration results](results/threshold_summary.csv) · [Score distributions](results/figures/threshold_hist.png)

## Final evaluation

We tested three systems, which we call A, B and C:

- **System A** is Phi-3 on its own. It gets no Wikipedia passages.
- **System B** first searches with keywords (a method called BM25) and gives Phi-3 the five best passages.
- **System C** is our system described above. It searches by meaning and can refuse using the similarity cutoff.

All three answered the same 1,000 questions from SQuAD v2. Half of them can be answered from the text and half cannot. These questions were not used to set up the systems. B and C searched the same 1M chunks and used the same instructions for Phi-3. They differ in how they search, and only C has the similarity cutoff. We saved each answer as soon as it was produced.

| System | Exact match | F1 | Answered unanswerable | Recall@5 | Correct citation | Median / p95 latency |
|---|---:|---:|---:|---:|---:|---:|
| A · Phi-3 only | 17.4% | 21.9% | 73.4% | — | — | 0.14 / 0.40 s |
| B · BM25 + Phi-3 | 26.5% | 33.7% | 91.6% | 74.4% | 37.4% | 1.13 / 1.99 s |
| C · Dense RAG | 28.8% | 35.4% | 84.4% | 64.4% | 37.9% | 1.12 / 3.23 s |

**About the speed numbers:** the times in this table were measured on the Windows computer that ran the full evaluation. Speed depends a lot on the computer. On our Mac (Apple M4), in interactive mode, where the program stays open between questions, we timed System C on 60 random test questions and got a median of 4.0 s (95% of answers within 5.0 s) ([timing results](results/latency_mac_m4.csv)). These times do not include loading the program.

EM and F1 use SQuAD normalization and score refusals as empty strings. Recall@5 uses answerable questions. Correct citation rate uses all non-refused answers as its denominator and credits the gold passage or article on answerable questions. The unanswerable response rate measures failure to refuse on these questions. Running the model on our own computer cost nothing in API fees. We did not measure hardware or electricity costs.

To compare with a paid service, we estimated what the same questions would cost with OpenAI's GPT-4o mini. Paid services charge by the token, a small piece of text. Input tokens are what we send to the model, and output tokens are what it writes back. We did not count tokens during the experiment, so we used the common rule of thumb that one token is about 4 characters. A System C prompt (instructions, five passages and the question) is then about 1,300 tokens, and a short answer about 15 tokens. At a listed price of $0.15 per million input tokens and $0.60 per million output tokens ([OpenAI's model page](https://developers.openai.com/api/docs/models/gpt-4o-mini), checked December 2026), one question would cost about $0.0002. That is about $0.20 for 1,000 questions, or about $200 for one million. This is only a rough estimate, and we did not test how well GPT-4o mini would answer. OpenAI now lists this model as deprecated (being phased out), so newer models may have different prices.

System C improved F1 by 13.5 percentage points over A and by 1.7 over B. BM25 recovered the gold passage 10 percentage points more often than dense retrieval. C had the best answer accuracy in this run, but A refused unanswerable questions most often. These comparisons describe the tested configurations. The experiment does not isolate a causal effect of the similarity gate or establish that a cited passage supports every claim. The results describe SQuAD v2 questions with known gold paragraphs inserted into the corpus, so performance on unrestricted Wikipedia questions may differ.

### Compared with what we expected

Our proposal made some predictions, and two of them turned out to be wrong.

**We expected our system to make up fewer answers than Phi-3 alone. It made up more.** On the 500 unanswerable questions, System C gave an answer 84.4% of the time, compared with 73.4% for System A. System C refused 78 of these questions (38 because of the similarity cutoff), while System A refused 133. We think the reason is that the retrieved passages are usually about the right topic, so the model finds something that looks like an answer. SQuAD v2's unanswerable questions are also written to look answerable. We did not test this explanation. System A is not simply better at knowing when to stop: it also refused more answerable questions (84 out of 500, compared with 35 for System C).

**We expected embedding search to find the right passage more often than keyword search. It did not.** BM25 found it for 74.4% of answerable questions and our embedding search for 64.4%. A likely reason is that SQuAD questions were written by people looking at the paragraph, so they often reuse its words, which helps keyword search. We did not test this either. Even so, System C's answers scored slightly higher than System B's.

Our prediction about answer accuracy did hold: System C scored higher than Phi-3 alone (F1 of 35.4% compared with 21.9%).

![Comparison of answer accuracy and latency](results/final_1m/figures/comparison.png)

[Full metrics](results/final_1m/eval_summary.csv) · [Scaling chart](results/final_1m/figures/scaling.png) · [IVF trade-off](results/final_1m/figures/ivf_tradeoff.png)

## Data and software

The evaluation uses SQuAD v2 and the Wikimedia English snapshot, with MiniLM, FAISS, BM25S, Phi-3 Mini, Ollama and LlamaIndex. See the [README](README.md) for reproduction commands and the [demo guide](DEMO.md) for verified examples.
