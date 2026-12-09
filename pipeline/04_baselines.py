"""Step 4 (Member 3): baseline Systems A and B. STUB, to be implemented.

Must expose:
    answer_llm_only(question: str) -> wikirag.contracts.Result     # System A
    answer_bm25(question: str) -> wikirag.contracts.Result         # System B

System A: Phi-3 with no passages, same "short answer or I don't know" instruction.
<<<<<<< HEAD
System B: bm25s over data/chunks_1m.parquet (top 5), then call
          wikirag.rag.answer_from_hits(question, hits) - the same prompt and parser as
          System C, so that only the retriever differs. Build Hit objects from the BM25 results.
System A: call wikirag.rag.answer_from_hits(question, []) with no passages, or write a
          variant of SYSTEM_PROMPT without passages (keep the same answer format).
=======
System B: bm25s over data/chunks_1m.parquet (top 5), then Member 2's prompt + parser,
          imported, not copied, so that only the retriever differs from System C.
>>>>>>> 7047b61fb041a1de592d5fa83a7c54aec5aec50f

Put the real code in src/wikirag/baselines.py so 05_evaluate.py can import it
(a file name starting with a digit cannot be imported); use this script to build
and save the BM25 index.
"""

import wikirag  # noqa: F401
from wikirag.contracts import Result


def answer_llm_only(question: str) -> Result:
    raise NotImplementedError


def answer_bm25(question: str) -> Result:
    raise NotImplementedError
