"""Step 3 (Member 2): System C - our RAG engine. STUB, to be implemented.

Must expose:
    answer(question: str) -> wikirag.contracts.Result

Plan
  1. hits = wikirag.retrieval.retrieve(question, k=5)
  2. If hits[0].score < SIM_THRESHOLD: refuse without calling the LLM.
  3. Prompt: numbered passages [1]-[5] with titles; answer with a SHORT phrase and
     cite like [2], or reply exactly "I don't know".
  4. LLM: llama_index.llms.ollama.Ollama(model=OLLAMA_MODEL, temperature=0, request_timeout=120)
  5. Parse citations [n] -> chunk_ids; drop numbers that do not exist.
  6. Calibrate SIM_THRESHOLD on data/eval/dev_questions.parquet only (never on test).

Note: a file whose name starts with a digit cannot be imported. Put the real code in
src/wikirag/rag.py (answer, prompt, citation parser) so cli.py, 04 and 05 can import it,
and use this script only to run the threshold calibration on the dev set.
"""

import wikirag  # noqa: F401
from wikirag.contracts import Result


def answer(question: str) -> Result:
    raise NotImplementedError
