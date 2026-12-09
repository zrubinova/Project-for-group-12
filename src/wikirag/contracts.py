"""The shared interface between team members. Do not change these without telling everyone.

Retrieval (Member 1):   retrieve(question, k=5, size="1m", index="ivf") -> list[Hit]
Answering (A, B, C):    answer(question) -> Result

Systems A (LLM only), B (BM25 + LLM) and C (our RAG) all expose `answer()` with
exactly this signature, so the evaluation script can treat them identically.
"""

from dataclasses import dataclass, field


@dataclass
class Hit:
    chunk_id: int     # row number in chunks_{size}.parquet == id in the FAISS index
    score: float      # cosine similarity (higher is better)
    title: str
    url: str
    text: str


@dataclass
class Result:
    answer: str                                        # short answer phrase, or "" when refused
    refused: bool                                      # True when the system said "I don't know"
    citations: list[int] = field(default_factory=list)  # chunk_ids the answer cites
    hits: list[Hit] = field(default_factory=list)       # passages that were shown to the LLM
    latency_s: float = 0.0                             # wall time for the whole answer() call
<<<<<<< HEAD
    raw: str = ""                                      # the LLM's unparsed reply (for debugging)
=======
>>>>>>> 7047b61fb041a1de592d5fa83a7c54aec5aec50f
