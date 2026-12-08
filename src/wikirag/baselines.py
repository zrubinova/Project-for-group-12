"""Systems A (LLM only) and B (BM25 plus the shared RAG prompt)."""
import time
from functools import lru_cache

import bm25s
import polars as pl

from wikirag.config import DEFAULT_SIZE, TOP_K, bm25_path, chunks_path
from wikirag.contracts import Hit, Result

BASELINE_PROMPT = """Answer the question as briefly as possible: a name, date, number,
or short phrase, not a full sentence. If you do not know, say I don't know.
Reply in this format: Answer: <short answer>"""


def answer_llm_only(question: str) -> Result:
    from llama_index.core.llms import ChatMessage
    from wikirag.rag import llm, parse_response
    start = time.perf_counter()
    reply = llm().chat([
        ChatMessage(role="system", content=BASELINE_PROMPT),
        ChatMessage(role="user", content=question),
    ]).message.content or ""
    answer, refused, _ = parse_response(reply, [])
    return Result(answer=answer, refused=refused, raw=reply,
                  latency_s=time.perf_counter() - start)


def build_bm25(size: str = DEFAULT_SIZE) -> None:
    chunks = pl.read_parquet(chunks_path(size), columns=["text"])
    model = bm25s.BM25()
    model.index(bm25s.tokenize(chunks["text"].to_list(), stopwords="en"))
    model.save(str(bm25_path(size)))


class BM25Retriever:
    def __init__(self, size: str = DEFAULT_SIZE):
        self.chunks = pl.read_parquet(chunks_path(size),
                                      columns=["chunk_id", "title", "url", "text"])
        self.model = bm25s.BM25.load(str(bm25_path(size)), mmap=True)
        if self.model.scores["num_docs"] != self.chunks.height:
            raise ValueError("BM25 index and chunk table have different lengths; rebuild the index.")

    def retrieve(self, question: str, k: int = TOP_K) -> list[Hit]:
        if k <= 0:
            raise ValueError("k must be positive")
        ids, scores = self.model.retrieve(
            bm25s.tokenize([question], stopwords="en", show_progress=False),
            k=min(k, self.chunks.height), show_progress=False)
        return [Hit(score=float(score), **self.chunks.row(int(i), named=True))
                for i, score in zip(ids[0], scores[0])]


@lru_cache(maxsize=1)
def get_bm25(size: str = DEFAULT_SIZE) -> BM25Retriever:
    return BM25Retriever(size)


def answer_bm25(question: str, size: str = DEFAULT_SIZE, k: int = TOP_K) -> Result:
    from wikirag.rag import answer_from_hits
    start = time.perf_counter()
    hits = get_bm25(size).retrieve(question, k)
    # BM25 scores are not cosine similarities: do not apply System C's threshold.
    result = answer_from_hits(question, hits)
    result.latency_s = time.perf_counter() - start
    return result
