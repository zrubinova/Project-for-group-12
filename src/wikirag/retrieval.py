"""Dense retrieval over the FAISS index. This is the `retrieve()` from the team contract.

    from wikirag.retrieval import retrieve
    hits = retrieve("Who founded the Normans?", k=5)

The chunk table, index and embedding model are loaded once per (size, index) and
then cached, so repeated calls only cost one query embedding plus one search.
"""

from functools import lru_cache

import numpy as np
import polars as pl
from sentence_transformers import SentenceTransformer
# Load the scientific stack before FAISS to avoid Windows native-loader stalls.
import faiss

from wikirag.config import (
    DEFAULT_INDEX,
    DEFAULT_NPROBE,
    DEFAULT_SIZE,
    EMBED_FP16,
    EMBED_MODEL,
    TOP_K,
    chunks_path,
    index_path,
    torch_device,
)
from wikirag.contracts import Hit


@lru_cache(maxsize=1)
def embedding_model() -> SentenceTransformer:
    """The one embedding model for chunks and questions (same device + precision)."""
    device = torch_device()
    model = SentenceTransformer(EMBED_MODEL, device=device)
    if EMBED_FP16 and device != "cpu":
        model = model.half()
    return model


def embed_queries(questions: list[str]) -> np.ndarray:
    return embedding_model().encode(
        questions, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False
    ).astype(np.float32)


class Retriever:
    def __init__(self, size: str = DEFAULT_SIZE, index: str = DEFAULT_INDEX, nprobe: int = DEFAULT_NPROBE):
        self.size, self.kind = size, index
        self.index = faiss.read_index(str(index_path(size, index)))
        if index == "ivf":
            self.index.nprobe = nprobe
        self.chunks = pl.read_parquet(chunks_path(size), columns=["chunk_id", "title", "url", "text"])

    def search_vectors(self, q: np.ndarray, k: int = TOP_K) -> tuple[np.ndarray, np.ndarray]:
        """Raw FAISS search: (scores, chunk_ids), each of shape (n_queries, k)."""
        return self.index.search(q, k)

    def retrieve(self, question: str, k: int = TOP_K) -> list[Hit]:
        scores, ids = self.search_vectors(embed_queries([question]), k)
        hits = []
        for score, cid in zip(scores[0], ids[0]):
            if cid < 0:  # IVF can return fewer than k results when nprobe is small
                continue
            row = self.chunks.row(int(cid), named=True)
            hits.append(Hit(chunk_id=int(cid), score=float(score), title=row["title"], url=row["url"], text=row["text"]))
        return hits


@lru_cache(maxsize=4)
def get_retriever(size: str = DEFAULT_SIZE, index: str = DEFAULT_INDEX, nprobe: int = DEFAULT_NPROBE) -> Retriever:
    return Retriever(size, index, nprobe)


def retrieve(
    question: str, k: int = TOP_K, size: str = DEFAULT_SIZE, index: str = DEFAULT_INDEX, nprobe: int = DEFAULT_NPROBE
) -> list[Hit]:
    return get_retriever(size, index, nprobe).retrieve(question, k)
