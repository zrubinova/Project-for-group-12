"""Shared paths and constants. Every script imports from here, so change values in one place only."""

import hashlib
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("WIKIRAG_DATA_DIR", ROOT / "data")).resolve()
RAW_DIR = DATA_DIR / "raw"
INTERIM_DIR = DATA_DIR / "interim"
EMB_DIR = DATA_DIR / "embeddings"
EVAL_DIR = DATA_DIR / "eval"
RESULTS_DIR = ROOT / "results"

SEED = 42

# --- Datasets ---------------------------------------------------------------
WIKI_DATASET = "wikimedia/wikipedia"
WIKI_CONFIG = "20231101.en"
SQUAD_DATASET = "rajpurkar/squad_v2"

# --- Corpus sizes (nested: every size is a prefix of the next) ---------------
SIZES = {"10k": 10_000, "100k": 100_000, "1m": 1_000_000}

# --- Chunking ---------------------------------------------------------------
# MiniLM reads at most 256 tokens (~1.3 tokens per word on Wikipedia). With 200-word
# chunks 59% were truncated, so chunks are 150 words; merged tails reach at most
# CHUNK_WORDS + MIN_TAIL_WORDS = 185 words.
CHUNK_WORDS = 150        # target words per chunk
CHUNK_OVERLAP = 25       # words shared with the previous chunk
MIN_TAIL_WORDS = 35      # a shorter tail is merged into the previous chunk
MIN_ARTICLE_WORDS = 50   # skip stubs and near-empty articles

# --- Embeddings + index -----------------------------------------------------
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBED_DIM = 384
EMBED_FP16 = True        # half precision on the GPU (~1.7x faster on Apple M4); ignored on CPU
EMBED_BATCH = 128
INDEX_KINDS = ("flat", "ivf")
DEFAULT_SIZE = "1m"
DEFAULT_INDEX = "flat"    # at 1M, exact search is 42 ms - negligible next to the LLM; IVF matters at full-Wikipedia scale
DEFAULT_NPROBE = 64      # IVF at 1M: 93% of exact top-5, 1.4 ms vs 42 ms (results/retrieval_bench.csv)
TOP_K = 5

# --- LLM --------------------------------------------------------------------
OLLAMA_MODEL = "phi3:mini"
<<<<<<< HEAD
# Refuse without calling the LLM when the best chunk's cosine similarity is below this.
# Set from the dev set by pipeline/03_rag_engine.py: keeps 98% of answerable dev
# questions and refuses 7% of unanswerable ones (results/threshold_summary.csv).
SIM_THRESHOLD = 0.49
=======
>>>>>>> 7047b61fb041a1de592d5fa83a7c54aec5aec50f

# --- Evaluation sets --------------------------------------------------------
N_TEST_QUESTIONS = 1000
N_DEV_QUESTIONS = 300


def chunks_path(size: str) -> Path:
    return DATA_DIR / f"chunks_{size}.parquet"


def index_path(size: str, kind: str) -> Path:
    return DATA_DIR / f"index_{size}_{kind}.faiss"


def questions_path(split: str) -> Path:
    """split is 'dev' or 'test'."""
    return EVAL_DIR / f"{split}_questions.parquet"


def squad_context_id(context: str) -> str:
    """Stable ID of a SQuAD paragraph, so questions can be matched to their gold chunk."""
    return hashlib.sha1(context.encode("utf-8")).hexdigest()[:16]


def wiki_url(title: str) -> str:
    from urllib.parse import quote

    return "https://en.wikipedia.org/wiki/" + quote(title.replace(" ", "_"))


def torch_device() -> str:
    import torch

    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def bm25_path(size: str) -> Path:
    return DATA_DIR / f"bm25_{size}"
