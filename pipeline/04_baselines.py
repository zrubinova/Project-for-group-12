"""Build the keyword-search index once before evaluating System B."""
import argparse
import wikirag  # noqa: F401
from wikirag.baselines import build_bm25
from wikirag.config import DEFAULT_SIZE, SIZES

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", choices=SIZES, default=DEFAULT_SIZE)
    args = parser.parse_args()
    build_bm25(args.size)
