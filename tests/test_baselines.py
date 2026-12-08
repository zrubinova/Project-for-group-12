import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import polars as pl
from wikirag import baselines


class BM25Tests(unittest.TestCase):
    def test_saved_index_preserves_chunk_ids_and_sources(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            corpus = directory / "chunks.parquet"
            pl.DataFrame({
                "chunk_id": [20, 40, 60], "title": ["Cats", "Planets", "Music"],
                "url": ["https://example.test/cats", "https://example.test/planets",
                        "https://example.test/music"],
                "text": ["cats cats kittens meow", "planets orbit stars", "music notes piano"],
            }).write_parquet(corpus)
            with patch.object(baselines, "chunks_path", return_value=corpus),                  patch.object(baselines, "bm25_path", return_value=directory / "index"):
                baselines.build_bm25("10k")
                retriever = baselines.BM25Retriever("10k")
                hits = retriever.retrieve("kittens", k=5)
                self.assertEqual(len(hits), 3)
                self.assertEqual(hits[0].chunk_id, 20)
                self.assertEqual(hits[0].title, "Cats")
                self.assertEqual(hits[0].url, "https://example.test/cats")
                with self.assertRaises(ValueError):
                    retriever.retrieve("cats", k=0)
                del retriever  # Release memory-mapped files before Windows temp cleanup.


if __name__ == "__main__":
    unittest.main()
