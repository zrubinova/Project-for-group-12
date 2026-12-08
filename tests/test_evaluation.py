import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

from wikirag.metrics import scores, summarize


class MetricsTests(unittest.TestCase):
    def test_squad_normalization_and_best_reference(self):
        self.assertEqual(scores("The Eiffel Tower.", ["Paris", "Eiffel Tower"]), (1, 1))
        self.assertEqual(scores("", []), (1, 1))
        self.assertEqual(scores("Paris", []), (0, 0))
        self.assertEqual(scores("red red blue", ["red blue"]), (0, 0.8))

    def test_denominators_and_refusals(self):
        common = dict(title="Article", gold_chunk_id=7, latency_s=1.0, citations=[], hits=[])
        rows = [
            dict(common, answer="Paris", answers=["Paris"], refused=False, is_impossible=False,
                 citations=[8], hits=[dict(chunk_id=8, title="Article")]),
            dict(common, answer="ignored", answers=[], refused=True, is_impossible=True),
            dict(common, answer="wrong", answers=[], refused=False, is_impossible=True),
        ]
        result = summarize(rows, "B")
        self.assertAlmostEqual(result["exact_match"], 200 / 3)
        self.assertEqual(result["hallucination_rate"], 0.5)
        self.assertEqual(result["recall_at_5"], 0)
        self.assertEqual(result["citation_rate"], 0.5)
        self.assertIsNone(summarize(rows, "A")["recall_at_5"])

    def test_resume_truncated_tail_and_duplicate_rejection(self):
        spec = importlib.util.spec_from_file_location(
            "runner", Path(__file__).parents[1] / "pipeline/05_evaluate.py")
        runner = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(runner)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "answers.jsonl"
            path.write_bytes(b'{"qid":"one"}\n{"qid":')
            self.assertEqual(runner.read_checkpoint(path), [{"qid": "one"}])
            self.assertEqual(path.read_bytes(), b'{"qid":"one"}\n')
            path.write_text('{"qid":"one"}\n{"qid":"one"}\n')
            with self.assertRaises(ValueError):
                runner.read_checkpoint(path)


if __name__ == "__main__":
    unittest.main()
