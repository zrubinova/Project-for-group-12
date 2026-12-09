"""Tests for the opt-in detailed answer mode (no Ollama or index needed)."""

import unittest

import wikirag  # noqa: F401  (sets the OpenMP fix before heavy imports)
from wikirag.contracts import Hit
from wikirag.rag import (
    DETAILED_MAX_TOKENS,
    DETAILED_SYSTEM_PROMPT,
    SHORT_MAX_TOKENS,
    SYSTEM_PROMPT,
    build_messages,
    parse_response,
)

HITS = [
    Hit(chunk_id=10, score=0.7, title="A", url="https://example.test/a", text="alpha"),
    Hit(chunk_id=20, score=0.6, title="B", url="https://example.test/b", text="beta"),
]


class DetailedParserTests(unittest.TestCase):
    def test_multiline_answer_is_kept_whole(self):
        reply = ("Answer: The Normans conquered England in 1066.\n"
                 "They crossed from Normandy [1] and won at Hastings.\n"
                 "Sources: [1], [2]")
        ans, refused, cited = parse_response(reply, HITS, detailed=True)
        self.assertFalse(refused)
        self.assertIn("1066", ans)
        self.assertIn("Hastings", ans)
        self.assertEqual(cited, [10, 20])

    def test_short_mode_still_keeps_only_first_line(self):
        reply = "Answer: 1066\nSources: [1]"
        self.assertEqual(parse_response(reply, HITS), ("1066", False, [10]))
        multi = "Answer: 1066\nextra line\nSources: [1]"
        self.assertEqual(parse_response(multi, HITS)[0], "1066")

    def test_inline_citation_markers_are_stripped(self):
        reply = "Answer: He won in 1951 [1] and again in 1957 [2].\nSources: [1], [2]"
        ans, _, _ = parse_response(reply, HITS, detailed=True)
        self.assertNotIn("[", ans)
        self.assertIn("1951", ans)
        self.assertIn("1957", ans)

    def test_refusal_is_detected(self):
        for reply in ("Answer: I don't know", "Answer: I don’t know\nSources:",
                      "Answer: I do not know."):
            ans, refused, cited = parse_response(reply, HITS, detailed=True)
            self.assertTrue(refused, reply)
            self.assertEqual((ans, cited), ("", []))

    def test_phrase_deep_in_long_answer_is_not_a_refusal(self):
        reply = ("Answer: He was a racing driver who won five titles. His birth year is "
                 "not mentioned in the passage, but he raced in the 1950s.\nSources: [1]")
        self.assertFalse(parse_response(reply, HITS, detailed=True)[1])

    def test_unknown_citation_numbers_are_dropped(self):
        reply = "Answer: Something detailed.\nSources: [1], [9]"
        self.assertEqual(parse_response(reply, HITS, detailed=True)[2], [10])

    def test_missing_answer_label_falls_back_to_text(self):
        ans, refused, _ = parse_response("Just a plain reply.", HITS, detailed=True)
        self.assertFalse(refused)
        self.assertEqual(ans, "Just a plain reply.")


class DetailedConfigTests(unittest.TestCase):
    def test_detailed_prompt_differs_and_asks_for_more(self):
        self.assertNotEqual(DETAILED_SYSTEM_PROMPT, SYSTEM_PROMPT)
        self.assertIn("3 to 6 sentences", DETAILED_SYSTEM_PROMPT)
        self.assertIn("as short as possible", SYSTEM_PROMPT)
        self.assertGreater(DETAILED_MAX_TOKENS, SHORT_MAX_TOKENS)

    def test_build_messages_uses_given_prompt(self):
        msgs = build_messages("Q?", HITS, DETAILED_SYSTEM_PROMPT)
        self.assertEqual(msgs[0].content, DETAILED_SYSTEM_PROMPT)
        self.assertIn("[1] (A) alpha", msgs[1].content)


if __name__ == "__main__":
    unittest.main()
