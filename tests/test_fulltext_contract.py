"""Offline checks for module B's contexts.json contract."""

import re
import unittest
from pathlib import Path
from unittest.mock import patch

from scholar_reference_agent import fulltext


TARGET = {"work_id": "target", "title": "ProbeModel"}
CANDIDATE = {
    "target_work_id": "target",
    "citing_paper": {"work_id": "citing", "versions": [{"url": "https://example.invalid/paper.pdf"}]},
}


def check_pages(body, reference="ProbeModel"):
    pages = [fulltext.PageText(1, body), fulltext.PageText(2, f"References\nLee. 2025. {reference}.")]
    with (patch.object(fulltext, "fetch") as fetch,
          patch.object(fulltext, "extract_pages", return_value=pages)):
        fetch.return_value.path = Path("paper.pdf")
        return fulltext.check_pair(TARGET, CANDIDATE)


class FulltextContractTests(unittest.TestCase):
    def test_quote_and_context_keep_whole_words_at_both_radii(self):
        # The old 400-character cuts yielded roMax ... FASTopi / inte.
        left = "NeuroMax" + " and" * 98 + ", "
        for word, repeats in (("FASTopic", 130), ("internet", 131)):
            with self.subTest(word=word):
                right = " on" * repeats + " a " + word
                body = ("123456" + " in" * 98 + " " + left + "ProbeModel" + right
                        + " by" * 98 + " 987654")
                item = check_pages(body)
                self.assertEqual(item["status"], "located")
                fragment, = item["fragments"]
                quote, context = fragment["quote"], fragment["context"]
                self.assertTrue(quote.startswith("NeuroMax"))
                self.assertTrue(quote.endswith(word))
                self.assertTrue(context.startswith("123456"))
                self.assertTrue(context.endswith("987654"))
                self.assertRegex(context, rf"(?<!\w){re.escape(quote)}(?!\w)")

    def test_heading_crossing_quote_radius_is_excluded_from_both_spans(self):
        body = "data " * 70 + "\n2 Experimental Results\n" + "sample " * 56 + "ProbeModel performed well."
        fragment, = check_pages(body)["fragments"]
        self.assertIn("ProbeModel", fragment["quote"])
        self.assertIn(fragment["quote"], fragment["context"])

    def assert_unlocated(self, item, status):
        self.assertEqual(item["status"], status)
        self.assertEqual(item["fragments"], [])
        self.assertIsInstance(item["detail"], str)
        self.assertTrue(item["detail"].strip())

    def test_unverified_mention_is_reported_only_in_detail(self):
        item = check_pages("We evaluated ProbeModel on several datasets. " + "More results. " * 40,
                           reference="Unrelated work")
        self.assert_unlocated(item, "citation_not_located")
        self.assertIn("1 处候选引用位置", item["detail"])
        self.assertIn("参考文献", item["detail"])

    @patch.object(fulltext, "fetch")
    def test_other_failure_statuses_have_no_fragments(self, fetch):
        self.assert_unlocated(fulltext.check_pair(TARGET, {}), "full_text_unavailable")
        self.assert_unlocated(check_pages("Too short."), "parse_failed")
        result = fulltext.locate_citations(
            {"items": [{"paper": TARGET}]}, {"items": [CANDIDATE]}, max_per_work=0,
        )
        self.assert_unlocated(result["items"][0], "not_checked_budget")
        fetch.assert_not_called()
