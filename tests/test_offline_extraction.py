"""Offline findings and operational conditions must stay grounded across subject areas."""

import unittest

from scholar_reference_agent.assessment import Budget, assess_run
from scholar_reference_agent.assessment.contexts import JsonContexts, envelope
from scholar_reference_agent.assessment.models import OfflineModel


def brine_source():
    context = (
        "BrineLens accurately reconstructed weak diffraction rings. "
        "BrineLens underestimated grain-boundary voids. "
        "Throughout this trial every BrineLens measurement was collected at 12 kelvin. "
        "BrineLens was even more informative, and contained less noise when reconstructing spectra."
    )
    frag = {"fragment_id": "BL1", "version_id": "BL-PDF", "quote": "weak diffraction rings",
            "context": context, "matched_reference": "BrineLens (2024)", "citation_marker": "BrineLens",
            "locator": {"section": "Reconstruction", "page": 3}}
    return JsonContexts(envelope("brine", [{
        "target_work_id": "doi:example/brinelens", "citing_work_id": "doi:example/experiment",
        "status": "located", "detail": "Synthetic blind-review case.",
        "versions": [{"version_id": "BL-PDF", "kind": "published", "format": "pdf",
                      "url": "https://example.org/brine.pdf"}], "fragments": [frag],
    }]))


class OfflineExtractionTests(unittest.TestCase):
    def test_spectral_measurements_emit_both_directions_and_condition(self):
        run = assess_run(brine_source(), OfflineModel(), Budget(0, 1))
        item, = run.evidence["items"]
        self.assertEqual(item["decision"], "included")
        self.assertTrue({"explicit_praise", "criticism"} <= set(item["labels"]))
        self.assertNotIn("主题", item["assessment"])
        fragments = {f["fragment_id"]: f for f in run.contexts["items"][0]["fragments"]}
        quotes = [fragments[fid]["quote"] for fid in item["fragment_ids"]]
        self.assertIn("at 12 kelvin", quotes)
        for detail in ("weak diffraction rings", "grain-boundary voids", "less noise"):
            self.assertTrue(any(detail in quote for quote in quotes), quotes)
        for fid in item["fragment_ids"]:
            self.assertIn(fid, item["assessment"])
            self.assertIn(fragments[fid]["quote"], fragments[fid]["context"])
