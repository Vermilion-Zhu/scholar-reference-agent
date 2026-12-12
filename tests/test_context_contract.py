"""Module C's public B-input contract, independently of file or provider implementation."""

import csv
import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import Mock

from scholar_reference_agent.assessment import Budget, assess_run
from scholar_reference_agent.assessment.contexts import JsonContexts, envelope, original_quote, read_document
from scholar_reference_agent.assessment.models import OfflineModel


DATA = Path(__file__).resolve().parents[1] / "examples" / "module-c"


class ContextContractTests(unittest.TestCase):
    def setUp(self):
        self.doc = read_document(DATA / "contexts.json")
        self.doc["items"] = self.doc["items"][:1]
        self.record = self.doc["items"][0]

    def source(self, record):
        provider = Mock(run_id=self.doc["run_id"])
        provider.records.return_value = [record]
        provider.sections.return_value = ()
        return provider

    def test_schema_violations_rejected_at_both_public_entries_before_charging(self):
        def mutations():
            for name in ("target_work_id", "citing_work_id", "status", "versions", "fragments", "detail"):
                yield f"missing {name}", lambda r, n=name: r.pop(n)
            for field, value in (("detail", None), ("versions", {}), ("fragments", "text"),
                                 ("status", "downloaded"), ("status", ["located"])):
                yield f"invalid {field}", lambda r, n=field, v=value: r.update({n: v})
            for name in ("version_id", "kind", "url", "format"):
                yield f"missing version {name}", lambda r, n=name: r["versions"][0].pop(n)
            for field, value in (("kind", "refereed"), ("format", "doc"), ("url", 5),
                                 ("kind", []), ("version_id", 9)):
                yield f"invalid version {field}", lambda r, n=field, v=value: r["versions"][0].update({n: v})
            for name in ("fragment_id", "version_id", "quote", "context", "citation_marker",
                         "matched_reference", "locator"):
                yield f"missing fragment {name}", lambda r, n=name: r["fragments"][0].pop(n)
            yield "duplicate version", lambda r: r["versions"].append(dict(r["versions"][0]))
            yield "orphan version", lambda r: r["fragments"][0].update(version_id="missing")
            yield "invalid locator page", lambda r: r["fragments"][0]["locator"].update(page=True)
            yield "invalid locator paragraph", lambda r: r["fragments"][0]["locator"].update(paragraph=-1)
        for name, mutate in mutations():
            with self.subTest(name=name):
                bad = deepcopy(self.record)
                mutate(bad)
                with self.assertRaises(ValueError):
                    JsonContexts(envelope(self.doc["run_id"], [bad]))
                budget = Budget(1, 1)
                with self.assertRaises(ValueError):
                    assess_run(self.source(bad), OfflineModel(), budget)
                self.assertEqual(budget.model_calls, 1)

    def test_custom_source_uses_v1_whitelist_and_normalizes_nullable_locator(self):
        raw = self.record
        frag = raw["fragments"][0]
        original = deepcopy(raw)
        del frag["locator"]["paragraph"]
        for obj in (raw, raw["versions"][0], frag, frag["locator"]):
            obj["unvalidated"] = "must not appear in snapshot"
        result = assess_run(self.source(raw), OfflineModel(), Budget(0, 1))
        saved, = result.contexts["items"]
        self.assertEqual(dict(saved, fragments=saved["fragments"][:1]), original)
        self.assertNotIn("unvalidated", json.dumps(saved))
        self.assertEqual(result.evidence["items"][0]["context_status"], "located")
        self.assertIn("unvalidated", raw)   # Provider-owned input is untouched.

    def test_input_short_quotes_also_require_a_unique_original_lexical_span(self):
        frag = self.record["fragments"][0]
        frag.update(context="We used\r\n  FASTopic for evaluation.", quote="We used FASTopic")
        source = JsonContexts(self.doc)
        normalized = next(iter(source.records()))["fragments"][0]
        self.assertEqual(normalized["quote"], "We used\r\n  FASTopic")
        for quote, context in [
            (".", "A sentence."),
            ("in the", "in the experiment"),
            ("data data", "data data data"),
            ("used Target", "We used Target. They used  Target."),
            ("used Target", "We used\n\nTarget."),
        ]:
            with self.subTest(quote=quote, context=context):
                frag.update(quote=quote, context=context)
                with self.assertRaises(ValueError):
                    JsonContexts(self.doc)
                with self.assertRaises(ValueError):
                    assess_run(self.source(self.record), OfflineModel(), Budget(0, 0))

    def test_offsets_preserve_whitespace_and_skip_nonlexical_substrings(self):
        context = "Target was excellent during recalibration. Other failed during calibration."
        span = original_quote("calibration", context)
        start = len("Target was excellent during recalibration. Other failed during ")
        self.assertEqual(span, (start, start + len("calibration"), "calibration"))
        self.assertEqual(context[span.start:span.end], span.exact_text)
        context = "Earlier. It\r\n improved accuracy."
        span = original_quote("It improved accuracy", context)
        self.assertEqual(context[span.start:span.end], "It\r\n improved accuracy")
        self.assertEqual(span.exact_text, context[span.start:span.end])

    def test_invalid_envelopes(self):
        for malformed in (None, [], {}, dict(self.doc, schema_version="0.9"),
                          dict(self.doc, run_id=" "), dict(self.doc, items="[]")):
            with self.subTest(malformed=type(malformed).__name__):
                with self.assertRaises(ValueError):
                    JsonContexts(malformed)
                if malformed is not None:
                    with self.assertRaises(ValueError):
                        JsonContexts(self.doc, malformed)
        with self.assertRaises(ValueError):
            JsonContexts(self.doc, dict(self.doc, run_id="other"))

    def test_custom_source_duplicate_id_across_pairs_rejected(self):
        bad = dict(self.record, citing_work_id="doi:10.1234/another-work")
        source = self.source(self.record)
        source.records.return_value = [self.record, bad]
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            assess_run(source, OfflineModel(), Budget(1, 1))

    def test_custom_expansion_is_normalized_before_export(self):
        expansion = read_document(DATA / "expansions.json")["items"][0]["fragments"][0]
        raw = deepcopy(expansion)
        raw["extra"] = "private provider object"
        raw["locator"].pop("paragraph")
        source = self.source(self.record)
        source.sections.return_value = (raw["locator"]["section"],)
        source.expand.return_value = [raw]
        run = assess_run(source, OfflineModel(), Budget(0, 2))
        normalized = next(f for f in run.contexts["items"][0]["fragments"]
                          if f["fragment_id"] == raw["fragment_id"])
        self.assertEqual(normalized, expansion)

    def test_invalid_custom_expansion_is_not_published_or_charged(self):
        expansion = read_document(DATA / "expansions.json")["items"][0]["fragments"][0]
        expansion["version_id"] = "unknown-to-B"
        source = self.source(self.record)
        source.sections.return_value = (expansion["locator"]["section"],)
        source.expand.return_value = [expansion]
        budget = Budget(0, 2)
        run = assess_run(source, OfflineModel(), budget)
        evidence, = run.evidence["items"]
        self.assertEqual(evidence["decision"], "unknown")
        exported = run.contexts["items"][0]["fragments"]
        self.assertEqual(exported[0], self.record["fragments"][0])
        self.assertTrue(all(f["context"] == exported[0]["context"] for f in exported))
        self.assertNotIn("unknown-to-B", {f["version_id"] for f in exported})
        event, = [e for e in run.events["items"] if e["outcome"] == "failed"]
        self.assertEqual((event["action"], event["metrics"]["model_calls_used"]), ("expand_context", 0))
        self.assertEqual(budget.model_calls, 1)

    def test_html_source_index_without_page_matches_section_and_paragraph(self):
        version = self.record["versions"][0]
        version.update(format="html", url="https://example.org/paper.html")
        frag = self.record["fragments"][0]
        frag["locator"] = {"section": "Evaluation", "paragraph": 4}
        with tempfile.TemporaryDirectory() as tmp:
            contexts, passages = Path(tmp) / "contexts.json", Path(tmp) / "passages.tsv"
            with passages.open("w", encoding="utf-8", newline="") as out:
                writer = csv.writer(out, delimiter="\t")
                writer.writerow(["url", "page", "section", "paragraph", "text"])
                writer.writerow([version["url"], "", "Evaluation", 4, frag["context"]])
            contexts.write_text(json.dumps(self.doc), encoding="utf-8")
            source = JsonContexts.load(contexts, passages=passages)
            normalized = next(iter(source.records()))["fragments"][0]["locator"]
            self.assertEqual(normalized, {"page": None, "section": "Evaluation", "paragraph": 4})
            for bad in ({"paragraph": 999}, {"section": "Limitations"}, {"paragraph": None}):
                with self.subTest(bad=bad):
                    frag["locator"] = dict(normalized, **bad)
                    contexts.write_text(json.dumps(self.doc), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, "original passage"):
                        JsonContexts.load(contexts, passages=passages)
