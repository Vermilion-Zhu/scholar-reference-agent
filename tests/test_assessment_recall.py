"""Recall and attribution checks shared by the offline and proposal paths."""

import json
import unittest
from unittest.mock import patch

from scholar_reference_agent.assessment import Budget, assess_run, validate_claims
from scholar_reference_agent.assessment.contexts import JsonContexts, envelope
from scholar_reference_agent.assessment.models import OfflineModel, OpenAICompatibleModel, claim
from tests.test_assessment_audit import fragment, proposal, record, wire


class RecallTests(unittest.TestCase):
    def assess(self, text, marker="MethodX", reference="MethodX (2024)."):
        f = dict(fragment("F", text), citation_marker=marker, matched_reference=reference)
        source = JsonContexts(envelope("recall", [record("citing", f)]))
        result = assess_run(source, OfflineModel(), Budget(0, 1))
        item, = result.evidence["items"]
        if item["decision"] in {"included", "filtered"}:
            self.assertEqual(item["context_status"], "located")
            self.assertGreaterEqual(len(item["fragment_ids"]), 1)
        return f, item

    def both_paths(self, text, label, quote=None, *, reference="MethodX (2024)."):
        f, offline = self.assess(text, reference=reference)
        model = OpenAICompatibleModel("https://example.invalid", "fixture", "fictional")
        source = JsonContexts(envelope("recall", [record("citing", f)]))
        response = wire(proposal([claim(f, label, quote)]))
        with patch.object(model._opener, "open", return_value=response) as send:
            online, = assess_run(source, model, Budget(0, 1)).evidence["items"]
        send.assert_called_once()
        return offline, online

    def test_category_predicate_does_not_rate_its_output_list(self):
        for text in (
            "We compare against other state-of-the-art systems that output models: MethodA, MethodX.",
            "We compare against cutting-edge systems which generate models like MethodA and MethodX.",
            "We compare against state-of-the-art systems producing models: MethodA, MethodX.",
            "We compare against strong systems that output models: MethodA, MethodX.",
        ):
            with self.subTest(text=text):
                offline, online = self.both_paths(text, "explicit_praise")
                self.assertEqual(offline["labels"], ["baseline_comparison"])
                self.assertNotIn("explicit_praise", online["labels"])
                self.assertIn("attributed to the target", online["assessment"])

    def test_coordinated_named_subjects_keep_both_orders(self):
        for intro in ("such as", "like", "including"):
            for members in ("MethodA and MethodX", "MethodX and MethodA"):
                text = f"In this study, cutting-edge models {intro} {members} were evaluated."
                with self.subTest(text=text):
                    for item in self.both_paths(text, "explicit_praise"):
                        self.assertEqual(item["decision"], "included")
                        self.assertIn("explicit_praise", item["labels"])
                        self.assertIn(members, item["assessment"])
        for item in self.both_paths("MethodA is fast and MethodX fails.", "criticism", "MethodX fails"):
            self.assertEqual(item["labels"], ["criticism"])
            self.assertNotIn("MethodA", item["assessment"])

    def test_generic_competitors_block_pronoun_criticism(self):
        quote = "This approach is costly."
        for text in (
            "We evaluated MethodX and two alternatives. This approach is costly.",
            "We compared MethodX and a modified version of it. This approach is costly.",
            "We evaluated MethodX or an improved variant of it. This approach is costly.",
            "We compared MethodX with other baselines. This approach is costly.",
            "We tested MethodX versus a new model. This approach is costly.",
            "We tested MethodX vs. an alternative version of it. This approach is costly.",
        ):
            with self.subTest(text=text):
                offline, online = self.both_paths(text, "criticism", quote)
                self.assertNotIn("criticism", offline["labels"])
                self.assertNotIn("explicit_praise", offline["labels"])
                self.assertNotIn("criticism", online["labels"])
                self.assertIn("attributed to the target", online["assessment"])
        for item in self.both_paths("We evaluated MethodX. " + quote, "criticism", quote):
            self.assertIn("criticism", item["labels"])

    def test_background_prose_requires_an_anchor(self):
        for text, marker in (("MethodX gener-ates queries from documents.", "MethodX"),
                             ("Systems like MethodX[59] use document embeddings.", "[59]")):
            with self.subTest(text=text):
                _, item = self.assess(text, marker)
                self.assertEqual((item["decision"], item["labels"]), ("filtered", ["background_mention"]))
                self.assertIn(text.rstrip("."), item["assessment"])

    def test_joined_numeric_citation_requires_matching_bibliography_entry(self):
        reference = "33. Lee, A. MethodY: Other topics. 34. Wu, X. MethodX: Adaptive topic modeling."
        text = "MethodX34, similar to MethodY, utilizes document embeddings; however, it employs transport plans."
        for item in self.both_paths(text, "background_mention", reference=reference):
            self.assertEqual((item["decision"], item["labels"]), ("filtered", ["background_mention"]))
            self.assertIn(text.rstrip("."), item["assessment"])
        for text in (text.replace("MethodX34", "MethodX33"), text.replace("MethodX34", "MethodX340")):
            for item in self.both_paths(text, "background_mention", reference=reference):
                self.assertEqual((item["decision"], item["labels"]), ("unknown", []))

    def test_background_models_predicate_requires_a_named_subject(self):
        text = "MethodX also models topic-word distributions via transport plans."
        for item in self.both_paths(text, "background_mention"):
            self.assertEqual((item["decision"], item["labels"]), ("filtered", ["background_mention"]))
        for text in ("Models of MethodX and MethodY.", "MethodX models in computer science."):
            for item in self.both_paths(text, "background_mention"):
                self.assertEqual((item["decision"], item["labels"]), ("unknown", []))

    def test_named_ratings(self):
        for text in ("MethodX (Lee, 2024), a state-of-the-art model for retrieval.",
                     "We studied cutting-edge models such as MethodA and MethodX.",
                     "The optimal approach MethodX was selected.",
                     "We report good classification results of MethodX.",
                     "We evaluated strong neural topic mod-els (MethodX).",
                     "Models that excel in ranking, such as ModelA and MethodX, were tested.",
                     "MethodX excels in ranking.", "MethodX covers diverse concepts."):
            with self.subTest(text=text):
                f, item = self.assess(text)
                self.assertEqual(item["decision"], "included")
                self.assertIn("explicit_praise", item["labels"])
                self.assertEqual(validate_claims([claim(f, "explicit_praise")], [f])[0].label, "explicit_praise")

    def test_qualitative_skeleton_is_equivalent_to_null(self):
        f = fragment("F", "Target, a state-of-the-art model, was evaluated.")
        valid = claim(f, "explicit_praise", finding=None)
        expected = validate_claims([valid], [f])
        self.assertEqual(expected[0].label, "explicit_praise")
        for skeleton in ({}, {"object": "Target", "metric": None, "direction": None, "conditions": None},
                         {"metric": "  ", "direction": "\t", "conditions": "unsupported"},
                         {"object": "Target", "direction": None}):
            with self.subTest(skeleton=skeleton):
                self.assertEqual(validate_claims([dict(valid, finding=skeleton)], [f]), expected)

    def assert_rejected_pair(self, finding, diagnostic, key="fictional"):
        f = fragment("F", "Target was accurate.")
        claims = [claim(f, "explicit_praise"), claim(f, "explicit_praise", finding=finding)]
        with self.assertRaisesRegex(ValueError, diagnostic):
            validate_claims(claims, [f])
        raw = []
        model = OpenAICompatibleModel("https://example.invalid", "fixture", key, raw_responses=raw)
        source = JsonContexts(envelope("recall", [record("citing", f)]))
        with patch.object(model._opener, "open", return_value=wire(proposal(claims))):
            run = assess_run(source, model, Budget(0, 1))
        item, = run.evidence["items"]
        self.assertEqual((item["decision"], item["fragment_ids"], item["labels"]), ("unknown", [], []))
        self.assertEqual(run.events["items"][0]["outcome"], "failed")
        self.assertIn(diagnostic, item["assessment"])
        return json.dumps([run.evidence, run.events, run.contexts, raw], ensure_ascii=False)

    def test_partial_measurement_aborts_the_pair(self):
        for finding in ({"object": "Target", "metric": "accuracy", "direction": None},
                        {"object": "Target", "direction": "higher", "metric": " "},
                        {"metric": "accuracy", "direction": "higher"}):
            with self.subTest(finding=finding):
                self.assert_rejected_pair(finding, "Structured finding")

    def test_invalid_skeleton_never_bypasses_field_checks_or_redaction(self):
        key = "fixture'\"\\密钥é"
        for finding, diagnostic in (({key: None}, "Invalid structured finding fields"),
                                    ({"conditions": {"echo": key}}, "finding.conditions: dict"),
                                    ({"object": [key]}, "finding.object: list"),
                                    (key, "finding: str")):
            with self.subTest(diagnostic=diagnostic):
                output = self.assert_rejected_pair(finding, diagnostic, key)
                self.assertIn("[REDACTED]", output)
                self.assertNotIn("fixture", output)

    def test_intent_and_comparison_roster_are_not_direct_praise(self):
        for text in ("MethodX is designed to be fast, stable, and transferable.",
                     "MethodX is designed to be stable.", "MethodX aims to be accurate.",
                     "MethodX is intended to be a state-of-the-art method.",
                     "We compare against state-of-the-art models that output vectors: Alpha, MethodX, and Beta."):
            with self.subTest(text=text):
                f, item = self.assess(text)
                self.assertNotIn("explicit_praise", item["labels"])
                with self.assertRaises(ValueError):
                    validate_claims([claim(f, "explicit_praise")], [f])
        self.assertEqual(item["decision"], "filtered")
        _, rated = self.assess("MethodX, a state-of-the-art model for ranking, was evaluated.")
        self.assertIn("explicit_praise", rated["labels"])

    def test_praise_survives_comparisons_and_criticism(self):
        for text, other in (
            ("We compared against MethodX, a state-of-the-art model.", "baseline_comparison"),
            ("MethodX, a state-of-the-art model, was outperformed by Another.", "baseline_comparison"),
            ("MethodX is a strong baseline but was surpassed by Another.", "criticism"),
            ("MethodX covers diverse topics but is costly.", "criticism"),
            ("MethodX is a strong model. Our system outperforms models (Alpha, MethodX).", "baseline_comparison"),
        ):
            with self.subTest(text=text):
                _, item = self.assess(text)
                self.assertTrue({"explicit_praise", other} <= set(item["labels"]), item)

    def test_combined_scores_keep_caveat_and_are_not_single_model_praise(self):
        for text in ("We evaluated MethodX + ModuleY on the benchmark.",
                     "Combining MethodX with ModuleY yielded better accuracy.",
                     "The diversity value of 0.82 in the MethodX + ModuleY model, "
                     "although lower than the original 0.96, is still high."):
            with self.subTest(text=text):
                f, item = self.assess(text)
                self.assertEqual(item["labels"], ["extension"])
                self.assertIn(text.rstrip("."), item["assessment"])
        short = claim(f, "method_adoption", "MethodX + ModuleY",
                      {"object": "MethodX", "metric": "准确率", "direction": "更高"})
        finding, = validate_claims([short], [f])
        self.assertIn("lower than the original 0.96", finding.anchor.quote)
        self.assertIn("组合", finding.text)

    def test_table_and_symbol_blocks_are_not_evidence(self):
        for text in ("MethodX | Baseline | 0.8", "MethodX /CIRCLE /LEFTCIRCLE/Circle is excellent.",
                     "Dataset Baseline MethodX 0.31 0.44 0.41 0.63 ModelA 0.45 0.60 0.72 0.94",
                     "Baseline MethodX + ModuleY 0.45 0.6 0.78 0.32"):
            with self.subTest(text=text):
                f, item = self.assess(text)
                self.assertEqual((item["decision"], item["fragment_ids"]), ("unknown", []))
                for label in ("baseline_comparison", "background_mention", "extension", "explicit_praise"):
                    with self.assertRaises(ValueError):
                        validate_claims([claim(f, label)], [f])

    def test_grouped_references_and_ambiguous_pronouns(self):
        for marker in ("[12, 13]", "(Lee, 2024; Kim, 2023)", "(A; B; C)"):
            text = f"Recent studies proposed strong models {marker}. This approach is costly."
            with self.subTest(marker=marker):
                f, item = self.assess(text, marker)
                self.assertEqual(item["labels"], ["background_mention"])
                self.assertEqual(item["decision"], "filtered")
                for label, quote in (("explicit_praise", text.split(". ")[0]), ("criticism", "costly")):
                    with self.assertRaises(ValueError):
                        validate_claims([claim(f, label, quote)], [f])

    def test_unrelated_ratings_and_unrealized_combinations(self):
        for text in ("We compared MethodX with Other, a state-of-the-art model.",
                     "We tested MethodX against a strong model Other.",
                     "We plan to test MethodX + ModuleY next year.",
                     "We considered combining MethodX with ModuleY.",
                     "We used Other instead of MethodX, a cutting-edge approach.",
                     "MethodX + ModuleY achieved higher accuracy.",
                     "MethodX was not a strong model."):
            with self.subTest(text=text):
                _, item = self.assess(text)
                self.assertNotIn("explicit_praise", item["labels"])
                if "achieved" not in text:
                    self.assertNotIn("extension", item["labels"])
