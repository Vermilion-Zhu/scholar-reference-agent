import json
import unittest
from pathlib import Path

from scholar_reference_agent.assessment.models import OfflineModel
from scholar_reference_agent.assessment.contexts import original_quote
from scholar_reference_agent.assessment.semantics import classify as classify_span, condition_applies as applies_to_spans


def classify(frag, quote, label, aliases=()):
    return classify_span(frag, original_quote(quote, frag["context"]), label, aliases)


def condition_applies(condition_frag, condition_quote, target_frag, claim_quote, visible):
    return applies_to_spans(condition_frag, original_quote(condition_quote, condition_frag["context"]),
                            target_frag, original_quote(claim_quote, target_frag["context"]), visible)



DATA = Path(__file__).resolve().parents[1] / "examples/module-c"


class LocalAttributionTests(unittest.TestCase):
    def setUp(self):
        item, = json.loads((DATA / "expansions.json").read_text(encoding="utf8"))["items"]
        self.s3, = item["fragments"]

    def check(self, text, quote, label):
        frag = dict(self.s3, citation_marker="Target", context=text)
        return classify(frag, quote, label)[0]

    def test_foreign_praise_from_real_s3_section_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "attributed to the target"):
            classify(self.s3, "most specific, most informative and cleanest topics", "explicit_praise")

    def test_explicit_other_object_does_not_inherit_background_citation(self):
        text = "We cite Target for background. We used Other for evaluation."
        frag = dict(self.s3, context=text, citation_marker="Target")
        for model in ("offline", "explicit"):
            with self.subTest(model=model):
                if model == "offline":
                    claims = OfflineModel().propose(("target", "citing"), [frag], ())["claims"]
                    self.assertEqual([c["label"] for c in claims], ["background_mention"])
                    self.assertNotIn("used Other", claims[0]["quote"])
                else:
                    with self.assertRaisesRegex(ValueError, "attributed to the target"):
                        classify(frag, "used Other for evaluation", "resource_reuse")
        for sentence in ("Other was better than Target.", "Target was mentioned, but Other was excellent.",
                         "Target was compared with Other, which was excellent."):
            with self.subTest(sentence=sentence), self.assertRaises(ValueError):
                self.check(sentence, "better" if "better" in sentence else "excellent", "explicit_praise")
        self.assertEqual(self.check("Target achieved outstanding accuracy.", "outstanding accuracy",
                                    "explicit_praise"), "explicit_praise")

    def test_sentence_final_punctuation_cannot_borrow_the_next_target(self):
        for foreign, target, label in (("We used Other.", "We used Target.", "method_adoption"),
                                       ("Other was excellent.", "Target was excellent.", "explicit_praise")):
            with self.subTest(label=label), self.assertRaises(ValueError):
                self.check(f"{foreign} {target}", foreign, label)

    def test_negation_and_intentions_are_not_completed_reuse(self):
        for text in ("We did not reuse Target.", "We aim to reuse Target next year.",
                     "Future work could reuse Target."):
            with self.subTest(text=text):
                self.assertEqual(self.check(text, "reuse Target", "resource_reuse"), "background_mention")

    def test_completed_target_action_survives_subordinate_future(self):
        sentence = "We used Target so future work could extend our system."
        for quote in ("used Target", sentence):
            with self.subTest(quote=quote):
                self.assertEqual(self.check(sentence, quote, "method_adoption"), "method_adoption")

    def test_baseline_list_does_not_override_next_sentence_in_baseline_section(self):
        text = "The baselines were Target and Other. We adopted Target as our encoder."
        frag = dict(self.s3, context=text, citation_marker="Target",
                    locator={"page": 7, "section": "Baselines", "paragraph": None})
        self.assertEqual(classify(frag, "baselines were Target and Other", "method_adoption")[0],
                         "baseline_comparison")
        self.assertEqual(classify(frag, "adopted Target as our encoder", "method_adoption")[0],
                         "method_adoption")

    def test_supported_local_citation_and_same_sentence_coreference(self):
        frag = dict(self.s3, citation_marker="[17]", context="We adopted the method [17].")
        self.assertEqual(classify(frag, "adopted the method [17]", "method_adoption")[0],
                         "method_adoption")
        self.assertEqual(self.check("We evaluated Target and we used it as our encoder.",
                                    "used it as our encoder", "method_adoption"), "method_adoption")
        with self.assertRaises(ValueError):
            self.check("We compared Target with Other and we used it as our encoder.",
                       "used it as our encoder", "method_adoption")
        with self.assertRaises(ValueError):
            self.check("We extended Target.", "extended Target", "resource_reuse")
        self.assertEqual(self.check("We adopted Target without changing our tokenizer.",
                                    "adopted Target", "method_adoption"), "method_adoption")
        frag = dict(frag, citation_marker="[17]", context="We reused FooCorpus.")
        self.assertEqual(classify(frag, "reused FooCorpus", "resource_reuse", ["FooCorpus"])[0],
                         "resource_reuse")

    def test_reworded_experiment_scope_and_competing_experiment(self):
        source = dict(self.s3, context=self.s3["context"].replace("focus on the models",
                                                                 "consider the models"))
        claims = OfflineModel().propose(("target", "citing"), [source], ())["claims"]
        setting = "extract 20 topics from the 20 Newsgroups dataset"
        positive, = [c for c in claims if c["label"] == "explicit_praise"]
        self.assertTrue(any("20 Newsgroups" in c["quote"] for c in positive["conditions"]))
        unrelated = "extract 60 topics from the Other dataset"
        source["context"] = ("In another experiment we consider all models which " + unrelated +
                             ". In a separate experiment, " + source["context"])
        self.assertFalse(condition_applies(source, unrelated, source, positive["quote"], [source]))
        later = dict(self.s3, fragment_id="another-setup", context=source["context"])
        self.assertFalse(condition_applies(later, unrelated, self.s3, positive["quote"], [self.s3, later]))
        mixed = dict(source, context="Other used 60 topics, whereas Target was more accurate on Dataset B.")
        self.assertFalse(condition_applies(mixed, "60 topics", mixed, "more accurate", [mixed]))


if __name__ == "__main__":
    unittest.main()
