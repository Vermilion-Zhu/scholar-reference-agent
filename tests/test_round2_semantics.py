import unittest

from scholar_reference_agent.assessment.contexts import original_quote
from scholar_reference_agent.assessment.semantics import candidate_claims, classify, condition_applies


def fragment(text, target="Target", fid="paragraph"):
    return {"fragment_id": fid, "citation_marker": target, "context": text,
            "version_id": "pdf", "locator": {"page": 2, "section": "Results"}}


def judgment(text, quote, label, target="Target"):
    return classify(fragment(text, target), original_quote(quote, text), label)[0]


class PredicateEvidenceTests(unittest.TestCase):
    def test_excluded_target_cannot_borrow_baseline_or_background_predicates(self):
        for marker in ("instead of", "rather than", "excluding", "except", "except for", "other than"):
            with self.subTest(marker=marker), self.assertRaises(ValueError):
                judgment(f"We used Altair as a baseline {marker} Target.", "Target", "baseline_comparison")
        with self.assertRaises(ValueError):
            judgment("Unlike Target, we discussed Altair.", "Target", "background_mention")
        self.assertEqual(judgment("We used Target as a baseline instead of Altair.", "Target", "baseline_comparison"),
                         "baseline_comparison")
        self.assertEqual(judgment("Unlike Altair, we discussed Target.", "Target", "background_mention"),
                         "background_mention")

    def test_cross_fragment_conditions_require_physical_proximity_and_no_conflict(self):
        setup = fragment("Throughout this trial every Target measurement was collected at 12 kelvin.", fid="setup")
        accurate = fragment("Target was accurate at room temperature.", fid="outcome")
        setup_loc, claim_loc = setup["locator"], accurate["locator"]
        for setup_pos, claim_pos, explicit, expected in (
                ({"page": 2}, {"page": 20}, True, False),
                ({"page": 2}, {"page": 20}, False, False),
                ({"page": 2}, {"page": 3}, True, False),
                ({"page": 2}, {"page": 3}, False, True),
                ({"page": None, "paragraph": 2}, {"page": None, "paragraph": 5}, False, False),
                ({"page": None, "paragraph": 2}, {"page": None, "paragraph": 4}, False, True)):
            with self.subTest(setup_pos=setup_pos, claim_pos=claim_pos, explicit=explicit):
                cond = dict(setup, locator={**setup_loc, **setup_pos})
                outcome = dict(accurate, locator={**claim_loc, **claim_pos})
                if not explicit:
                    outcome["context"] = "Target was accurate."
                neighbors = [cond, outcome]
                if expected:
                    # A physical neighbor can appear elsewhere in the input order.
                    neighbors.insert(1, fragment("Unrelated intermediate input.", fid="unrelated"))
                setting = original_quote("at 12 kelvin", cond["context"])
                finding = original_quote("was accurate", outcome["context"])
                self.assertEqual(condition_applies(cond, setting, outcome, finding, neighbors), expected)

    def test_passive_advantage_with_coordinated_adverbs_is_a_loss(self):
        for modifiers in ("clearly consistently", "clearly and consistently"):
            text = f"Target was {modifiers} outperformed by Altair."
            with self.subTest(modifiers=modifiers):
                with self.assertRaisesRegex(ValueError, "attributed to the target"):
                    judgment(text, "outperformed by Altair", "explicit_praise")
                self.assertEqual(judgment(text, "outperformed by Altair", "criticism"), "criticism")
        self.assertEqual(judgment("Target clearly and consistently outperformed Altair.",
                                  "outperformed Altair", "explicit_praise"), "explicit_praise")

    def test_general_method_competitors_block_cross_sentence_coreference(self):
        for rival in ("a simple baseline", "another baseline", "other methods", "prior approaches"):
            for subject in ("This approach", "It", "The model"):
                with self.subTest(rival=rival, subject=subject), self.assertRaises(ValueError):
                    text = f"We evaluated Target and {rival}. {subject} reduced error."
                    judgment(text, "reduced error", "explicit_praise")

    def test_report_attribution_and_incomplete_adoption(self):
        cases = (
            ("Earlier studies found Target is superior, but we observed no benefit.",
             "Target is superior", "explicit_praise"),
            ("Prior work reported that it adopted Target as its encoder.",
             "adopted Target as its encoder", "method_adoption"),
            ("Altair's authors adopted Target as their encoder.", "adopted Target", "method_adoption"),
        )
        for text, quote, label in cases:
            with self.subTest(text=text), self.assertRaises(ValueError):
                judgment(text, quote, label)
        mixed = "Prior work reported that it adopted Target, but we found Target was accurate."
        self.assertEqual(judgment(mixed, "Target was accurate", "explicit_praise"), "explicit_praise")
        for construction in ("considered adopting", "have yet to adopt", "are yet to adopt"):
            text = f"We {construction} Target."
            with self.subTest(construction=construction):
                self.assertEqual(judgment(text, construction.split()[-1] + " Target", "method_adoption"),
                                 "background_mention")

    def test_window_never_borrows_a_different_methods_predicate(self):
        for text, label in (("We described Target and compared against Altair.", "baseline_comparison"),
                            ("We compared against Target. We described Altair.", "background_mention"),
                            ("Target was accurate, but we compared against Altair.", "baseline_comparison")):
            with self.subTest(text=text), self.assertRaises(ValueError):
                judgment(text, "Target", label)
        self.assertEqual(judgment("Earlier studies described Target.", "Target", "background_mention"),
                         "background_mention")

    def test_conditions_cannot_move_between_concurrent_outcomes_or_from_negation(self):
        for text, conclusion in (
            ("At 12 kelvin Altair failed, and Target was accurate at room temperature.", "was accurate"),
            ("At 12 kelvin Altair failed and Target achieved high accuracy.", "achieved high accuracy"),
            ("Target was never measured at 12 kelvin. Target was accurate.", "was accurate"),
        ):
            with self.subTest(text=text):
                frag = fragment(text)
                claim_span = original_quote(conclusion, text)
                setting = "At 12 kelvin" if text.startswith("At") else "at 12 kelvin"
                self.assertFalse(condition_applies(frag, original_quote(setting, text),
                                                   frag, claim_span, [frag]))
        text = "At 12 kelvin Altair failed, and Target was accurate at room temperature."
        frag = fragment(text)
        self.assertTrue(condition_applies(frag, original_quote("at room temperature", text),
                                          frag, original_quote("was accurate", text), [frag]))

    def test_irrelevant_adverbial_and_unique_token_offsets(self):
        text = "Target was excellent during recalibration. Other failed during calibration."
        span = original_quote("calibration", text)
        self.assertEqual(text[:span.start], "Target was excellent during recalibration. Other failed during ")
        with self.assertRaises(ValueError):
            classify(fragment(text), span, "explicit_praise")
        with self.assertRaises(ValueError):
            judgment("We adopted Target during calibration.", "calibration", "method_adoption")

    def test_passive_losses_and_other_entity_modifiers(self):
        for verb in ("outperformed", "surpassed", "beaten"):
            text = f"Target was {verb} by Altair."
            with self.subTest(verb=verb):
                with self.assertRaises(ValueError):
                    judgment(text, text, "explicit_praise")
                self.assertEqual(judgment(text, text, "criticism"), "criticism")
        for inferior in ("inferior to", "worse than"):
            text = f"We found Target {inferior} the highly effective Altair."
            with self.subTest(inferior=inferior):
                with self.assertRaises(ValueError):
                    judgment(text, "highly effective Altair", "explicit_praise")
                self.assertEqual(judgment(text, text, "criticism"), "criticism")

    def test_passive_positive_target_and_numeric_reference(self):
        for verb in ("shown", "found", "observed"):
            text = f"FASTopic is {verb} to produce more coherent topics than LDA."
            with self.subTest(verb=verb):
                self.assertEqual(judgment(text, "produce more coherent topics", "explicit_praise", "FASTopic"),
                                 "explicit_praise")
        text = "[12] achieves strong coherence on biomedical abstracts."
        self.assertEqual(judgment(text, "achieves strong coherence", "explicit_praise", "[12]"),
                         "explicit_praise")

    def test_stance_and_neutral_fact(self):
        for verb in ("dispute", "challenge", "refute", "question"):
            text = f"We {verb} the claim that Target is excellent."
            with self.subTest(verb=verb), self.assertRaises(ValueError):
                judgment(text, "Target is excellent", "explicit_praise")
        with self.assertRaises(ValueError):
            judgment("Other researchers claimed that Target is excellent.", "excellent", "explicit_praise")
        for text in ("Chen reported that Target is excellent.", "Target is excellent according to Chen.",
                     "Target was tested alongside the highly effective Altair."):
            with self.subTest(text=text), self.assertRaises(ValueError):
                judgment(text, "excellent" if "excellent" in text else "highly effective Altair", "explicit_praise")
        with self.assertRaises(ValueError):
            judgment("Target was evaluated in March.", "evaluated in March", "criticism")

    def test_refused_expected_and_next_release(self):
        for construction in ("declined to adopt", "refused to adopt", "chose not to adopt",
                             "decided against adopting", "opted not to adopt", "refrained from adopting"):
            text = f"We {construction} Target."
            with self.subTest(action=construction):
                self.assertEqual(judgment(text, text, "method_adoption"), "background_mention")
        for subject in ("The next release", "The upcoming release"):
            for auxiliary in ("is expected to", "is slated to", "is scheduled to", "is intended to"):
                text = f"{subject} {auxiliary} incorporate Target."
                with self.subTest(subject=subject, aux=auxiliary):
                    self.assertEqual(judgment(text, "incorporate Target", "method_adoption"), "background_mention")

    def test_concessives_and_coreference_without_competitors(self):
        for opening in ("While", "Although", "Whereas"):
            text = f"{opening} LDA struggles on short texts, Target remains stable and accurate."
            with self.subTest(opening=opening):
                self.assertEqual(judgment(text, "stable and accurate", "explicit_praise"), "explicit_praise")
        for pronoun in ("It", "This method", "This approach", "The model"):
            text = f"We evaluate Target on X. {pronoun} significantly reduces noise."
            with self.subTest(pronoun=pronoun):
                self.assertEqual(judgment(text, "reduces noise", "explicit_praise"), "explicit_praise")
                with self.assertRaises(ValueError):
                    judgment(text.replace("Target on", "Target and Altair on"), "reduces noise", "explicit_praise")

    def test_general_measurement_condition_and_neutral_spectral_claims(self):
        text = ("BrineLens accurately reconstructed weak diffraction rings. "
                "BrineLens underestimated grain-boundary voids. "
                "Throughout this trial every BrineLens measurement was collected at 12 kelvin. "
                "BrineLens was even more informative, and contained less noise when reconstructing spectra.")
        frag = fragment(text, "BrineLens")
        rating = original_quote("accurately reconstructed weak diffraction rings", text)
        setting = original_quote("at 12 kelvin", text)
        self.assertTrue(condition_applies(frag, setting, frag, rating, [frag]))
        findings = candidate_claims(frag)
        self.assertEqual([label for _, label in findings], ["explicit_praise", "criticism", "explicit_praise"])
        for span, label in findings:
            self.assertNotIn("主题", classify(frag, span, label)[1])
        # Same section, a separate experiment, wrong applicability.
        other = text.replace("Throughout this trial", "In a separate trial")
        other_frag = fragment(other, "BrineLens")
        self.assertFalse(condition_applies(other_frag, original_quote("at 12 kelvin", other), other_frag,
                                           original_quote(rating.exact_text, other), [other_frag]))
        numbered = "BrineLens was accurate in Trial 2. In Trial 2, the temperature was fixed at 12 kelvin."
        numbered_frag = fragment(numbered, "BrineLens")
        self.assertTrue(condition_applies(numbered_frag, original_quote("at 12 kelvin", numbered), numbered_frag,
                                          original_quote("was accurate", numbered), [numbered_frag]))

    def test_reconstruction_modifier_only_qualifies_its_own_observation(self):
        text = ("BrineLens accurately reconstructed weak diffraction rings. "
                "Throughout this trial every BrineLens measurement was collected at 12 kelvin. "
                "BrineLens underestimated grain-boundary voids. "
                "BrineLens contained less noise when reconstructing spectra.")
        frag = fragment(text, "BrineLens")
        trial, modifier = [original_quote(q, text) for q in ("at 12 kelvin", "when reconstructing spectra")]
        for q in ("accurately reconstructed", "underestimated grain-boundary voids", "contained less noise"):
            with self.subTest(q=q):
                span = original_quote(q, text)
                self.assertTrue(condition_applies(frag, trial, frag, span, [frag]))
                self.assertEqual(condition_applies(frag, modifier, frag, span, [frag]), q == "contained less noise")
