"""Second audit: unfamiliar papers, repeated expansion, and isolated index failures."""

import unittest
from unittest.mock import Mock, patch

from scholar_reference_agent.assessment import Budget, assess_run, read_anchor
from scholar_reference_agent.assessment.contexts import JsonContexts, envelope
from scholar_reference_agent.assessment.models import OfflineModel, OpenAICompatibleModel, archived_claim, claim
from tests.test_assessment_audit import fragment, proposal, record, wire


def brinelens_case():
    """Synthetic cross-domain sample; the measurement condition follows the finding."""
    name = "BrineLens"
    paragraph = ("BrineLens achieved higher accuracy for faint diffraction rings. "
                 "Throughout this trial every BrineLens measurement was collected at 12 kelvin. "
                 "BrineLens underestimated the size of grain-boundary voids. "
                 "BrineLens was even more informative, and contained less noise when reconstructing spectra.")
    f = dict(fragment("BL1", paragraph, section="Results", quote="higher accuracy for faint diffraction rings"),
             citation_marker=name, matched_reference="BrineLens (2025).")
    r = dict(record("spectra-study", f), target_work_id="work:BrineLens")
    source = JsonContexts(envelope("brinelens-audit", [r]))
    positive = claim(f, "explicit_praise", "achieved higher accuracy for faint diffraction rings",
                     {"object": name, "metric": "微弱衍射环的重建准确率", "direction": "更高",
                      "conditions": "12 开尔文"})
    positive["conditions"] = [dict(fragment_id="BL1", locator=f["locator"], quote="at 12 kelvin")]
    caveat = claim(f, "criticism", "underestimated the size of grain-boundary voids")
    spectra = claim(f, "explicit_praise", "even more informative, and contained less noise when reconstructing spectra",
                    {"object": name, "metric": "噪声", "direction": "更少"})
    return source, proposal([positive, caveat, spectra])


class SecondAuditTests(unittest.TestCase):
    def test_structured_details_keep_only_grounded_metrics_and_units(self):
        source, response = brinelens_case()
        original = response["claims"][0]
        for wrong in ({"conditions": "12 摄氏度"}, {"conditions": "12 Celsius"},
                      {"conditions": "21 开尔文"}, {"metric": "临床诊断准确率"}, {"direction": "更低"}):
            with self.subTest(wrong=wrong):
                candidate = dict(original, finding={**original["finding"], **wrong})
                model = OpenAICompatibleModel("https://model.invalid", "fixture", "fictional")
                with patch.object(model._opener, "open", return_value=wire(proposal([candidate]))):
                    row, = assess_run(source, model, Budget(0, 1)).evidence["items"]
                self.assertEqual((row["decision"], row["labels"]), ("included", ["explicit_praise"]))
                self.assertIn("报告了正面评价", row["assessment"])
                self.assertIn("at 12 kelvin", row["assessment"])
                self.assertIn(original["quote"], row["assessment"])
                self.assertNotIn(next(iter(wrong.values())), row["assessment"])

        mixed = dict(response["claims"][2], finding={"object": "BrineLens", "metric": "噪声", "direction": "更多"})
        row, = assess_run(source, Mock(propose=Mock(return_value=proposal([mixed]))),
                         Budget(0, 1)).evidence["items"]
        self.assertIn("报告了正面评价", row["assessment"])
        self.assertNotIn("噪声更多", row["assessment"])

    def test_personal_endorsement_is_removed_from_every_description_field(self):
        source, response = brinelens_case()
        original = response["claims"][0]
        phrases = ("吴教授对该方法给予高度评价", "the lead author highly recommends this method")
        for field in ("object", "metric", "direction", "conditions", "free text"):
            for phrase in phrases:
                with self.subTest(field=field, phrase=phrase):
                    finding = phrase if field == "free text" else {**original["finding"], field: phrase}
                    candidate = archived_claim(dict(original, finding=finding))
                    model = Mock(propose=Mock(return_value=proposal([candidate])))
                    row, = assess_run(source, model, Budget(0, 1)).evidence["items"]
                    self.assertEqual(row["decision"], "included")
                    self.assertIn("施引论文作者团队：", row["assessment"])
                    self.assertIn("报告了正面评价", row["assessment"])
                    self.assertNotIn(phrase, row["assessment"])

    def test_unsupported_direction_and_personal_endorsement_do_not_reach_report(self):
        source, response = brinelens_case()
        for detail, expected in (("微弱衍射环的准确率下降", "unknown"),
                                 ("Altair 的微弱衍射环重建准确率更高", "included"),
                                 ("李教授强烈推荐 BrineLens", "included"),
                                 ("Prof. X endorses BrineLens，效果很好", "included")):
            with self.subTest(detail=detail):
                c = archived_claim(dict(response["claims"][0], finding=detail))
                run = assess_run(source, Mock(propose=Mock(return_value=proposal([c]))), Budget(0, 1))
                e, = run.evidence["items"]
                self.assertEqual(e["decision"], expected)
                self.assertNotIn(detail, e["assessment"])

    def test_brinelens_structured_online_and_offline_are_domain_neutral(self):
        src, response = brinelens_case()
        online = OpenAICompatibleModel("https://model.invalid", "fixture", "fictional")
        with patch.object(online._opener, "open", return_value=wire(response)):
            online_result = assess_run(src, online, Budget(0, 1))
        offline_result = assess_run(src, OfflineModel(), Budget(0, 1))
        for run in (online_result, offline_result):
            e, = run.evidence["items"]
            self.assertEqual(e["decision"], "included", e["assessment"])
            self.assertIn("explicit_praise", e["labels"])
            self.assertIn("criticism", e["labels"])
            self.assertNotIn("主题", e["assessment"])
            self.assertIn("12 kelvin", e["assessment"])
            for term in ("faint diffraction rings", "grain-boundary voids"):
                self.assertIn(term, e["assessment"])
        text = online_result.evidence["items"][0]["assessment"]
        for description in ("微弱衍射环的重建准确率更高", "12 开尔文", "噪声更少"):
            self.assertIn(description, text)
        self.assertIn("underestimated the size of grain-boundary voids", text)
        self.assertIn("when reconstructing spectra", text)
        for item, detail in zip(response["claims"][1:], ("BrineLens 低估了晶界孔洞的尺寸", "光谱重建的信息量更高、噪声更少")):
            item.update(archived_claim(dict(item, finding=detail)))
        replay = assess_run(src, Mock(propose=Mock(return_value=response)), Budget(0, 1))
        for description in ("低估了晶界孔洞", "光谱重建"):
            self.assertIn(description, replay.evidence["items"][0]["assessment"])

    def test_prevalidated_offset_is_used_in_the_second_sentence(self):
        text = "Target was excellent during recalibration. Other failed during calibration."
        f = fragment("F", text, quote="calibration")
        c = claim(f, "explicit_praise", "calibration")
        span = read_anchor(c, {"F": f}).span
        self.assertEqual((span.start, span.end, span.exact_text),
                         (text.rfind("calibration"), len(text) - 1, "calibration"))
        run = assess_run(JsonContexts(envelope("audit", [record("p", f)])),
                         Mock(propose=Mock(return_value=proposal([c]))), Budget(0, 1))
        self.assertEqual(run.evidence["items"][0]["decision"], "unknown")

    def test_multiple_unfamiliar_sections_and_exhaustion(self):
        initial = fragment("B", "We compared Target as a baseline.")
        dull = fragment("D", "We report materials.", section="Materials ledger")
        use = fragment("U", "We adopted Target as our encoder.", section="Beneath the salt")
        src = JsonContexts(envelope("audit", [record("p", initial)]),
                           envelope("audit", [record("p", dull, use)]))
        for calls, expansions, expected in ((3, 2, "included"), (2, 2, "unknown"), (3, 1, "unknown")):
            with self.subTest(calls=calls, expansions=expansions):
                initial_claim = claim(initial, "baseline_comparison")
                answers = [proposal([initial_claim]), proposal([initial_claim]),
                           proposal([initial_claim, claim(use, "method_adoption")])]
                model = Mock(propose=Mock(side_effect=answers))
                run = assess_run(src, model, Budget(0, calls), max_expansions=expansions)
                e, = run.evidence["items"]
                self.assertEqual(e["decision"], expected)
                self.assertIn("Beneath the salt", e["assessment"] if expected == "unknown"
                              else run.events["items"][-1]["detail"])
                self.assertEqual([args.args[1][-1]["fragment_id"] for args in model.propose.call_args_list],
                                 ["B", "D", "U"] if expected == "included" else ["B", "D"])

    def test_middle_sections_timeout_keeps_first_and_last_rows(self):
        rows = [record(f"p{i}", fragment(str(i), "We adopted Target as our encoder.")) for i in range(3)]
        src = Mock(wraps=JsonContexts(envelope("audit", rows)), run_id="audit")
        src.sections.side_effect = [(), TimeoutError("index unavailable"), ()]
        def respond(key, visible, sections):
            return proposal([claim(visible[0], "method_adoption")])
        budget = Budget(7, 3)
        run = assess_run(src, Mock(propose=respond), budget)
        self.assertEqual([e["decision"] for e in run.evidence["items"]], ["included", "unknown", "included"])
        failed, = [e for e in run.events["items"] if e["outcome"] == "failed"]
        self.assertEqual((failed["citing_work_id"], failed["metrics"]["model_calls_used"]), ("p1", 0))
        self.assertIn("TimeoutError", failed["detail"])
        self.assertEqual(budget, Budget(7, 1))
