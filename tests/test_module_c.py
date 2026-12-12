import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
from urllib.error import HTTPError

from scholar_reference_agent.assessment import Budget, assess_run
from scholar_reference_agent.assessment.contexts import JsonContexts, envelope, read_document
from scholar_reference_agent.assessment.models import OfflineModel, OpenAICompatibleModel, claim

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "examples" / "module-c"


class AssessmentTests(unittest.TestCase):
    def setUp(self):
        network = patch("socket.socket.connect", side_effect=AssertionError("unexpected network"))
        network.start()
        self.addCleanup(network.stop)
        self.source = JsonContexts.load(DATA / "contexts.json", DATA / "expansions.json",
                                       passages=DATA / "source-passages.tsv")
        self.model = Mock(wraps=OfflineModel())

    def test_s3_two_stages(self):
        budget = Budget(100, 2)
        source = Mock(wraps=self.source, run_id=self.source.run_id)
        result = assess_run(source, self.model, budget)
        s3, mrag = result.evidence["items"]
        initial, final = self.model.propose.call_args_list
        self.assertEqual([f["fragment_id"] for f in initial.args[1]], ["S3-B"])
        self.assertNotIn("conflated", json.dumps(initial.args))
        self.assertEqual([f["fragment_id"] for f in final.args[1]], ["S3-B", "S3-6.1"])
        source.expand.assert_called_once_with(initial.args[0], "6.1 Model Comparison")
        self.assertEqual(len(next(iter(self.source.records()))["fragments"]), 1)
        self.assertEqual(s3["decision"], "included")
        self.assertEqual(s3["author_checks"], [])
        self.assertEqual(s3["labels"], ["baseline_comparison", "explicit_praise", "criticism"])
        snapshot = {f["fragment_id"]: f for f in result.contexts["items"][0]["fragments"]}
        anchors = [snapshot[fid] for fid in s3["fragment_ids"]]
        self.assertEqual({(f["locator"]["page"], f["locator"]["section"]) for f in anchors},
                         {(5, "4.3 Baseline Models"), (7, "6.1 Model Comparison")})
        for f in anchors:
            self.assertIn(f["quote"], f["context"])
            self.assertIn(f['fragment_id'], s3["assessment"])
        for words in ("more informative", "less noise", "occasionally conflated"):
            self.assertIn(words, s3["assessment"])
        events = [e for e in result.events["items"] if e["action"] == "expand_context"]
        self.assertEqual(len(events), 1)
        event = events[0]
        self.assertTrue(event["trigger"].strip())
        self.assertIn("6.1 Model Comparison", event["detail"])
        self.assertEqual(event["budget_remaining"], {"model_calls": 0, "requests": 100})
        self.assertEqual(result.events["items"][0]["budget_remaining"]["model_calls"], 1)
        self.assertEqual(budget, Budget(100, 0))
        self.assertEqual(mrag["decision"], "unknown")
        self.assertIn("预算", mrag["assessment"])

    def test_mrag_even_if_model_claims_completed_reuse(self):
        doc = read_document(DATA / "contexts.json")
        doc["items"] = doc["items"][1:]
        for model in (OfflineModel(), Mock()):
            if isinstance(model, Mock):
                frag = doc["items"][0]["fragments"][0]
                model.propose.return_value = {"claims": [claim(frag, label) for label in
                                              ("method_adoption", "resource_reuse", "extension")],
                                              "expand_section": None, "reason": ""}
            evidence, = assess_run(JsonContexts(doc), model, Budget(0, 1)).evidence["items"]
            self.assertEqual(evidence["decision"], "filtered")
            self.assertEqual(evidence["labels"], ["background_mention"])
            self.assertEqual(len(evidence["fragment_ids"]), 1)
            self.assertTrue(evidence["fragment_ids"][0].startswith("MRAG-F"))

    def test_model_cannot_forge_quote_locator_or_read_ahead(self):
        for field, value, error in (("quote", "not in the paper", "quote"),
                                    ("page", 7, "locator"), ("section", "6.1", "locator"),
                                    ("fragment_id", "S3-6.1", "unread"), ("label", "positive", "label")):
            with self.subTest(field=field):
                def forge(key, fragments, sections):
                    item = claim(fragments[0], "explicit_praise")
                    if field in ("page", "section"):
                        item["locator"][field] = value
                    else:
                        item[field] = value
                    return {"claims": [item], "expand_section": None, "reason": ""}
                budget = Budget(0, 1)
                run = assess_run(self.source, Mock(propose=forge), budget)
                self.assertEqual(run.evidence["items"][0]["decision"], "unknown")
                self.assertRegex(run.events["items"][0]["detail"], error)
                self.assertEqual(run.events["items"][0]["outcome"], "failed")
                self.assertEqual(budget.model_calls, 0)

    def test_corrupted_input_against_independent_pdf_passages(self):
        for field, value in (("page", 999), ("section", "6.1 Model Comparison"),
                             ("quote", "an invented quote")):
            with self.subTest(field=field), tempfile.TemporaryDirectory() as temp:
                doc = read_document(DATA / "contexts.json")
                frag = doc["items"][0]["fragments"][0]
                if field == "quote":
                    frag["quote"] = value
                    frag["context"] += " " + value
                else:
                    frag["locator"][field] = value
                path = Path(temp) / "bad.json"
                path.write_text(json.dumps(doc), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "original passage"):
                    JsonContexts.load(path, passages=DATA / "source-passages.tsv")

    def test_unlocated_statuses_cost_nothing(self):
        for status in ("citation_not_located", "parse_failed", "full_text_unavailable",
                       "not_checked_budget"):
            with self.subTest(status=status):
                doc = read_document(DATA / "contexts.json")
                doc["items"] = doc["items"][:1]
                doc["items"][0].update(status=status, fragments=[], detail="未取得可定位的原文。")
                budget = Budget(3, 2)
                result = assess_run(JsonContexts(doc), self.model, budget)
                item, = result.evidence["items"]
                self.assertEqual((item["context_status"], item["decision"]), (status, "unknown"))
                self.assertEqual(item["fragment_ids"], [])
                self.assertEqual(budget, Budget(3, 2))
                self.model.propose.assert_not_called()

    def test_budget_and_per_pair_limits_prevent_expansion(self):
        for calls, limit in ((1, 1), (2, 0)):
            with self.subTest(calls=calls):
                source = Mock(wraps=self.source, run_id=self.source.run_id)
                budget = Budget(10, calls)
                result = assess_run(source, self.model, budget, max_expansions=limit)
                s3, mrag = result.evidence["items"]
                source.expand.assert_not_called()
                self.assertEqual(s3["decision"], "unknown")
                self.assertEqual(s3["labels"], ["baseline_comparison"])
                self.assertEqual(mrag["decision"], "unknown" if calls == 1 else "filtered")
                self.assertEqual(budget, Budget(10, 0))

    def test_all_labels_through_b_and_a_contracts(self):
        examples = {
            "method_adoption": ("We adopted FASTopic as our topic model.", "included"),
            "resource_reuse": ("We reused FASTopic for evaluation.", "included"),
            "extension": ("We extended FASTopic.", "included"),
            "explicit_praise": ("FASTopic achieved outstanding accuracy.", "included"),
            "criticism": ("FASTopic failed for short documents.", "filtered"),
            "baseline_comparison": ("We compared against FASTopic.", "filtered"),
            "background_mention": ("FASTopic previously addressed this task.", "filtered"),
        }
        for label, (quote, decision) in examples.items():
            with self.subTest(label=label):
                doc = read_document(DATA / "contexts.json")
                doc["items"] = doc["items"][:1]
                item = doc["items"][0]
                frag = item["fragments"][0]
                frag.update(quote=quote, context=quote)
                frag["locator"] = {"section": "Methods", "paragraph": 1, "page": None}
                candidate = {"target_work_id": item["target_work_id"],
                             "citing_paper": {"work_id": item["citing_work_id"]}}
                works = envelope(doc["run_id"], [{"paper": {"work_id": item["target_work_id"]}}])
                candidates = envelope(doc["run_id"], [candidate])
                self.model.propose.return_value = {"claims": [claim(frag, label)],
                                                   "expand_section": None, "reason": ""}
                run = assess_run(JsonContexts(doc), self.model, Budget(1, 1),
                                 works=works, candidates=candidates)
                self.assertEqual(run.evidence["items"][0]["decision"], decision)
        with self.assertRaisesRegex(ValueError, "per candidate"):
            assess_run(self.source, self.model, Budget(0, 2), candidates=candidates)

    def test_urllib_adapter_without_network(self):
        frag = next(iter(self.source.records()))["fragments"][0]
        proposal = {"claims": [claim(frag, "baseline_comparison")], "expand_section": None,
                    "reason": ""}
        wire = {"choices": [{"message": {"content": json.dumps(proposal)}}]}
        model = OpenAICompatibleModel("https://example.invalid/v1/", "demo", "test")
        with patch.object(model._opener, "open", return_value=io.BytesIO(json.dumps(wire).encode())) as send:
            actual = model.propose(("target", "citing"), [frag], ())
        self.assertEqual(actual, proposal)
        req, = send.call_args.args
        self.assertEqual(req.full_url, "https://example.invalid/v1/chat/completions")
        self.assertEqual(req.get_header("Authorization"), "Bearer test")
        body = json.loads(req.data)
        self.assertEqual(body["model"], "demo")
        self.assertEqual(json.loads(body["messages"][1]["content"])["fragments"], [frag])

    def test_completed_use_and_future_plan_in_same_passage(self):
        doc = read_document(DATA / "contexts.json")
        doc["items"] = doc["items"][1:]
        frag = doc["items"][0]["fragments"][0]
        text = "We used AntiLeak-Bench for evaluation, but in future work we could extend AntiLeak-Bench."
        frag.update(quote="We used AntiLeak-Bench for evaluation", context=text)
        later = dict(frag, fragment_id="future", quote="extend AntiLeak-Bench")
        doc["items"][0]["fragments"].append(later)
        self.model.propose.return_value = {"claims": [claim(frag, "resource_reuse"),
                                                      claim(later, "extension")],
                                           "expand_section": None, "reason": ""}
        result = assess_run(JsonContexts(doc), self.model, Budget(0, 1))
        self.assertEqual(result.evidence["items"][0]["labels"], ["resource_reuse", "background_mention"])

    def test_failed_model_attempt_is_charged_once(self):
        self.model.propose.side_effect = TimeoutError("mock timeout")
        budget = Budget(100, 2)
        run = assess_run(self.source, self.model, budget)
        self.assertEqual([e["decision"] for e in run.evidence["items"]], ["unknown", "unknown"])
        self.assertEqual(sum(e["metrics"]["model_calls_used"] for e in run.events["items"]), 2)
        self.assertEqual(budget, Budget(100, 0))
        self.assertEqual(self.model.propose.call_count, 2)

    def test_unsegmented_section_produces_separate_qualified_anchors(self):
        original, = read_document(DATA / "expansions.json")["items"][0]["fragments"]
        self.assertEqual(original["quote"], "FASTopic’s topics")
        result = assess_run(self.source, OfflineModel(), Budget(0, 2))
        e = result.evidence["items"][0]
        snapshot = {f["fragment_id"]: f for f in result.contexts["items"][0]["fragments"]}
        self.assertEqual(snapshot[original["fragment_id"]], original)
        derived = [snapshot[i] for i in e["fragment_ids"] if snapshot[i]["locator"]["page"] == 7]
        self.assertGreaterEqual(len(derived), 3)
        for f in derived:
            self.assertEqual(f, dict(original, fragment_id=f["fragment_id"], quote=f["quote"]))
            self.assertIn(f["quote"], original["context"])
        for phrase in ("20 Newsgroups", "20 topics", "qualitatively", "less noise", "conflated"):
            self.assertIn(phrase, e["assessment"])

    def test_future_work_does_not_erase_completed_reuse_in_one_input_fragment(self):
        doc = read_document(DATA / "contexts.json")
        doc["items"] = doc["items"][1:]
        frag = doc["items"][0]["fragments"][0]
        done = "We reused AntiLeak-Bench for evaluation"
        frag.update(quote="AntiLeak-Bench", context=done + " and will further extend the benchmark.")
        frag["locator"]["section"] = "Limitations / Future Work"
        malicious = Mock()
        malicious.propose.return_value = {
            "claims": [claim(frag, "resource_reuse", done),
                       claim(frag, "extension", "extend the benchmark",
                             {"object": "AntiLeak-Bench", "metric": "扩展", "direction": "已完成扩展"})],
            "expand_section": None, "reason": ""}
        for model in (OfflineModel(), malicious):
            with self.subTest(model=type(model).__name__):
                run = assess_run(JsonContexts(doc), model, Budget(0, 1))
                item, = run.evidence["items"]
                self.assertEqual(item["decision"], "included")
                self.assertEqual(item["labels"], ["resource_reuse", "background_mention"])
                self.assertIn(done, item["assessment"])
                self.assertNotIn("已完成扩展", item["assessment"])

    def test_conditions_follow_read_text_in_separate_paragraph(self):
        pool = read_document(DATA / "expansions.json")
        evaluation, = pool["items"][0]["fragments"]
        evaluation["context"] = ("FASTopic’s topics were even more informative, and contained less "
                                 "noise, but occasionally conflated two conceptually distinct topics into one.")
        setup = dict(evaluation, fragment_id="setup", quote="inspect topics qualitatively",
                     context="We inspect topics qualitatively and focus on the models which "
                             "extract 12 topics from the Example Corpus dataset.")
        pool["items"][0]["fragments"].insert(0, setup)
        for include_setup in (True, False):
            with self.subTest(include_setup=include_setup):
                if not include_setup:
                    pool["items"][0]["fragments"].remove(setup)
                source = JsonContexts(read_document(DATA / "contexts.json"), pool)
                run = assess_run(source, OfflineModel(), Budget(0, 2))
                item = run.evidence["items"][0]
                self.assertNotIn("20 Newsgroups", item["assessment"])
                self.assertEqual("Example Corpus" in item["assessment"], include_setup)
                self.assertEqual("12 topics" in item["assessment"], include_setup)
                self.assertEqual(any(fid.startswith("setup") for fid in item["fragment_ids"]), include_setup)

    def test_d_coverage_counts_status_and_decision_without_parsing_prose(self):
        doc = read_document(DATA / "contexts.json")
        doc["items"][0].update(status="parse_failed", fragments=[], detail="PDF 解析失败")
        run = assess_run(JsonContexts(doc), self.model, Budget(0, 0))
        rows = run.evidence["items"]
        self.assertEqual(sum(r["decision"] == "unknown" for r in rows), 2)
        self.assertEqual(sum(r["context_status"] == "located" for r in rows), 1)
        for row, reason in zip(rows, ("PDF 解析失败", "预算")):
            self.assertNotIn("reason", row)
            self.assertIn(reason, row["assessment"])
            event, = [e for e in run.events["items"]
                      if "evidence.json#" + row["evidence_id"] in e["artifact_refs"]]
            self.assertIn(reason, event["trigger"])

    def test_online_fenced_response_and_qualified_s3_reassessment(self):
        def reply(req, timeout):
            body = json.loads(req.data)
            payload = json.loads(body["messages"][1]["content"])
            self.assertIn("conditions", body["messages"][0]["content"])
            frags = payload["fragments"]
            if len(frags) == 1:
                proposal = {"claims": [claim(frags[0], "baseline_comparison", frags[0]["context"])],
                            "expand_section": "6.1 Model Comparison", "reason": "查实验条件"}
            else:
                # Supply explicit experimental anchors as required by the public model prompt.
                findings = [claim(frags[0], "baseline_comparison", frags[0]["context"]),
                            claim(frags[1], "explicit_praise", "contained less noise",
                                  {"object": "FASTopic", "metric": "噪声", "direction": "较少"}),
                            claim(frags[1], "criticism", "occasionally conflated two conceptually distinct topics")]
                for finding in findings[1:]:
                    finding["conditions"] = [dict(fragment_id=frags[1]["fragment_id"],
                                                  locator=frags[1]["locator"], quote=q)
                                              for q in ("inspect topics qualitatively",
                                                        "extract 20 topics from the 20 Newsgroups dataset")]
                proposal = {"claims": findings, "expand_section": None, "reason": ""}
            content = "```json\n" + json.dumps(proposal) + "\n```"
            return io.BytesIO(json.dumps({"choices": [{"message": {"content": content}}]}).encode())
        model = OpenAICompatibleModel("https://example.invalid/v1", "demo", "test")
        budget = Budget(0, 2)
        with patch.object(model._opener, "open", side_effect=reply) as send:
            item = assess_run(self.source, model, budget).evidence["items"][0]
        self.assertEqual(send.call_count, 2)
        self.assertEqual(budget.model_calls, 0)
        for phrase in ("20 Newsgroups", "20 topics", "qualitatively", "噪声较少", "occasionally conflated"):
            self.assertIn(phrase, item["assessment"])

    def test_live_smoke_short_baseline_reaches_expansion(self):
        def reply(req, timeout):
            messages = json.loads(req.data)["messages"]
            payload = json.loads(messages[1]["content"])
            frags = payload["fragments"]
            if payload["available_sections"]:
                self.assertEqual([f["fragment_id"] for f in frags], ["S3-B"])
                self.assertEqual(payload["available_sections"], ["6.1 Model Comparison"])
                baseline = claim(frags[0], "baseline_comparison", "CombinedTM, FASTopic, and ECRTM")
                baseline["conditions"] = [{key: frags[0][key] for key in ("fragment_id", "locator", "quote")}]
                response = {"claims": [baseline], "expand_section": None, "reason": "基线"}
            else:
                self.assertEqual([f["fragment_id"] for f in frags], ["S3-B", "S3-6.1"])
                response = OfflineModel().propose((), frags, ())
            return io.BytesIO(json.dumps({"choices": [{"message": {"content": json.dumps(response)}}]}).encode())

        model = OpenAICompatibleModel("https://example.invalid/v1", "demo", "test")
        with patch.object(model._opener, "open", side_effect=reply) as send:
            run = assess_run(self.source, model, Budget(0, 2))
        self.assertEqual(send.call_count, 2)
        s3 = run.evidence["items"][0]
        self.assertEqual(s3["decision"], "included")
        self.assertEqual(set(s3["labels"]), {"baseline_comparison", "explicit_praise", "criticism"})
        self.assertIn("20 Newsgroups", s3["assessment"])
        assess, expand = run.events["items"][:2]
        self.assertEqual((assess["outcome"], expand["action"], expand["outcome"]), ("ok", "expand_context", "ok"))
        self.assertIn("6.1 Model Comparison", expand["detail"])

    def test_live_smoke_only_anchored_background_is_filtered(self):
        doc = read_document(DATA / "contexts.json")
        doc["items"] = doc["items"][1:]
        source = JsonContexts(doc)
        frag = doc["items"][0]["fragments"][0]
        for findings, labels in (([], []),
                                 ([claim(frag, "background_mention", "We could extend our dataset")],
                                  ["background_mention"])):
            with self.subTest(labels=labels):
                result = {"claims": findings, "expand_section": None, "reason": "Future plan"}
                model = Mock(propose=Mock(return_value=result))
                run = assess_run(source, model, Budget(0, 1))
                item, = run.evidence["items"]
                self.assertEqual(item["labels"], labels)
                self.assertEqual(item["decision"], "filtered" if labels else "unknown")
                self.assertEqual([e["outcome"] for e in run.events["items"]],
                                 ["ok"] if labels else ["ok", "stopped"])
                if labels:
                    self.assertTrue(item["fragment_ids"])
                else:
                    self.assertEqual(item["fragment_ids"], [])
                    self.assertIn("未提取到可溯源正文证据", item["assessment"])

    def test_live_smoke_reassessment_keeps_valid_findings_after_bad_condition_and_combined_quote(self):
        doc = read_document(DATA / "contexts.json")
        baseline = doc["items"][0]["fragments"][0]
        comparison = read_document(DATA / "expansions.json")["items"][0]["fragments"][0]
        first = claim(baseline, "baseline_comparison")
        setting = {"fragment_id": comparison["fragment_id"], "locator": comparison["locator"],
                   "quote": "we will focus on the models (among those evaluated above) which "
                            "extract 20 topics from the 20 Newsgroups dataset"}
        wrongly_qualified = dict(first, conditions=[setting],
                                 finding={"object": "FASTopic", "metric": "主题数", "direction": "20",
                                          "conditions": "将20个主题用于所有基线比较"})
        combined = claim(comparison, "explicit_praise",
                         "FASTopic’s topics were even more informative, and contained less noise, "
                         "but occasionally conflated two conceptually distinct topics into one.")
        combined["conditions"] = [setting]
        model = Mock(propose=Mock(side_effect=[
            {"claims": [first], "expand_section": "6.1 Model Comparison",
             "reason": "the lead author highly recommends this method"},
            {"claims": [wrongly_qualified, combined], "expand_section": None, "reason": ""},
            {"claims": [], "expand_section": None, "reason": ""},
        ]))
        result = assess_run(self.source, model, Budget(0, 3))
        s3, mrag = result.evidence["items"]
        self.assertEqual((s3["decision"], s3["labels"]),
                         ("included", ["baseline_comparison", "explicit_praise", "criticism"]))
        for phrase in ("20 Newsgroups", "20 topics", "qualitatively", "occasionally conflated"):
            self.assertIn(phrase, s3["assessment"])
        self.assertNotIn(wrongly_qualified["finding"]["conditions"], s3["assessment"])
        self.assertEqual((mrag["decision"], mrag["fragment_ids"]), ("unknown", []))
        expand = result.events["items"][1]
        self.assertEqual((expand["action"], expand["outcome"]), ("expand_context", "ok"))
        self.assertEqual(expand["trigger"], "读取更多正文核查引用用途。")

    def test_online_failures_are_rejected_after_one_charged_attempt(self):
        frag = next(iter(self.source.records()))["fragments"][0]
        def wire(payload):
            content = json.dumps(payload)
            return io.BytesIO(json.dumps({"choices": [{"message": {"content": content}}]}).encode())
        def proposal(c):
            return {"claims": [c], "expand_section": None, "reason": ""}
        good = claim(frag, "baseline_comparison", frag["context"])
        cases = [
            (TimeoutError("timeout"), "timeout"),
            (HTTPError("https://example.invalid", 429, "rate limited", {}, None), "HTTP 429"),
            (HTTPError("https://example.invalid", 503, "unavailable", {}, None), "HTTP 503"),
            (io.BytesIO(b'{"choices":[]}'), "message content"),
            (io.BytesIO(b'{"choices":[{"message":{"content":"not JSON"}}]}'), "JSONDecodeError"),
            (wire({"claims": []}), "proposal fields"),
            (wire(proposal({k: v for k, v in good.items() if k != "quote"})), "proposal fields"),
            (wire(proposal(dict(good, quote="invented text"))), "quote"),
            (wire(proposal(dict(good, conditions=[dict(good, quote="40 topics")]))), "quote"),
        ]
        for response, message in cases:
            with self.subTest(message=message):
                model = OpenAICompatibleModel("https://example.invalid/v1", "demo", "test")
                budget = Budget(100, 3)
                doc = read_document(DATA / "contexts.json")
                doc["items"] = doc["items"][:1]
                with patch.object(model._opener, "open", side_effect=[response]) as send:
                    run = assess_run(JsonContexts(doc), model, budget)
                self.assertEqual(run.evidence["items"][0]["decision"], "unknown")
                failed = [e for e in run.events["items"] if e["outcome"] == "failed"]
                self.assertEqual(len(failed), 1)
                self.assertRegex(failed[0]["detail"], message)
                self.assertEqual(failed[0]["metrics"]["model_calls_used"], 1)
                self.assertEqual(budget, Budget(100, 2))
                send.assert_called_once()

    def test_original_cli(self):
        for args in (["--help"], ["validate-config", "examples/survey.xiaobao-wu.json"]):
            process = subprocess.run([sys.executable, "-m", "scholar_reference_agent", *args],
                                     cwd=ROOT, capture_output=True)
            self.assertEqual(process.returncode, 0, process.stderr)
            self.assertTrue(process.stdout.strip())
