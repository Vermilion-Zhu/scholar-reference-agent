"""Pre-integration regressions for source quotes, reassessment and the D handoff."""

import io
import json
import os
import sys
import tempfile
import traceback
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
from urllib.error import HTTPError, URLError

from scholar_reference_agent.assessment import Budget, assess_run, read_anchor, validate_claims
from scholar_reference_agent.assessment.__main__ import main, run_cli
from scholar_reference_agent.assessment.contexts import JsonContexts, envelope, original_quote
from scholar_reference_agent.assessment.models import OpenAICompatibleModel, archived_claim, claim
from scholar_reference_agent.assessment.redaction import Redactor
from scholar_reference_agent.config import load_openai_settings


def fragment(fid, text, section="Methods", quote=None):
    return {"fragment_id": fid, "version_id": "pdf", "context": text,
            "quote": quote or text, "citation_marker": "Target", "matched_reference": "Target (2024).",
            "locator": {"section": section, "page": 5, "paragraph": None}}


def record(citing, *fragments):
    return {"target_work_id": "doi:target", "citing_work_id": citing, "detail": "",
            "status": "located", "versions": [{"version_id": "pdf", "url": "https://example.org/p.pdf",
                                               "format": "pdf", "kind": "published"}],
            "fragments": list(fragments)}


def proposal(claims, section=None):
    return {"claims": claims, "expand_section": section, "reason": "核对实验用途" if section else ""}


def wire(payload):
    return io.BytesIO(json.dumps({"choices": [{"message": {"content": json.dumps(payload)}}]}).encode())


class AuditTests(unittest.TestCase):
    def test_invalid_finding_conditions_abort_without_disclosing_values(self):
        key = "fictional'\"\\密钥é"
        f = fragment("F", "Target was accurate.")
        bad = claim(f, "explicit_praise", finding={
            "object": "Target", "metric": "准确率", "direction": "更高", "conditions": {"echo": key},
        })
        with self.assertRaises(ValueError) as error:
            validate_claims([bad], [f])
        self.assertEqual(str(error.exception), "finding.conditions: dict")

        raw = []
        model = OpenAICompatibleModel("https://example.invalid", "fixture", key, raw_responses=raw)
        source = JsonContexts(envelope("audit", [record("p", f)]))
        with patch.object(model._opener, "open", return_value=wire(proposal([bad]))):
            run = assess_run(source, model, Budget(0, 1))
        item, = run.evidence["items"]
        self.assertEqual((item["decision"], item["labels"], item["fragment_ids"]), ("unknown", [], []))
        self.assertEqual(run.events["items"][0]["outcome"], "failed")
        self.assertIn("finding.conditions: dict", run.events["items"][0]["detail"])
        self.assertIn("[REDACTED]", raw[0]["response"])
        variants = {key, repr(key), ascii(key), repr(key)[1:-1], ascii(key)[1:-1]}
        variants |= {json.dumps(s, ensure_ascii=a)[1:-1] for s in variants for a in (True, False)}
        outputs = [json.dumps(doc, ensure_ascii=False) for doc in (run.evidence, run.events, raw)]
        outputs.append("".join(traceback.format_exception(error.exception)))
        for output in outputs:
            self.assertFalse(any(s in output for s in variants), "Credential spelling leaked")

    def test_finding_types_are_checked_before_semantic_rejection(self):
        f = fragment("F", "Target was accurate.")
        good = claim(f, "explicit_praise")
        malformed = dict(good, quote="unread text")
        for value in ("free text", [], 0, False):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, f"^finding: {type(value).__name__}$"):
                validate_claims([good, dict(malformed, finding=value)], [f])
        for field in ("object", "metric", "direction", "conditions"):
            finding = {"object": "Target", "metric": "准确率", "direction": "更高", field: []}
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, rf"^finding\.{field}: list$"):
                validate_claims([good, dict(malformed, finding=finding)], [f])

    def test_numeric_citation_groups_only_support_background(self):
        for marker in ("[12, 13]", "[12, 13, 14]", "[12-14]", "[12–14]", "[12; 13]"):
            background = f"Previous studies proposed benchmarks {marker}."
            f = dict(fragment("F", background), citation_marker=marker)
            self.assertEqual(validate_claims([claim(f, "background_mention")], [f])[0].label,
                             "background_mention")
            for label, text in (
                ("explicit_praise", f"The methods {marker} were accurate."),
                ("criticism", f"The methods {marker} were costly."),
                ("extension", f"We extended {marker}."),
                ("resource_reuse", f"We reused {marker}."),
                ("method_adoption", f"We adopted {marker}."),
            ):
                f = dict(fragment("F", text), citation_marker=marker)
                with self.subTest(marker=marker, label=label), self.assertRaisesRegex(ValueError, "attributed"):
                    validate_claims([claim(f, label)], [f])

    def test_pipe_rows_cannot_supply_a_predicate(self):
        for label, text in (("explicit_praise", "Target | higher accuracy | 0.91"),
                            ("criticism", "Target | higher error | 0.91"),
                            ("baseline_comparison", "Target | baseline | 0.91"),
                            ("method_adoption", "We adopted Target | 0.91"),
                            ("resource_reuse", "We reused Target | 0.91"),
                            ("extension", "We extended Target | 0.91")):
            f = fragment("F", text)
            with self.subTest(label=label), self.assertRaisesRegex(ValueError, "attributed"):
                validate_claims([claim(f, label)], [f])

    def test_mixed_exact_and_line_hyphen_matches_are_ambiguous(self):
        text = "Both signifi-cant and significant matter."
        with self.assertRaisesRegex(ValueError, "Ambiguous quote"):
            original_quote("significant", text)
        span = original_quote("signifi-cant", text)
        self.assertEqual((span.start, span.end), (5, 17))
        self.assertEqual(text[span.start:span.end], "signifi-cant")
        self.assertEqual(span.exact_text, text[span.start:span.end])

    def test_condition_identical_to_main_quote_is_not_rendered_twice(self):
        full_quote = "Target was accurate at room temperature."
        setting_quote = "at room temperature"
        f = fragment("Q", full_quote, "Results", quote="Target was accurate")
        source = JsonContexts(envelope("audit", [record("p1", f)]))
        anchor = {"fragment_id": "Q", "locator": f["locator"]}
        for keep_setting in (False, True):
            with self.subTest(keep_setting=keep_setting):
                proposed = archived_claim(dict(claim(f, "explicit_praise", full_quote), finding="准确"))
                proposed["conditions"] = [dict(anchor, quote=full_quote.replace(" was ", "  was  "))]
                if keep_setting:
                    proposed["conditions"].append(dict(anchor, quote=setting_quote))
                model = Mock(propose=Mock(return_value=proposal([proposed])))
                run = assess_run(source, model, Budget(0, 1))
                item, = run.evidence["items"]
                self.assertEqual((item["decision"], item["labels"]), ("included", ["explicit_praise"]))
                self.assertEqual(run.events["items"][0]["outcome"], "ok")
                derived = {frag["quote"]: frag["fragment_id"] for frag in run.contexts["items"][0]["fragments"]
                           if frag["fragment_id"] in item["fragment_ids"]}
                assessment = item["assessment"]
                self.assertEqual(assessment.count(full_quote), 1)
                self.assertEqual(assessment.count(f"[{derived[full_quote]}]"), 1)
                self.assertIn("准确（", assessment)
                if keep_setting:
                    self.assertEqual(set(derived), {full_quote, setting_quote})
                    self.assertIn(f"在以下实验条件下（{setting_quote} [{derived[setting_quote]}]）", assessment)
                else:
                    self.assertEqual(set(derived), {full_quote})
                    self.assertNotIn("在以下实验条件下", assessment)

    def test_optional_conditions_without_canonical_quotes_are_skipped(self):
        f = fragment("Q", "Target was accurate at room temperature.", "Results")
        condition = {"fragment_id": "Q", "locator": f["locator"]}
        good = dict(condition, quote="at room temperature")
        source = JsonContexts(envelope("audit", [record("p1", f)]))
        for missing in ({}, {"quote": None}, {"quote": ""}, {"quote": " \t"},
                        {"verbatim_quote": "at 99 kelvin"}):
            for keep_valid in (False, True):
                with self.subTest(missing=missing, keep_valid=keep_valid):
                    proposed = claim(f, "explicit_praise", "Target was accurate",
                                     finding={"object": "Target", "metric": "准确率",
                                              "direction": "更高", "conditions": "99开尔文"})
                    proposed["conditions"] = [dict(condition, **missing)] + ([good] if keep_valid else [])
                    model = Mock(propose=Mock(return_value=proposal([proposed])))
                    run = assess_run(source, model, Budget(0, 1))
                    item, = run.evidence["items"]
                    self.assertEqual((item["decision"], item["labels"]), ("included", ["explicit_praise"]))
                    self.assertEqual(run.events["items"][0]["outcome"], "ok")
                    self.assertNotIn("99", item["assessment"])
                    self.assertEqual("在以下实验条件下（at room temperature" in item["assessment"], keep_valid)

    def test_malformed_condition_types_still_reject_and_redact(self):
        key = "fictional'\"\\clé"
        f = fragment("Q", "Target was accurate.")
        bad = (
            ({"quote": {"upstream": key}}, "Missing or invalid quote"),
            ({"quote": [key]}, "Missing or invalid quote"),
            ({"locator": key}, "locator"),
            ({"verbatim_quote": {"upstream": key}}, "Invalid field on a condition without a quote"),
        )
        records, replies = [], []
        for index, (fields, _) in enumerate(bad, 1):
            frag = dict(f, fragment_id=f"Q{index}")
            good = claim(frag, "explicit_praise")
            malformed = dict(good, conditions=[{"fragment_id": frag["fragment_id"],
                                                 "locator": frag["locator"], **fields}])
            records.append(record(f"p{index}", frag))
            replies.append(wire(proposal([good, malformed])))

        with tempfile.TemporaryDirectory() as temp:
            src, out = Path(temp) / "input.json", Path(temp) / "out"
            src.write_text(json.dumps(envelope("audit", records)), encoding="utf-8")
            argv = ["assessment", str(src), "--output", str(out), "--model-calls", str(len(bad)),
                    "--live", "--raw-responses"]
            with (patch.object(sys, "argv", argv),
                  patch.dict(os.environ, OPENAI_API_KEY=key, OPENAI_BASE_URL="https://example.invalid",
                             OPENAI_MODEL="fixture", clear=True),
                  patch("scholar_reference_agent.assessment.models.https_opener") as opener,
                  patch("sys.stdout", new_callable=io.StringIO) as stdout,
                  patch("sys.stderr", new_callable=io.StringIO) as stderr):
                opener.return_value.open.side_effect = replies
                self.assertEqual(main(), 0)
            artifacts = {p.name: p.read_text(encoding="utf-8") for p in out.iterdir()}
        evidence = json.loads(artifacts["evidence.json"])["items"]
        events = json.loads(artifacts["assessment-events.json"])["items"]
        self.assertTrue(all(item["decision"] == "unknown" and not item["labels"] for item in evidence))
        failed = [event for event in events if event["outcome"] == "failed"]
        for event, (_, diagnostic) in zip(failed, bad, strict=True):
            self.assertIn(diagnostic, event["detail"])
        quoted = (repr(key), ascii(key))
        variants = {key, *quoted, *(value[1:-1] for value in quoted)}
        variants |= {json.dumps(value, ensure_ascii=flag)[1:-1] for value in variants for flag in (True, False)}
        for text in (*artifacts.values(), stdout.getvalue(), stderr.getvalue()):
            self.assertTrue(all(value not in text for value in variants), "Credential spelling leaked")
        self.assertIn("[REDACTED]", artifacts["raw-responses.jsonl"])

    def test_claim_noise_isolated_with_zero_survivors_still_unknown(self):
        criticism = "The existing Target (Author et al., 2024) excessively focuses on marginal cases."
        f = fragment("Q", criticism + " Target 0.25 Altair 0.8.")
        good = claim(f, "criticism", criticism, {"object": "Target", "metric": "范围", "direction": "过窄",
                                                 "conditions": "未经核验的条件说明"})
        table = claim(f, "baseline_comparison", "Target 0.25 Altair 0.8.")
        bad_condition = dict(good, conditions=[{"fragment_id": "Q", "locator": f["locator"],
                                               "quote": "at 99 kelvin"}])
        source = JsonContexts(envelope("audit", [record("p1", f)]))
        for claims, expected in (([table, bad_condition, good], "filtered"),
                                 ([table, bad_condition], "unknown")):
            with self.subTest(expected=expected):
                online = OpenAICompatibleModel("https://example.invalid", "fixture", "test")
                budget = Budget(0, 1)
                with patch.object(online._opener, "open", return_value=wire(proposal(claims))):
                    run = assess_run(source, online, budget)
                item, = run.evidence["items"]
                self.assertEqual(item["decision"], expected)
                self.assertEqual(item["labels"], ["criticism"] if expected == "filtered" else [])
                self.assertNotIn("0.25", item["assessment"])
                self.assertNotIn("未经核验的条件说明", item["assessment"])
                self.assertEqual(run.events["items"][0]["outcome"], "ok" if expected == "filtered" else "failed")
                self.assertEqual(budget.model_calls, 0)

    def test_invalid_claim_contract_aborts_despite_a_valid_sibling(self):
        f = fragment("Q", "We adopted Target as our encoder.")
        good = claim(f, "method_adoption")
        source = JsonContexts(envelope("audit", [record("p1", f)]))
        for malformed, diagnostic in ((dict(good, label={"untrusted": 1}), "Invalid label type: dict"),
                                      (dict(good, locator="p.5"), "locator"),
                                      (dict(good, fragment_id="unread"), "unread fragment"),
                                      (dict(good, quote="invented text",
                                            conditions=[dict(good, fragment_id="unread")]), "unread fragment")):
            with self.subTest(diagnostic=diagnostic):
                model = Mock(propose=Mock(return_value=proposal([good, malformed])))
                result = assess_run(source, model, Budget(0, 1))
                item, = result.evidence["items"]
                self.assertEqual((item["decision"], item["labels"]), ("unknown", []))
                self.assertIn(diagnostic, result.events["items"][0]["detail"])

    def test_grouped_citation_only_supports_background_even_with_pdf_hyphen_noise(self):
        group = "(Alpha et al., 2023; TargetAuthor et al., 2024; Beta et al., 2025)"
        background = f"Prior studies proposed alternatives {group}."
        source_quote = "This approach is costly and requires signifi-cant human effort."
        f = fragment("Q", f"{background} {source_quote}", quote=background)
        f["citation_marker"] = group.replace("; ", ";\n")
        claims = [claim(f, "background_mention", background),
                  claim(f, "criticism", source_quote.replace("signifi-cant", "significant"))]
        online = OpenAICompatibleModel("https://example.invalid", "fixture", "test")
        with patch.object(online._opener, "open", return_value=wire(proposal(claims))):
            run = assess_run(JsonContexts(envelope("audit", [record("p1", f)])), online, Budget(0, 1))
        item, = run.evidence["items"]
        self.assertEqual((item["decision"], item["labels"]), ("filtered", ["background_mention"]))
        self.assertEqual(run.contexts["items"][0]["fragments"][0]["citation_marker"], group)

    def test_reflowed_pdf_quote_exports_original_hyphenation_and_offsets(self):
        for break_form in ("signifi-cant", "signifi-\n cant"):
            with self.subTest(break_form=break_form):
                exact = f"Target was accurate even with {break_form} measurement noise."
                f = fragment("Q", exact, quote="Target was accurate")
                proposed = claim(f, "explicit_praise", exact.replace(break_form, "significant"))
                model = Mock(propose=Mock(return_value=proposal([proposed])))
                run = assess_run(JsonContexts(envelope("audit", [record("p1", f)])), model, Budget(0, 1))
                item, = run.evidence["items"]
                self.assertEqual(item["decision"], "included")
                derived = run.contexts["items"][0]["fragments"][1]
                self.assertEqual(derived["quote"], exact)
                self.assertEqual(original_quote(derived["quote"], derived["context"]).exact_text, exact)
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            original_quote("significant", "Both signifi-cant and sign-ificant are present.")

    def test_cli_rejects_invalid_model_timeouts(self):
        for value, diagnostic in (("invalid", "invalid float value"), ("0", "必须为有限正数"),
                                  ("-1", "必须为有限正数"), ("nan", "必须为有限正数"),
                                  ("inf", "必须为有限正数")):
            argv = ["assessment", "input.json", "--output", "out", "--model-calls", "3",
                    "--model", "fixture", "--timeout", value]
            with (self.subTest(value=value), patch.object(sys, "argv", argv),
                  patch("sys.stderr", new_callable=io.StringIO) as stderr,
                  patch("scholar_reference_agent.assessment.__main__.OpenAICompatibleModel") as model):
                with self.assertRaises(SystemExit) as error:
                    run_cli({}, Redactor())
                self.assertEqual(error.exception.code, 2)
                self.assertIn(diagnostic, stderr.getvalue())
                model.assert_not_called()

    def test_repr_credentials_and_object_labels_are_safe_in_cli_artifacts(self):
        key = "fictional'\"\\clé"
        quoted = (repr(key), ascii(key))
        variants = (key, *quoted, *(value[1:-1] for value in quoted))
        spellings = {*variants, *(json.dumps(value, ensure_ascii=ascii_only)[1:-1]
                                 for value in variants for ascii_only in (True, False))}
        frag = fragment("Q", "Target was accurate.")
        invalid = dict(claim(frag, "explicit_praise"), label={"upstream": key})
        invalid_list = dict(invalid, label=[key])
        upstream = " | ".join(variants)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            src, out = root / "input.json", root / "out"
            src.write_text(json.dumps(envelope("audit", [record("dict", frag),
                                                         record("list", dict(frag, fragment_id="L")),
                                                         record("repr", dict(frag, fragment_id="R"))])),
                           encoding="utf-8")
            replies = [wire(proposal([invalid])), wire(proposal([dict(invalid_list, fragment_id="L")])),
                       ValueError(upstream)]
            argv = ["assessment", str(src), "--output", str(out), "--model-calls", "3", "--live", "--raw-responses"]
            with (patch.object(sys, "argv", argv),
                  patch.dict(os.environ, OPENAI_API_KEY=key, OPENAI_BASE_URL="https://example.invalid",
                             OPENAI_MODEL="fixture", clear=True),
                  patch("scholar_reference_agent.assessment.models.https_opener") as opener,
                  patch("sys.stdout", new_callable=io.StringIO) as stdout):
                opener.return_value.open.side_effect = replies
                self.assertEqual(main(), 0)
            model = OpenAICompatibleModel("https://example.invalid", "fixture", key)
            with patch.object(model._opener, "open", side_effect=ValueError(upstream)):
                with self.assertRaises(ValueError) as error:
                    model.propose(("target", "citing"), [], ())
            expected = " | ".join(["[REDACTED]"] * len(variants))
            self.assertEqual(str(error.exception), expected)
            formatted = "".join(traceback.format_exception(error.exception))
            artifacts = [(out / name).read_text(encoding="utf-8")
                         for name in ("evidence.json", "assessment-events.json", "raw-responses.jsonl")]
            for artifact in artifacts[:2]:
                for message in ("Invalid label type: dict", "Invalid label type: list", expected):
                    self.assertIn(message, artifact)
                self.assertNotIn("upstream", artifact)
            for artifact in (*artifacts, formatted, stdout.getvalue()):
                self.assertTrue(all(spelling not in artifact for spelling in spellings))

    def test_online_whole_sentence_conditions_follow_the_target_clause(self):
        f = fragment("Q", "At 12 kelvin Altair failed, and Target was accurate at room temperature.", "Results")
        proposed = claim(f, "explicit_praise")
        proposed["conditions"] = [
            {"fragment_id": "Q", "locator": f["locator"], "quote": text}
            for text in ("At 12 kelvin", "at room temperature")
        ]
        model = OpenAICompatibleModel("https://example.invalid", "fixture", "test")
        with patch.object(model._opener, "open", return_value=wire(proposal([proposed]))):
            run = assess_run(JsonContexts(envelope("audit", [record("p1", f)])), model, Budget(0, 1))
        item, = run.evidence["items"]
        self.assertEqual(item["decision"], "included")
        self.assertIn("在以下实验条件下（at room temperature", item["assessment"])
        self.assertNotIn("在以下实验条件下（At 12 kelvin", item["assessment"])
        derived = run.contexts["items"][0]["fragments"][1:]
        self.assertEqual([frag["quote"] for frag in derived], ["at room temperature"])

    def test_recovered_caveat_is_unique_in_its_source_fragment(self):
        combined = "Target was accurate, but occasionally failed."
        f = fragment("Q", combined + " Altair occasionally failed.", quote="Target was accurate")
        offered = proposal([claim(f, "explicit_praise", combined)])
        run = assess_run(JsonContexts(envelope("audit", [record("p1", f)])),
                         Mock(propose=Mock(return_value=offered)), Budget(0, 1))
        item, = run.evidence["items"]
        self.assertEqual(item["labels"], ["explicit_praise", "criticism"])
        derived = run.contexts["items"][0]["fragments"][1:]
        self.assertIn("but occasionally failed", {frag["quote"] for frag in derived})
        self.assertNotIn("occasionally failed", {frag["quote"] for frag in derived})
        for frag in derived:
            self.assertEqual(original_quote(frag["quote"], frag["context"]).exact_text, frag["quote"])

    def test_dotenv_uses_repo_root_and_preserves_process_values(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / ".env").write_text(
                '# offline test\nOPENAI_BASE_URL=https://file.invalid\n'
                'OPENAI_API_KEY="fake=key#literal"\nOPENAI_MODEL=fixture\nOTHER=ignored\n',
                encoding="utf-8-sig")
            with (patch("scholar_reference_agent.config.REPO_ROOT", root),
                  patch.dict(os.environ, OPENAI_BASE_URL="https://env.invalid", OPENAI_MODEL="", clear=True)):
                self.assertEqual(load_openai_settings(), {"OPENAI_BASE_URL": "https://env.invalid",
                                                        "OPENAI_MODEL": "", "OPENAI_API_KEY": "fake=key#literal"})
                self.assertNotIn("OPENAI_API_KEY", os.environ)

    def test_live_smoke_redacts_every_artifact_and_cli_error(self):
        key = 'fictional"key\\token/é'
        escaped = json.dumps(key)[1:-1]
        alternate = r"\u0066" + escaped[1:]
        double_escaped = json.dumps(escaped)[1:-1]
        leak = " | ".join((key, escaped, alternate, double_escaped))
        first = fragment("B", "We compared Target as a baseline.")
        extra = fragment("R", "We report results for Target.", "Results")
        last = fragment("L", "We adopted Target as our encoder.")
        replies = [wire(dict(proposal([claim(first, "baseline_comparison")], "Results"), reason=leak)),
                   HTTPError("https://example.invalid", 503, leak, {}, io.BytesIO(leak.encode())),
                   wire(proposal([dict(claim(last, "method_adoption"), label=leak)]))]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / ".env").write_text(f"OPENAI_BASE_URL=https://example.invalid\n"
                                       f"OPENAI_API_KEY='{key}'\nOPENAI_MODEL=fixture\n", encoding="utf-8")
            src, pool, out = root / "input.json", root / "extra.json", root / "out"
            doc = envelope("audit", [dict(record("p1", first), detail=leak), record("p2", last)])
            src.write_text(json.dumps(doc), encoding="utf-8")
            pool.write_text(json.dumps(envelope("audit", [record("p1", extra)])), encoding="utf-8")
            argv = ["assessment", str(src), "--expansions", str(pool), "--output", str(out),
                    "--model-calls", "3", "--live", "--raw-responses"]
            with (patch("scholar_reference_agent.config.REPO_ROOT", root), patch.dict(os.environ, clear=True),
                  patch("scholar_reference_agent.assessment.models.https_opener") as opener,
                  patch("sys.stdout", new_callable=io.StringIO) as stdout,
                  patch("sys.stderr", new_callable=io.StringIO) as stderr):
                send = opener.return_value.open
                send.side_effect = replies
                with patch.object(sys, "argv", argv):
                    self.assertEqual(main(), 0)
                with patch.object(sys, "argv", [*argv, "--bad=" + leak]):
                    with self.assertRaises(SystemExit) as usage:
                        main()
                self.assertEqual(usage.exception.code, 2)
                self.assertIn("[REDACTED]", stderr.getvalue())
                self.assertEqual(send.call_count, 3)
                for sent in send.call_args_list:
                    req, = sent.args
                    self.assertTrue(req.get_header("Authorization") == "Bearer " + key)
                    self.assertEqual(json.loads(req.data)["model"], "fixture")
                artifacts = {p.name: p.read_text(encoding="utf-8") for p in out.iterdir()}
            self.assertEqual(set(artifacts), {"evidence.json", "assessment-events.json", "contexts.json",
                                              "raw-responses.jsonl"})
            rows = [json.loads(line) for line in artifacts.pop("raw-responses.jsonl").splitlines()]
            docs = {name: json.loads(body) for name, body in artifacts.items()}
            self.assertEqual(len(rows), 3)
            self.assertEqual(rows[1]["http_status"], 503)
            self.assertEqual(rows[1]["response"], " | ".join(["[REDACTED]"] * 4))
            self.assertIn("[REDACTED]", rows[0]["response"])
            self.assertEqual(sum(e["metrics"]["model_calls_used"]
                                 for e in docs["assessment-events.json"]["items"]), 3)
            for artifact in artifacts.values():
                self.assertIn("[REDACTED]", artifact)
            for output in (*artifacts.values(), repr(rows), repr(docs), stdout.getvalue(), stderr.getvalue()):
                for spelling in (key, escaped, alternate, double_escaped):
                    self.assertTrue(spelling not in output)

    def test_transport_exception_has_only_redacted_diagnostics(self):
        key = 'fictional"key'
        escaped = json.dumps(key)[1:-1]
        model = OpenAICompatibleModel("https://example.invalid", "mock", key)
        with patch.object(model._opener, "open", side_effect=URLError(f"{key} / {escaped}")):
            with self.assertRaises(ValueError) as error:
                model.propose(("target", "citing"), [], ())
        formatted = "".join(traceback.format_exception(error.exception))
        self.assertIn("[REDACTED] / [REDACTED]", formatted)
        self.assertTrue(key not in formatted and escaped not in formatted)
        self.assertIsNone(error.exception.__context__)

    def test_model_cannot_publish_personal_endorsement(self):
        f = fragment("Q", "Target achieved outstanding accuracy.")
        assertion = archived_claim(dict(claim(f, "explicit_praise"), finding="Prof. A personally endorses Target."))
        model = Mock(propose=Mock(return_value=proposal([assertion])))
        item, = assess_run(JsonContexts(envelope("audit", [record("p", f)])),
                           model, Budget(0, 1)).evidence["items"]
        self.assertEqual(item["decision"], "included")
        self.assertIn("施引论文作者团队", item["assessment"])
        self.assertNotIn("Prof. A", item["assessment"])
        self.assertEqual(item["author_checks"], [])

    def test_extension_proposal_exports_only_the_v1_label(self):
        f = fragment("Q", "We extended Target.")
        c = dict(claim(f, "extension"), label="work_extension")
        run = assess_run(JsonContexts(envelope("audit", [record("p", f)])),
                         Mock(propose=Mock(return_value=proposal([c]))), Budget(0, 1))
        self.assertEqual(run.evidence["items"][0]["labels"], ["extension"])

    def test_nonlexical_ambiguous_and_cross_paragraph_quotes(self):
        for text, quote in (("A. B.", "."), ("We used the model.", "the"), ("x123.", "123"),
                            ("used Target, then used Target", "used Target"),
                            ("used   Target and used Target.", "used Target"),
                            ("We used\n\nTarget here.", "used Target"),
                            ("We used\n\nTarget here.", "used\n\nTarget")):
            with self.subTest(text=text, quote=quote):
                f = fragment("F", text)
                with self.assertRaises(ValueError):
                    read_anchor(claim(f, "method_adoption", quote), {"F": f})

    def test_layout_whitespace_maps_to_original_and_locator_defaults(self):
        f = fragment("F", "We used\n Target for evaluation.")
        c = claim(f, "method_adoption", "used Target")
        c["locator"] = {"section": "Methods", "page": 5}
        run = assess_run(JsonContexts(envelope("audit", [record("p", f)])),
                         Mock(propose=Mock(return_value=proposal([c]))), Budget(0, 1))
        item, = run.evidence["items"]
        self.assertEqual(item["decision"], "included")
        published = run.contexts["items"][0]["fragments"][-1]
        self.assertEqual(published["quote"], "used\n Target")
        self.assertEqual(published["locator"], f["locator"])

    def test_online_null_expansion_selects_results_over_appendix(self):
        initial = fragment("B", "We compared Target as a baseline.")
        result = fragment("R", "We adopted Target as our encoder.", "Results")
        appendix = fragment("A", "We describe Target.", "Appendix")
        src = JsonContexts(envelope("audit", [record("p", initial)]),
                           envelope("audit", [record("p", appendix, result)]))
        model = OpenAICompatibleModel("https://example.invalid", "mock", "fake")
        replies = [wire(proposal([claim(initial, "baseline_comparison")])),
                   wire(proposal([claim(initial, "baseline_comparison"), claim(result, "method_adoption")]))]
        with patch.object(model._opener, "open", side_effect=replies) as send:
            run = assess_run(src, model, Budget(4, 2))
        self.assertEqual(send.call_count, 2)
        self.assertEqual(run.evidence["items"][0]["decision"], "included")
        event, = [e for e in run.events["items"] if e["action"] == "expand_context"]
        self.assertIn("Results", event["detail"])
        self.assertTrue(event["trigger"])

    def test_longer_comparator_quote_replaces_prior_claim(self):
        first = fragment("B", "We used Target exclusively as a comparator.")
        extra = fragment("R", "We report baseline comparisons.", "Results")
        src = JsonContexts(envelope("audit", [record("p", first)]),
                           envelope("audit", [record("p", extra)]))
        replies = [proposal([claim(first, "method_adoption", "used Target")], "Results"),
                   proposal([claim(first, "baseline_comparison", "used Target exclusively as a comparator")])]
        run = assess_run(src, Mock(propose=Mock(side_effect=replies)), Budget(0, 2))
        item, = run.evidence["items"]
        self.assertEqual((item["decision"], item["labels"]), ("filtered", ["baseline_comparison"]))
        self.assertEqual(len(item["fragment_ids"]), 1)
        self.assertIn("used Target exclusively as a comparator", item["assessment"])

    def test_full_reassessment_can_withdraw_all_supported_claims(self):
        first = fragment("B", "We used Target as our encoder.")
        extra = fragment("R", "Erratum: attribution uncertain.", "Results")
        src = JsonContexts(envelope("audit", [record("p", first)]),
                           envelope("audit", [record("p", extra)]))
        model = Mock(propose=Mock(side_effect=[proposal([claim(first, "method_adoption")], "Results"),
                                               proposal([])]))
        run = assess_run(src, model, Budget(0, 2))
        item, = run.evidence["items"]
        self.assertEqual([e["outcome"] for e in run.events["items"]], ["ok", "ok", "stopped"])
        self.assertEqual((item["decision"], item["labels"], item["fragment_ids"]), ("unknown", [], []))

    def test_cli_exports_success_failed_expansion_and_following_pair(self):
        good = fragment("G", "We used Target as our encoder.")
        baseline = fragment("B", "We compared Target as a baseline.")
        extra = fragment("R", "We report results for Target.", "Results")
        last = fragment("L", "We adopted Target as our encoder.")
        provider = OpenAICompatibleModel("https://example.invalid", "mock", "fake")
        replies = [wire(proposal([claim(good, "method_adoption")])),
                   wire(proposal([claim(baseline, "baseline_comparison")])),
                   HTTPError("https://example.invalid", 503, "unavailable", {}, None),
                   wire(proposal([claim(last, "method_adoption")]))]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src, pool, out = root / "input.json", root / "extra.json", root / "out"
            src.write_text(json.dumps(envelope("audit", [record("p1", good), record("p2", baseline),
                                                        record("p3", last)])), encoding="utf-8")
            pool.write_text(json.dumps(envelope("audit", [record("p2", extra)])), encoding="utf-8")
            argv = ["assessment", str(src), "--expansions", str(pool), "--output", str(out),
                    "--model-calls", "5", "--model", "mock"]
            with (patch.object(sys, "argv", argv),
                  patch.dict(os.environ, OPENAI_API_KEY="fake", OPENAI_BASE_URL="https://example.invalid"),
                  patch("scholar_reference_agent.assessment.__main__.OpenAICompatibleModel", return_value=provider),
                  patch.object(provider._opener, "open", side_effect=replies) as send,
                  patch("sys.stdout", new_callable=io.StringIO)):
                main()
            evidence, contexts, events = [
                json.loads((out / name).read_text(encoding="utf-8"))["items"]
                for name in ("evidence.json", "contexts.json", "assessment-events.json")]
        self.assertEqual([e["decision"] for e in evidence], ["included", "unknown", "included"])
        self.assertEqual(evidence[1]["context_status"], "located")
        self.assertIn("503", evidence[1]["assessment"])
        self.assertEqual([c["citing_work_id"] for c in contexts], ["p1", "p2", "p3"])
        failed, = [e for e in events if e["outcome"] == "failed"]
        self.assertEqual((failed["action"], failed["metrics"]["model_calls_used"],
                          failed["budget_remaining"]["model_calls"]), ("expand_context", 1, 2))
        spent = sum(e["metrics"]["model_calls_used"] for e in events)
        self.assertEqual(spent, send.call_count)
        self.assertEqual(spent, 5 - events[-1]["budget_remaining"]["model_calls"])
