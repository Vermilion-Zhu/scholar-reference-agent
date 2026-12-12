import io
import json
import unittest
from email.message import Message
from pathlib import Path
from unittest.mock import patch
from urllib import request, response

from scholar_reference_agent.assessment import Budget, assess_run
from scholar_reference_agent.assessment.authors import IdentityRecord, RemoteAuthorVerifier, author_checks
from scholar_reference_agent.assessment.contexts import JsonContexts, envelope, read_document
from scholar_reference_agent.assessment.models import OfflineModel, OpenAICompatibleModel


class TransportTests(unittest.TestCase):
    def test_key_requires_https_before_transport(self):
        for url in ("http://remote.example/v1", "http://localhost/v1", "ftp://remote.example/v1"):
            with self.subTest(url=url), patch.object(request, "build_opener") as build:
                with self.assertRaisesRegex(ValueError, "HTTPS"):
                    OpenAICompatibleModel(url, "offline", "fictional-test-key")
                build.assert_not_called()

    def test_no_3xx_redirect_follows_or_transfers_credentials(self):
        secret = "fictional-test-key"
        origin = "https://origin.example/v1"
        for code in (300, 301, 302, 303, 304, 307, 308):
            for target in ("https://other.example/v1", "http://other.example/insecure"):
                with self.subTest(code=code, target=target):
                    sent = []

                    def transport(req):
                        sent.append((req.full_url, req.get_header("Authorization")))
                        h = Message()
                        h["Location"] = target
                        resp = response.addinfourl(io.BytesIO(), h, req.full_url, code)
                        resp.msg = "redirect"
                        return resp

                    model = OpenAICompatibleModel(origin, "offline", secret)
                    # Run the real OpenerDirector dispatch and HTTP error/redirect handlers.
                    # Only the HTTP(S) transport is replaced; even a downgrade cannot send data.
                    with patch.object(request.HTTPSHandler, "https_open", side_effect=transport), \
                            patch.object(request.HTTPHandler, "http_open", side_effect=transport):
                        with self.assertRaisesRegex(ValueError, f"HTTP {code}"):
                            model.propose(("a", "b"), [], ())
                    self.assertEqual(sent, [(origin + "/chat/completions", "Bearer " + secret)])

    def test_json_fence_with_or_without_language(self):
        expected = {"claims": [], "expand_section": None, "reason": ""}
        for tag in ("", "json", "JSON"):
            with self.subTest(tag=tag):
                content = f"```{tag}\r\n{json.dumps(expected)}\r\n```"
                body = {"choices": [{"message": {"content": content}}]}
                model = OpenAICompatibleModel("https://example.invalid/v1", "offline", "fake")
                with patch.object(model._opener, "open", return_value=io.BytesIO(json.dumps(body).encode())):
                    self.assertEqual(model.propose(("a", "b"), [], ()), expected)


class IdentityTests(unittest.TestCase):
    def setUp(self):
        self.author = {"name": "Alice Example", "ids": {"orcid": "fictional-id"}, "affiliations": []}
        self.source = {"provider": "University honours directory",
                       "url": "https://university.example/records/alice",
                       "retrieved_at": "2026-12-10T00:00:00Z"}

    def record(self, sources, *, name="Alice Example", ids=None):
        return IdentityRecord(name, self.author["ids"] if ids is None else ids,
                              "Example Fellow", sources)

    def test_three_author_statuses_and_no_unverified_distinctions(self):
        cases = [
            (self.record([self.source]), "verified"),
            (self.record([]), "unverified"),
            (self.record([dict(self.source, url="file:///tmp/claim")]), "unverified"),
            (self.record([dict(self.source, url="http://127.0.0.1/claim")]), "unverified"),
            (self.record([dict(self.source, url="https://registry.example:invalid/roster/17")]),
             "unverified"),
            (self.record([dict(self.source, url="https://invalid_.example/roster/17")]),
             "unverified"),
            (self.record([self.source], ids={}), "ambiguous"),
            (self.record([self.source], ids={"orcid": "other"}), "ambiguous"),
            (self.record([self.source], name="Different Name"), "ambiguous"),
        ]
        for rec, expected in cases:
            with self.subTest(record=rec, expected=expected):
                check, = author_checks([self.author], lambda _: [rec])
                self.assertEqual(set(check), {"author_name", "author_ids", "status", "distinction",
                                              "sources", "reason"})
                self.assertEqual(check["author_name"], self.author["name"])
                self.assertEqual(check["author_ids"], self.author["ids"])
                self.assertTrue(check["reason"])
                self.assertEqual(check["status"], expected)
                self.assertEqual(check["sources"], [self.source] if expected == "verified" else [])
                self.assertEqual(check["distinction"], "Example Fellow" if expected == "verified" else None)

    def test_missing_lookup_and_explicit_check_without_material(self):
        self.assertEqual(author_checks([], lambda _: []), [])
        self.assertEqual(author_checks([self.author], None), [])
        self.assertEqual(author_checks([self.author], lambda _: None), [])
        check, = author_checks([self.author], lambda _: [])
        self.assertEqual(check["status"], "unverified")

    def test_inconsistent_additional_ids_do_not_verify_title(self):
        records = [self.record([self.source], ids={**self.author["ids"], "s2": s2})
                   for s2 in ("author-a", "author-b")]
        check, = author_checks([self.author], lambda _: records)
        self.assertEqual(check["status"], "ambiguous")
        self.assertIsNone(check["distinction"])

    def test_shared_orcid_conflicting_openalex_overrides_candidate_match(self):
        author = dict(self.author, ids={**self.author["ids"], "openalex": "A-1"})
        records = [self.record([self.source], ids={**self.author["ids"], "openalex": openalex})
                   for openalex in ("A-1", "A-2")]
        for order in (records, records[::-1]):
            check, = author_checks([author], lambda _: order)
            self.assertEqual(check["status"], "ambiguous")
            self.assertIsNone(check["distinction"])

    def assessment_inputs(self, authors):
        path = Path(__file__).resolve().parents[1] / "examples/module-c/contexts.json"
        doc = read_document(path)
        doc["items"] = doc["items"][:1]
        context, = doc["items"]
        candidate = {"target_work_id": context["target_work_id"], "citation_sources": [],
                     "chronology": "after_target", "priority": 1, "selection_reason": "fixture",
                     "citing_paper": {"work_id": context["citing_work_id"], "authors": authors,
                                      "title": "Citing paper", "ids": {}, "publication_year": None,
                                      "first_public_date": None, "versions": [], "sources": []}}
        return JsonContexts(doc), envelope(doc["run_id"], [candidate])

    def test_assessment_uses_citing_authors_for_injected_check(self):
        source, candidates = self.assessment_inputs([self.author])
        checks = []

        def lookup(author):
            checks.append(author)
            return [self.record([self.source])]

        run = assess_run(source, OfflineModel(), Budget(0, 1), candidates=candidates, author_verifier=lookup)
        evidence, = run.evidence["items"]
        self.assertEqual(checks, [self.author])
        check, = evidence["author_checks"]
        self.assertEqual(check["status"], "verified")
        self.assertNotIn(self.author["name"], evidence["assessment"])
        event, = [e for e in run.events["items"] if e["action"] == "resolve_author"]
        self.assertEqual((event["outcome"], event["metrics"]["requests_used"]), ("ok", 0))
        self.assertEqual(event["budget_remaining"], {"requests": 0, "model_calls": 0})

    def test_remote_identity_charge_then_budget_exhaustion(self):
        second = {"name": "Bob Example", "ids": {"orcid": "second"}, "affiliations": []}
        third = {"name": "Chris Example", "ids": {"orcid": "third"}, "affiliations": []}
        source, candidates = self.assessment_inputs([self.author, second, third])
        budget = Budget(2, 1)
        replies = iter([self.author, second])
        verifier = RemoteAuthorVerifier(lambda _: "https://registry.example/roster/17",
                                        lambda p: [self.record([self.source], name=p["name"], ids=p["ids"])])

        def transport(req, timeout):
            author = next(replies)
            self.assertEqual(budget.requests, 1 if author == self.author else 0)
            self.assertEqual(req.get_method(), "GET")
            return io.BytesIO(json.dumps(author).encode())

        with patch.object(verifier._opener, "open", side_effect=transport) as send:
            run = assess_run(source, OfflineModel(), budget, candidates=candidates, author_verifier=verifier)
        self.assertEqual(send.call_count, 2)
        checks = run.evidence["items"][0]["author_checks"]
        self.assertEqual([c["status"] for c in checks], ["verified", "verified", "unverified"])
        self.assertIn("预算", checks[2]["reason"])
        events = [e for e in run.events["items"] if e["action"] == "resolve_author"]
        self.assertEqual([e["outcome"] for e in events], ["ok", "ok", "skipped"])
        self.assertEqual([e["metrics"]["requests_used"] for e in events], [1, 1, 0])
        self.assertEqual([e["budget_remaining"]["requests"] for e in events], [1, 0, 0])

    def test_remote_identity_uses_shared_https_and_redirect_boundaries(self):
        for endpoint in ("http://remote.example/roster", "https://registry.example:invalid/roster"):
            with self.subTest(endpoint=endpoint):
                verifier = RemoteAuthorVerifier(lambda _: endpoint, lambda _: [])
                budget = Budget(2, 0)
                events = []
                with patch.object(verifier._opener, "open") as send:
                    check, = author_checks([self.author], verifier, budget=budget,
                                           on_event=lambda *e: events.append(e))
                send.assert_not_called()
                self.assertEqual(check["status"], "unverified")
                self.assertEqual((events[0][1], events[0][3], budget.requests), ("failed", 0, 2))
        verifier = RemoteAuthorVerifier(lambda _: "https://registry.example/roster", lambda _: [])
        budget = Budget(2, 0)
        events = []
        def redirect(req):
            h = Message()
            h["Location"] = "https://other.example/other"
            resp = response.addinfourl(io.BytesIO(), h, req.full_url, 302)
            resp.msg = "redirect"
            return resp
        with patch.object(request.HTTPSHandler, "https_open", side_effect=redirect) as send:
            check, = author_checks([self.author], verifier, budget=budget,
                                   on_event=lambda *e: events.append(e))
        send.assert_called_once()
        self.assertEqual(check["status"], "unverified")
        self.assertIn("HTTP 302", check["reason"])
        self.assertEqual((events[0][1], events[0][3], budget.requests), ("failed", 1, 1))

    def test_verifier_failure_preserves_other_authors_and_citation_ledger(self):
        second = {"name": "Bob Example", "ids": {"orcid": "fictional-id-2"}, "affiliations": []}
        source, candidates = self.assessment_inputs([self.author, second])

        def lookup(author):
            if author["name"] == self.author["name"]:
                raise TimeoutError("lookup timed out")
            return [self.record([self.source], name=author["name"], ids=author["ids"])]

        budget = Budget(7, 1)
        run = assess_run(source, OfflineModel(), budget, candidates=candidates, author_verifier=lookup)
        evidence, = run.evidence["items"]
        failed, verified = evidence["author_checks"]
        self.assertEqual(failed["status"], "unverified")
        self.assertIn("TimeoutError", failed["reason"])
        self.assertEqual((failed["sources"], failed["distinction"]), ([], None))
        self.assertEqual((verified["author_name"], verified["status"]), ("Bob Example", "verified"))
        self.assertEqual(evidence["decision"], "filtered")
        self.assertEqual(budget, Budget(7, 0))
        self.assertEqual(sum(e["metrics"]["model_calls_used"] for e in run.events["items"]), 1)
        events = [e for e in run.events["items"] if e["action"] == "resolve_author"]
        self.assertEqual([(e["outcome"], e["metrics"]["requests_used"]) for e in events],
                         [("failed", 0), ("ok", 0)])

    def test_invalid_candidate_signatures_fail_before_model_charge(self):
        for malformed in (None, {}, [None], [{}], [dict(self.author, ids=None)]):
            with self.subTest(malformed=malformed):
                source, candidates = self.assessment_inputs(malformed)
                if malformed is None:
                    del candidates["items"][0]["citing_paper"]["authors"]
                budget = Budget(7, 1)
                with self.assertRaises(ValueError):
                    assess_run(source, OfflineModel(), budget, candidates=candidates,
                               author_verifier=lambda _: [])
                self.assertEqual(budget, Budget(7, 1))
