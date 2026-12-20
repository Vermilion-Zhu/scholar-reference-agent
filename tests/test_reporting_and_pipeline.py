"""组员 D（集成校验、事件合并、覆盖统计、中文 HTML 报告与端到端流水线）离线单元测试。"""

from __future__ import annotations

import csv
import json
import subprocess
import sys
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

from scholar_reference_agent.pipeline import (
    assemble_report,
    build_openalex_author_verifier,
    load_author_registry,
    run_pipeline,
    validate_run_dir,
)
from scholar_reference_agent.reporting import (
    build_fulltext_events,
    build_report_bundle,
    compute_coverage,
    export_evidence_csv,
    merge_process_events,
    render_report_html,
    validate_run_artifacts,
    write_json,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _sample_bundle(run_id: str = "d-unit-demo") -> dict:
    """构造覆盖 included/filtered/unknown、多标签、资源复用与作者核验的最小合法 v1.0 样本。"""
    target_id = "doi:10.52202/079017-2683"
    c1_id = "doi:10.18653/v1/2025.acl-long.32"
    c2_id = "arxiv:2601.00001"
    c3_id = "arxiv:2601.00002"
    c4_id = "openalex:W999999999"

    input_doc = {
        "schema_version": "1.0",
        "run_id": run_id,
        "scholar": {
            "name": "Xiaobao Wu",
            "affiliation": "上海交通大学计算机学院",
            "homepage": "https://bobxwu.github.io/",
            "profile_url": "https://www.cs.sjtu.edu.cn/jiaoshiml/wuxiaobao.html",
        },
        "scope": {
            "start_date": "2024-01-01",
            "end_date": "2026-12-05",
            "sources": ["openalex", "semantic_scholar", "arxiv"],
            "work_selection": "选取代表性一作论文。",
            "citation_selection": "按 DOI/arXiv 归并，优先开放全文。",
            "max_representative_works": 1,
            "max_candidates_per_work": 10,
            "max_full_text_checks_per_work": 3,
            "max_requests": 100,
            "max_model_calls": 30,
        },
        "focus": "主题建模方法的评价与采用",
        "seed_works": [target_id],
    }

    works = {
        "schema_version": "1.0",
        "run_id": run_id,
        "items": [
            {
                "paper": {
                    "work_id": target_id,
                    "title": "FASTopic: Pretrained Transformer is a Fast, Adaptive, Stable, and Transferable Topic Model",
                    "ids": {"doi": "10.52202/079017-2683", "arxiv": "2405.17978", "openalex": "W4415796369"},
                    "authors": [{"name": "Xiaobao Wu", "affiliations": [], "ids": {}}],
                    "publication_year": 2024,
                    "first_public_date": "2024-05-28",
                    "versions": [
                        {
                            "version_id": "V01",
                            "kind": "published",
                            "url": "https://papers.neurips.cc/example.pdf",
                            "format": "pdf",
                        }
                    ],
                    "sources": [
                        {
                            "provider": "openalex",
                            "url": "https://openalex.org/W4415796369",
                            "retrieved_at": "2026-12-10T10:00:00Z",
                        }
                    ],
                },
                "contributions": ["双重语义关系重构学习主题。"],
                "selection_reason": "代表性一作论文。",
                "identity_sources": [
                    {
                        "provider": "sjtu",
                        "url": "https://www.cs.sjtu.edu.cn/jiaoshiml/wuxiaobao.html",
                        "retrieved_at": "2026-12-10T10:00:00Z",
                    }
                ],
                "identity_reason": "核对官网名录与正式 DOI。",
            }
        ],
    }

    candidates = {
        "schema_version": "1.0",
        "run_id": run_id,
        "items": [
            {
                "target_work_id": target_id,
                "citing_paper": {
                    "work_id": c1_id,
                    "title": "S3 - Semantic Signal Separation",
                    "ids": {"doi": "10.18653/v1/2025.acl-long.32"},
                    "authors": [
                        {"name": "Jane Fellow", "affiliations": ["Example Univ"], "ids": {"orcid": "0000-0001-2345-6789"}}
                    ],
                    "publication_year": 2025,
                    "first_public_date": "2025-07-01",
                    "versions": [{"version_id": "V01", "kind": "published", "url": "https://aclanthology.org/2025.acl-long.32.pdf", "format": "pdf"}],
                    "sources": [{"provider": "openalex", "url": "https://openalex.org/W1", "retrieved_at": "2026-12-10T10:01:00Z"}],
                },
                "citation_sources": [{"provider": "openalex", "url": "https://api.openalex.org/works?filter=cites:W4415796369", "retrieved_at": "2026-12-10T10:01:00Z"}],
                "chronology": "after_target",
                "priority": 1,
                "selection_reason": "有开放 PDF 线索。",
            },
            {
                "target_work_id": target_id,
                "citing_paper": {
                    "work_id": c2_id,
                    "title": "Dataset Reuse Study for Topic Evaluation",
                    "ids": {"arxiv": "2601.00001"},
                    "authors": [{"name": "Alex Chen", "affiliations": [], "ids": {}}],
                    "publication_year": 2026,
                    "first_public_date": "2026-01-10",
                    "versions": [{"version_id": "V01", "kind": "preprint", "url": "https://arxiv.org/pdf/2601.00001", "format": "pdf"}],
                    "sources": [{"provider": "openalex", "url": "https://openalex.org/W2", "retrieved_at": "2026-12-10T10:01:00Z"}],
                },
                "citation_sources": [{"provider": "openalex", "url": "https://api.openalex.org/works?filter=cites:W4415796369", "retrieved_at": "2026-12-10T10:01:00Z"}],
                "chronology": "after_target",
                "priority": 2,
                "selection_reason": "有开放 PDF 线索。",
            },
            {
                "target_work_id": target_id,
                "citing_paper": {
                    "work_id": c3_id,
                    "title": "Background Mention Paper",
                    "ids": {"arxiv": "2601.00002"},
                    "authors": [{"name": "Bob Li", "affiliations": [], "ids": {}}],
                    "publication_year": 2026,
                    "first_public_date": "2026-02-01",
                    "versions": [{"version_id": "V01", "kind": "preprint", "url": "https://arxiv.org/pdf/2601.00002", "format": "pdf"}],
                    "sources": [{"provider": "openalex", "url": "https://openalex.org/W3", "retrieved_at": "2026-12-10T10:01:00Z"}],
                },
                "citation_sources": [{"provider": "openalex", "url": "https://api.openalex.org/works?filter=cites:W4415796369", "retrieved_at": "2026-12-10T10:01:00Z"}],
                "chronology": "after_target",
                "priority": 3,
                "selection_reason": "有开放 PDF 线索。",
            },
            {
                "target_work_id": target_id,
                "citing_paper": {
                    "work_id": c4_id,
                    "title": "Budget Skipped Paper",
                    "ids": {"openalex": "W999999999"},
                    "authors": [{"name": "Chris Wang", "affiliations": [], "ids": {}}],
                    "publication_year": 2026,
                    "first_public_date": None,
                    "versions": [],
                    "sources": [{"provider": "openalex", "url": "https://openalex.org/W999999999", "retrieved_at": "2026-12-10T10:01:00Z"}],
                },
                "citation_sources": [{"provider": "openalex", "url": "https://api.openalex.org/works?filter=cites:W4415796369", "retrieved_at": "2026-12-10T10:01:00Z"}],
                "chronology": "uncertain",
                "priority": 4,
                "selection_reason": "待补查开放全文。",
            },
        ],
    }

    contexts = {
        "schema_version": "1.0",
        "run_id": run_id,
        "items": [
            {
                "target_work_id": target_id,
                "citing_work_id": c1_id,
                "status": "located",
                "versions": [{"version_id": "V01", "kind": "published", "url": "https://aclanthology.org/2025.acl-long.32.pdf", "format": "pdf"}],
                "fragments": [
                    {
                        "fragment_id": "F001-001",
                        "version_id": "V01",
                        "quote": "FASTopic achieves high topic coherence and informative topics on 20 Newsgroups.",
                        "citation_marker": "FASTopic",
                        "matched_reference": "Wu et al. 2024. FASTopic.",
                        "locator": {"page": 7, "section": "6.1 Qualitative Analysis", "paragraph": None},
                        "context": "In our evaluation, FASTopic achieves high topic coherence and informative topics on 20 Newsgroups.",
                    }
                ],
                "detail": "定位 1 段正文。",
            },
            {
                "target_work_id": target_id,
                "citing_work_id": c2_id,
                "status": "located",
                "versions": [{"version_id": "V01", "kind": "preprint", "url": "https://arxiv.org/pdf/2601.00001", "format": "pdf"}],
                "fragments": [
                    {
                        "fragment_id": "F002-001",
                        "version_id": "V01",
                        "quote": "We reuse the preprocessed benchmark dataset released with FASTopic.",
                        "citation_marker": "FASTopic",
                        "matched_reference": "Wu et al. 2024. FASTopic.",
                        "locator": {"page": 4, "section": "4 Experiments", "paragraph": None},
                        "context": "We reuse the preprocessed benchmark dataset released with FASTopic.",
                    }
                ],
                "detail": "定位 1 段正文。",
            },
            {
                "target_work_id": target_id,
                "citing_work_id": c3_id,
                "status": "located",
                "versions": [{"version_id": "V01", "kind": "preprint", "url": "https://arxiv.org/pdf/2601.00002", "format": "pdf"}],
                "fragments": [
                    {
                        "fragment_id": "F003-001",
                        "version_id": "V01",
                        "quote": "Recent neural topic models include FASTopic (Wu et al., 2024).",
                        "citation_marker": "(Wu et al., 2024)",
                        "matched_reference": "Wu et al. 2024. FASTopic.",
                        "locator": {"page": 2, "section": "2 Related Work", "paragraph": None},
                        "context": "Recent neural topic models include FASTopic (Wu et al., 2024).",
                    }
                ],
                "detail": "定位 1 段正文。",
            },
            {
                "target_work_id": target_id,
                "citing_work_id": c4_id,
                "status": "not_checked_budget",
                "versions": [],
                "fragments": [],
                "detail": "已达到每篇代表作 3 次全文核查预算。",
            },
        ],
    }

    evidence = {
        "schema_version": "1.0",
        "run_id": run_id,
        "items": [
            {
                "evidence_id": "E001",
                "target_work_id": target_id,
                "citing_work_id": c1_id,
                "context_status": "located",
                "fragment_ids": ["F001-001"],
                "decision": "included",
                "labels": ["explicit_praise"],
                "assessment": "施引论文作者团队：明确正面评价（[F001-001] FASTopic achieves high topic coherence and informative topics on 20 Newsgroups.）。",
                "author_checks": [
                    {
                        "author_name": "Jane Fellow",
                        "author_ids": {"orcid": "0000-0001-2345-6789"},
                        "status": "verified",
                        "distinction": "ACL Fellow",
                        "sources": [
                            {
                                "provider": "acl",
                                "url": "https://www.aclweb.org/portal/content/acl-fellows",
                                "retrieved_at": "2026-12-10T10:05:00Z",
                            }
                        ],
                        "reason": "候选论文署名及共同作者 ID 与独立公开来源一致。",
                    }
                ],
            },
            {
                "evidence_id": "E002",
                "target_work_id": target_id,
                "citing_work_id": c2_id,
                "context_status": "located",
                "fragment_ids": ["F002-001"],
                "decision": "included",
                "labels": ["resource_reuse"],
                "assessment": "施引论文作者团队：复用资源（[F002-001] We reuse the preprocessed benchmark dataset released with FASTopic.）。",
                "author_checks": [],
            },
            {
                "evidence_id": "E003",
                "target_work_id": target_id,
                "citing_work_id": c3_id,
                "context_status": "located",
                "fragment_ids": ["F003-001"],
                "decision": "filtered",
                "labels": ["background_mention"],
                "assessment": "施引论文作者团队：背景提及（[F003-001] Recent neural topic models include FASTopic (Wu et al., 2024).）。",
                "author_checks": [],
            },
            {
                "evidence_id": "E004",
                "target_work_id": target_id,
                "citing_work_id": c4_id,
                "context_status": "not_checked_budget",
                "fragment_ids": [],
                "decision": "unknown",
                "labels": [],
                "assessment": "已达到每篇代表作 3 次全文核查预算。",
                "author_checks": [],
            },
        ],
    }

    search_events = [
        {
            "event_id": "A001",
            "timestamp": "2026-12-10T10:01:00Z",
            "stage": "search",
            "target_work_id": target_id,
            "citing_work_id": None,
            "action": "retrieval_finished",
            "trigger": "已确认代表作",
            "outcome": "ok",
            "detail": "取得 20 条记录，归并后 18 条，排除 2 条，输出 4 条候选。",
            "artifact_refs": [f"works.json#{target_id}", f"candidates.json#{target_id}"],
            "metrics": {"retrieved_count": 20, "unique_count": 18, "excluded_count": 2},
            "budget_remaining": {"requests": 95, "model_calls": 30},
        }
    ]
    assessment_events = [
        {
            "event_id": "C001",
            "timestamp": "2026-12-10T10:05:00Z",
            "stage": "assessment",
            "target_work_id": target_id,
            "citing_work_id": c1_id,
            "action": "expand_context",
            "trigger": "初始片段仅有基线对比，扩读评价节。",
            "outcome": "ok",
            "detail": "扩读 §6.1 并复判。模型预算 30 → 28。",
            "artifact_refs": ["contexts.json#F001-001"],
            "metrics": {"model_calls_used": 2, "requests_used": 0},
            "budget_remaining": {"requests": 95, "model_calls": 28},
        }
    ]
    return {
        "input_doc": input_doc,
        "works": works,
        "candidates": candidates,
        "contexts": contexts,
        "evidence": evidence,
        "search_events": search_events,
        "assessment_events": assessment_events,
    }


class ReportingTests(unittest.TestCase):
    def test_coverage_computation_and_bundle_validation(self):
        data = _sample_bundle()
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "d-unit-demo"
            bundle = build_report_bundle(
                input_doc=data["input_doc"],
                works=data["works"],
                candidates=data["candidates"],
                contexts=data["contexts"],
                evidence=data["evidence"],
                search_events=data["search_events"],
                assessment_events=data["assessment_events"],
                output_dir=out,
            )
            cov = bundle["coverage"]["items"][0]
            self.assertEqual(cov["retrieved_count"], 20)
            self.assertEqual(cov["unique_count"], 18)
            self.assertEqual(cov["excluded_count"], 2)
            self.assertEqual(cov["candidate_count"], 4)
            self.assertEqual(cov["full_text_attempted_count"], 3)
            self.assertEqual(cov["full_text_obtained_count"], 3)
            self.assertEqual(cov["citation_located_count"], 3)
            self.assertEqual(cov["included_count"], 2)
            self.assertEqual(cov["filtered_count"], 1)
            self.assertEqual(cov["unknown_count"], 1)
            self.assertTrue((out / "process.json").exists())
            self.assertTrue((out / "coverage.json").exists())
            self.assertTrue((out / "report.html").exists())
            self.assertTrue((out / "evidence.csv").exists())

            html_text = (out / "report.html").read_text(encoding="utf-8")
            # 检查克制表述：资源复用不混同为方法采用；知名作者署名归于论文团队
            self.assertIn("仅复用了相关数据集或资源", html_text)
            self.assertIn("不等同于个人显性评价", html_text)
            self.assertIn("本次结论严格限定于本次实际核查材料", html_text)
            self.assertIn("expand_context", html_text)
            self.assertIn("[E001]", html_text)
            self.assertIn("[E002]", html_text)

            with (out / "evidence.csv").open("r", encoding="utf-8-sig", newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 4)
            self.assertIn("Jane Fellow（ACL Fellow）", rows[0]["verified_authors"])

    def test_validation_catches_dangling_fragment_and_invalid_invariants(self):
        data = _sample_bundle()
        bad_ev = deepcopy(data["evidence"])
        bad_ev["items"][0]["fragment_ids"] = ["F999-MISSING"]
        report = validate_run_artifacts(
            input_doc=data["input_doc"],
            works=data["works"],
            candidates=data["candidates"],
            contexts=data["contexts"],
            evidence=bad_ev,
        )
        self.assertFalse(report.ok)
        self.assertTrue(any("F999-MISSING" in err for err in report.errors))

        # 非 located 却标成 included
        bad_ev2 = deepcopy(data["evidence"])
        bad_ev2["items"][3]["decision"] = "included"
        bad_ev2["items"][3]["labels"] = ["method_adoption"]
        report2 = validate_run_artifacts(
            input_doc=data["input_doc"],
            works=data["works"],
            candidates=data["candidates"],
            contexts=data["contexts"],
            evidence=bad_ev2,
        )
        self.assertFalse(report2.ok)
        self.assertTrue(any("decision 必须为 unknown" in err for err in report2.errors))

        # verified 作者缺来源
        bad_ev3 = deepcopy(data["evidence"])
        bad_ev3["items"][0]["author_checks"][0]["sources"] = []
        report3 = validate_run_artifacts(
            input_doc=data["input_doc"],
            works=data["works"],
            candidates=data["candidates"],
            contexts=data["contexts"],
            evidence=bad_ev3,
        )
        self.assertFalse(report3.ok)
        self.assertTrue(any("缺少有效公开来源" in err for err in report3.errors))

    def test_validation_catches_hallucinated_report_id_and_secret_leak(self):
        data = _sample_bundle()
        proc = merge_process_events(
            "d-unit-demo",
            search_events=data["search_events"],
            fulltext_events=build_fulltext_events(data["works"], data["contexts"], {"requests": 95, "model_calls": 30}),
            assessment_events=data["assessment_events"],
        )
        cov = compute_coverage(data["works"], data["candidates"], data["contexts"], data["evidence"], proc)
        html_text = render_report_html(
            input_doc=data["input_doc"],
            works=data["works"],
            candidates=data["candidates"],
            contexts=data["contexts"],
            evidence=data["evidence"],
            process_doc=proc,
            coverage_doc=cov,
        )
        tampered_html = html_text + "<p>伪造证据 [E999]</p>"
        report = validate_run_artifacts(
            input_doc=data["input_doc"],
            works=data["works"],
            candidates=data["candidates"],
            contexts=data["contexts"],
            evidence=data["evidence"],
            process_doc=proc,
            coverage_doc=cov,
            report_html=tampered_html,
        )
        self.assertFalse(report.ok)
        self.assertTrue(any("E999" in err for err in report.errors))

        leaked_html = html_text + "<!-- sk-supersecretkeyvalue1234567890 -->"
        report_secret = validate_run_artifacts(
            input_doc=data["input_doc"],
            works=data["works"],
            candidates=data["candidates"],
            contexts=data["contexts"],
            evidence=data["evidence"],
            process_doc=proc,
            coverage_doc=cov,
            report_html=leaked_html,
            secret_values=["sk-supersecretkeyvalue1234567890"],
        )
        self.assertFalse(report_secret.ok)
        self.assertTrue(any("密钥" in err or "凭据" in err for err in report_secret.errors))

    def test_author_registry_and_openalex_decoder(self):
        with tempfile.TemporaryDirectory() as tmp:
            reg_path = Path(tmp) / "registry.json"
            write_json(
                reg_path,
                {
                    "schema_version": "1.0",
                    "records": [
                        {
                            "name": "Jane Fellow",
                            "ids": {"orcid": "0000-0001-2345-6789"},
                            "distinction": "ACL Fellow",
                            "sources": [
                                {
                                    "provider": "acl",
                                    "url": "https://www.aclweb.org/portal/content/acl-fellows",
                                    "retrieved_at": "2026-12-10T10:00:00Z",
                                }
                            ],
                        }
                    ],
                },
            )
            lookup = load_author_registry(reg_path)
            matched = lookup({"name": "Jane Fellow", "ids": {"orcid": "0000-0001-2345-6789"}, "affiliations": []})
            self.assertEqual(len(matched), 1)
            self.assertEqual(matched[0].distinction, "ACL Fellow")
            self.assertIsNone(lookup({"name": "Unknown Person", "ids": {}, "affiliations": []}))

        oa_verifier = build_openalex_author_verifier(min_h_index=50, min_cited_by_count=20000)
        url = oa_verifier.url_for({"name": "A", "ids": {"openalex": "A12345"}, "affiliations": []})
        self.assertEqual(url, "https://api.openalex.org/authors/A12345")
        recs = oa_verifier.decode(
            {
                "id": "https://openalex.org/A12345",
                "display_name": "Prof High",
                "orcid": "https://orcid.org/0000-0002-0000-0001",
                "cited_by_count": 25000,
                "summary_stats": {"h_index": 62},
                "last_known_institutions": [{"display_name": "MIT"}],
            }
        )
        self.assertEqual(len(recs), 1)
        self.assertIn("h-index=62", recs[0].distinction)
        self.assertEqual(recs[0].ids["openalex"], "A12345")

    def test_end_to_end_offline_pipeline_and_cli_on_real_handoff_snapshots(self):
        """使用仓库真实的 A+B 双源交接快照离线跑通 C+D 完整流水线与 CLI 命令。"""
        a_dir = REPO_ROOT / "examples" / "handoff" / "a-dual-source-20261210-v1"
        b_contexts = REPO_ROOT / "examples" / "handoff" / "b-fulltext-a-dual-source-20261210-v1" / "contexts.json"
        if not a_dir.exists() or not b_contexts.exists():
            self.skipTest("缺少 A/B 交接快照")

        # 真实 B 快照中旧版截断短引在 PR#3 前采集；测试时仅在内存中向外补齐单词边界，不改动交接文件
        from scholar_reference_agent.assessment.contexts import original_quote

        raw_b = json.loads(b_contexts.read_text(encoding="utf-8-sig"))
        for item in raw_b["items"]:
            for frag in item["fragments"]:
                try:
                    original_quote(frag["quote"], frag["context"])
                except ValueError:
                    ctx = frag["context"]
                    pos = ctx.find(frag["quote"])
                    if pos != -1:
                        left, right = pos, pos + len(frag["quote"])
                        while left > 0 and ctx[left - 1].isalnum():
                            left -= 1
                        while right < len(ctx) and ctx[right].isalnum():
                            right += 1
                        frag["quote"] = ctx[left:right]
                    else:
                        frag["quote"] = ctx

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            fixed_b = tmp_dir / "contexts.fixed.json"
            write_json(fixed_b, raw_b)
            out_dir = tmp_dir / "e2e-real-handoff"

            bundle = run_pipeline(
                from_retrieval_dir=a_dir,
                reuse_contexts_path=fixed_b,
                output_dir=out_dir,
            )
            self.assertTrue(bundle["validation"].ok)
            for fname in (
                "input.json",
                "works.json",
                "candidates.json",
                "contexts.json",
                "evidence.json",
                "process.json",
                "coverage.json",
                "report.html",
                "evidence.csv",
            ):
                self.assertTrue((out_dir / fname).exists(), f"缺少产物 {fname}")

            check = validate_run_dir(out_dir)
            self.assertTrue(check.ok, check.errors)
            self.assertEqual(check.checked_counts["works"], 2)
            self.assertEqual(check.checked_counts["candidates"], 40)
            self.assertEqual(check.checked_counts["evidence"], 40)

            # 验证 CLI validate-run 与 report 离线重组装
            res_val = subprocess.run(
                [sys.executable, "-m", "scholar_reference_agent", "validate-run", str(out_dir)],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res_val.returncode, 0, res_val.stderr)

            rebuilt = tmp_dir / "rebuilt-report"
            res_rep = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "scholar_reference_agent",
                    "report",
                    "--run-dir",
                    str(out_dir),
                    "--output",
                    str(rebuilt),
                ],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res_rep.returncode, 0, res_rep.stderr)
            self.assertTrue(validate_run_dir(rebuilt).ok)

    def test_expansion_derived_fragments_and_amendments_appendix(self):
        """验证 C 扩读并派生短引（F...~1）后，D 能正确回查、合并事件并渲染独立人工修正附录。"""
        from scholar_reference_agent.assessment import Budget, assess_run
        from scholar_reference_agent.assessment.contexts import JsonContexts
        from scholar_reference_agent.assessment.models import OfflineModel

        c_dir = REPO_ROOT / "examples" / "module-c"
        if not (c_dir / "contexts.json").exists():
            self.skipTest("缺少 module-c 示例")
        source = JsonContexts.load(
            c_dir / "contexts.json",
            c_dir / "expansions.json",
            passages=c_dir / "source-passages.tsv",
        )
        run = assess_run(source, OfflineModel(), Budget(100, 10), max_expansions=1)
        run_id = run.evidence["run_id"]
        target_ids = list(dict.fromkeys(e["target_work_id"] for e in run.evidence["items"]))
        works = {
            "schema_version": "1.0",
            "run_id": run_id,
            "items": [
                {
                    "paper": {
                        "work_id": tid,
                        "title": f"Target Work {tid}",
                        "ids": {},
                        "authors": [{"name": "Xiaobao Wu", "affiliations": [], "ids": {}}],
                        "publication_year": 2024,
                        "first_public_date": "2024-05-28",
                        "versions": [],
                        "sources": [],
                    },
                    "contributions": ["核心贡献示例。"],
                    "selection_reason": "测试代表作。",
                    "identity_sources": [],
                    "identity_reason": "测试核验。",
                }
                for tid in target_ids
            ],
        }
        candidates = {
            "schema_version": "1.0",
            "run_id": run_id,
            "items": [
                {
                    "target_work_id": e["target_work_id"],
                    "citing_paper": {
                        "work_id": e["citing_work_id"],
                        "title": f"Citing {e['citing_work_id']}",
                        "ids": {},
                        "authors": [{"name": "Author Team", "affiliations": [], "ids": {}}],
                        "publication_year": 2025,
                        "first_public_date": "2025-07-01",
                        "versions": [],
                        "sources": [],
                    },
                    "citation_sources": [],
                    "chronology": "after_target",
                    "priority": idx,
                    "selection_reason": "测试候选。",
                }
                for idx, e in enumerate(run.evidence["items"], start=1)
            ],
        }
        input_doc = {
            "schema_version": "1.0",
            "run_id": run_id,
            "scholar": {"name": "Xiaobao Wu", "affiliation": "SJTU"},
            "scope": {
                "start_date": "2024-01-01",
                "end_date": "2026-12-05",
                "sources": ["openalex"],
                "work_selection": "测试",
                "citation_selection": "测试",
                "max_representative_works": 2,
                "max_candidates_per_work": 10,
                "max_full_text_checks_per_work": 5,
                "max_requests": 100,
                "max_model_calls": 10,
            },
        }
        amendments = [
            {
                "evidence_id": "E001",
                "original_decision": "included",
                "original_summary": "原始判断",
                "revised_decision": "included",
                "revised_summary": "人工补充确认适用条件",
                "reason": "复核 PDF 第 7 页 §6.1 原文。",
            }
        ]
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / run_id
            bundle = build_report_bundle(
                input_doc=input_doc,
                works=works,
                candidates=candidates,
                contexts=run.contexts,
                evidence=run.evidence,
                assessment_events=run.events["items"],
                output_dir=out,
                amendments=amendments,
            )
            self.assertTrue(bundle["validation"].ok)
            html_text = (out / "report.html").read_text(encoding="utf-8")
            self.assertIn("expand_context", html_text)
            self.assertIn("人工核查修正记录", html_text)
            self.assertIn("复核 PDF 第 7 页 §6.1 原文", html_text)
            # 确认包含 C 派生短引 ID（含 ~1）
            derived_ids = [
                fid for item in run.evidence["items"] for fid in item["fragment_ids"] if "~" in fid
            ]
            self.assertTrue(derived_ids)
            for fid in derived_ids:
                self.assertIn(fid, html_text)


if __name__ == "__main__":
    unittest.main()
