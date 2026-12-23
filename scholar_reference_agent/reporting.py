"""组员 D：契约校验、事件归并、覆盖统计与中文 HTML 报告生成。

负责消费输入快照、A 的 works.json/candidates.json/检索事件、B 的全文定位状态、
C 的 evidence.json/assessment-events.json/扩读后的 contexts.json 快照，完成：
1. interface-v1.0 全量主外键、唯一性、片段回查、统计分母与脱敏校验；
2. 统一归并四阶段 process.json 与全局剩余预算；
3. 按 target_work_id 口径计算 coverage.json；
4. 渲染有据可查、表述克制的中文单文件 report.html，并导出 evidence.csv。
"""

from __future__ import annotations

import csv
import html
import json
import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from .assessment.contexts import (
    STATUSES as CONTEXT_STATUSES,
    VERSION_FORMATS,
    VERSION_KINDS,
    envelope,
    normalize_locator,
    pair,
    validate_document,
)
from .assessment.models import LABELS
from .assessment.redaction import Redactor
from .config import has_text

SCHEMA_VERSION = "1.0"

OBTAINED_STATUSES = frozenset({"located", "citation_not_located", "parse_failed"})
DECISIONS = frozenset({"included", "filtered", "unknown"})
VALID_LABELS = frozenset(LABELS)
SUPPORT_LABELS = frozenset({"explicit_praise", "method_adoption", "resource_reuse", "extension"})
FILTER_LABELS = frozenset({"baseline_comparison", "background_mention", "criticism"})
CHRONOLOGY_VALUES = frozenset({"after_target", "uncertain", "before_target"})
EVENT_STAGES = frozenset({"search", "full_text", "assessment", "report"})
EVENT_OUTCOMES = frozenset({"ok", "failed", "skipped", "stopped"})
AUTHOR_STATUSES = frozenset({"verified", "unverified", "ambiguous"})
STAGE_ORDER = {"search": 0, "full_text": 1, "assessment": 2, "report": 3}

STATUS_LABELS_ZH = {
    "located": "正文已定位",
    "full_text_unavailable": "未取得全文",
    "parse_failed": "正文解析失败",
    "citation_not_located": "正文未定位引用",
    "not_checked_budget": "预算内未核查",
}

DECISION_LABELS_ZH = {
    "included": "已纳入（正向实质影响）",
    "filtered": "已过滤（非正向实质影响）",
    "unknown": "用途待确认 / 未知",
}

DECISION_SHORT_ZH = {
    "included": "已纳入",
    "filtered": "已过滤",
    "unknown": "未知",
}

LABEL_NAMES_ZH = {
    "explicit_praise": "明确正面评价",
    "method_adoption": "方法采用",
    "resource_reuse": "资源复用",
    "extension": "基于原文扩展",
    "baseline_comparison": "基线对比",
    "background_mention": "泛泛背景提及",
    "criticism": "局限 / 负向讨论",
}

CHRONOLOGY_LABELS_ZH = {
    "after_target": "晚于目标首次公开",
    "uncertain": "时间关系待确认",
    "before_target": "早于目标首次公开",
}

STAGE_LABELS_ZH = {
    "search": "学术检索 (A)",
    "full_text": "全文定位 (B)",
    "assessment": "证据决策 (C)",
    "report": "集成与报告 (D)",
}

OUTCOME_LABELS_ZH = {
    "ok": "成功",
    "failed": "失败",
    "skipped": "跳过",
    "stopped": "停止",
}

AUTHOR_STATUS_LABELS_ZH = {
    "verified": "已核验",
    "unverified": "未核验",
    "ambiguous": "存疑 / 重名待定",
}

KEY_DECISION_ACTIONS = frozenset({
    "resolve_author",
    "representatives_selected",
    "semantic_scholar_supplement",
    "fetch_alternate_version",
    "expand_context",
    "revise_filter",
    "stop",
})

EVIDENCE_REF_RE = re.compile(r"\[(E\d+)\]")
SECRET_PATTERNS = (
    re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b"),
    re.compile(r"\bBearer\s+(?!\[REDACTED\])[A-Za-z0-9._-]{16,}\b"),
)


def utc_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")


def _is_nonneg_int(value: Any) -> bool:
    return type(value) is int and value >= 0


def _is_valid_http_url(url: Any) -> bool:
    if not has_text(url):
        return False
    parsed = urlsplit(url)
    return parsed.scheme in {"http", "https"} and bool(parsed.hostname)


def _source_ref_valid(ref: Any) -> bool:
    if not isinstance(ref, dict):
        return False
    return has_text(ref.get("provider")) and _is_valid_http_url(ref.get("url")) and has_text(ref.get("retrieved_at"))


def _format_locator(locator: dict | None) -> str:
    if not isinstance(locator, dict):
        return "位置未知"
    parts: list[str] = []
    if locator.get("page") is not None:
        parts.append(f"第 {locator['page']} 页")
    if has_text(locator.get("section")):
        parts.append(f"§{locator['section']}")
    if locator.get("paragraph") is not None:
        parts.append(f"第 {locator['paragraph']} 段")
    return " · ".join(parts) if parts else "位置未知"


def _author_summary(paper: dict, limit: int = 5) -> str:
    authors = [a.get("name", "").strip() for a in (paper.get("authors") or []) if has_text(a.get("name"))]
    if not authors:
        return "作者未知"
    if len(authors) <= limit:
        return "、".join(authors)
    return "、".join(authors[:limit]) + f" 等 {len(authors)} 位作者"


def _latest_budget(events: list[dict], input_doc: dict | None = None) -> dict[str, int]:
    for event in reversed(events):
        rem = event.get("budget_remaining")
        if isinstance(rem, dict) and _is_nonneg_int(rem.get("requests")) and _is_nonneg_int(rem.get("model_calls")):
            return {"requests": rem["requests"], "model_calls": rem["model_calls"]}
    scope = (input_doc or {}).get("scope") or {}
    return {
        "requests": scope.get("max_requests", 0) if _is_nonneg_int(scope.get("max_requests")) else 0,
        "model_calls": scope.get("max_model_calls", 0) if _is_nonneg_int(scope.get("max_model_calls")) else 0,
    }


def _scan_secrets(text: str, secret_values: list[str] | None = None) -> list[str]:
    hits: list[str] = []
    for secret in secret_values or []:
        if has_text(secret) and secret in text:
            hits.append("检测到已配置密钥明文泄露")
            break
    for pattern in SECRET_PATTERNS:
        if pattern.search(text):
            hits.append(f"检测到疑似未脱敏凭据模式（{pattern.pattern}）")
    return hits


@dataclass
class ValidationReport:
    run_id: str
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    checked_counts: dict[str, int] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.errors


def build_fulltext_events(
    works: dict,
    contexts: dict,
    budget_remaining: dict[str, int],
    *,
    cache_hits: int | None = None,
) -> list[dict]:
    """当 B 仅交付 contexts.json 时，按代表作汇总生成 stage=full_text 的规范事件。"""
    validate_document(works)
    validate_document(contexts)
    by_target: dict[str, list[dict]] = {w["paper"]["work_id"]: [] for w in works["items"]}
    for item in contexts["items"]:
        by_target.setdefault(item["target_work_id"], []).append(item)

    events: list[dict] = []
    seq = 1
    for work in works["items"]:
        target_id = work["paper"]["work_id"]
        items = by_target.get(target_id, [])
        counts = Counter(item["status"] for item in items)
        attempted = sum(1 for item in items if item["status"] != "not_checked_budget")
        obtained = sum(1 for item in items if item["status"] in OBTAINED_STATUSES)
        located = counts["located"]
        fragments_total = sum(len(item.get("fragments") or []) for item in items)
        detail = (
            f"全文定位完成：候选 {len(items)} 对，尝试 {attempted} 对，取得正文 {obtained} 对，"
            f"定位引用 {located} 对（共 {fragments_total} 段原文片段），"
            f"未取得全文 {counts['full_text_unavailable']} 对，解析失败 {counts['parse_failed']} 对，"
            f"正文未定位 {counts['citation_not_located']} 对，预算外未查 {counts['not_checked_budget']} 对。"
        )
        if cache_hits is not None:
            detail += f"（本次本地缓存命中 {cache_hits} 次）"
        metrics: dict[str, Any] = {
            "candidate_count": len(items),
            "full_text_attempted_count": attempted,
            "full_text_obtained_count": obtained,
            "citation_located_count": located,
            "fragment_count": fragments_total,
            "status_counts": dict(sorted(counts.items())),
        }
        if cache_hits is not None:
            metrics["cache_hits"] = cache_hits
        events.append({
            "event_id": f"B{seq:03d}",
            "timestamp": utc_timestamp(),
            "stage": "full_text",
            "target_work_id": target_id,
            "citing_work_id": None,
            "action": "full_text_locate",
            "trigger": "读取代表作与候选施引队列",
            "outcome": "ok" if located > 0 or attempted == 0 else "failed",
            "detail": detail,
            "artifact_refs": [f"works.json#{target_id}", f"contexts.json#{target_id}"],
            "metrics": metrics,
            "budget_remaining": {
                "requests": budget_remaining["requests"],
                "model_calls": budget_remaining["model_calls"],
            },
        })
        seq += 1
        # 对正文抓取/解析失败或未定位分支补充明确事件，便于追踪技术限制
        for item in items:
            if item["status"] in {"full_text_unavailable", "parse_failed", "citation_not_located"}:
                events.append({
                    "event_id": f"B{seq:03d}",
                    "timestamp": utc_timestamp(),
                    "stage": "full_text",
                    "target_work_id": target_id,
                    "citing_work_id": item["citing_work_id"],
                    "action": "fetch_alternate_version",
                    "trigger": f"施引论文全文定位状态为 {item['status']}",
                    "outcome": "failed",
                    "detail": item.get("detail") or f"正文处理结果：{item['status']}",
                    "artifact_refs": [f"contexts.json#{target_id}|{item['citing_work_id']}"],
                    "metrics": {"versions_tried": len(item.get("versions") or [])},
                    "budget_remaining": {
                        "requests": budget_remaining["requests"],
                        "model_calls": budget_remaining["model_calls"],
                    },
                })
                seq += 1
    return events


def merge_process_events(
    run_id: str,
    *,
    search_events: list[dict] | None = None,
    fulltext_events: list[dict] | None = None,
    assessment_events: list[dict] | None = None,
    report_events: list[dict] | None = None,
) -> dict:
    """合并 A/B/C/D 四阶段结构化事件，保证 event_id 全局唯一并保留各阶段原始编号。"""
    combined: list[dict] = []
    for bucket in (search_events or [], fulltext_events or [], assessment_events or [], report_events or []):
        for raw in bucket:
            combined.append(dict(raw))

    used_ids: set[str] = set()
    normalized: list[dict] = []
    prefix_map = {"search": "A", "full_text": "B", "assessment": "C", "report": "D"}
    counters: dict[str, int] = {p: 0 for p in prefix_map.values()}

    for item in combined:
        stage = item.get("stage", "report")
        prefix = prefix_map.get(stage, "D")
        event_id = item.get("event_id")
        if not has_text(event_id) or event_id in used_ids:
            while True:
                counters[prefix] += 1
                candidate_id = f"{prefix}{counters[prefix]:03d}"
                if candidate_id not in used_ids:
                    event_id = candidate_id
                    break
        used_ids.add(event_id)
        item["event_id"] = event_id
        normalized.append(item)

    normalized.sort(key=lambda e: (STAGE_ORDER.get(e.get("stage", "report"), 99), e.get("timestamp") or "", e["event_id"]))
    return envelope(run_id, normalized)


def compute_coverage(
    works: dict,
    candidates: dict,
    contexts: dict,
    evidence: dict,
    process_doc: dict | None = None,
) -> dict:
    """严格按 interface-v1.0 口径计算每个代表作的 coverage.json 记录。"""
    works = validate_document(works)
    candidates = validate_document(candidates)
    contexts = validate_document(contexts)
    evidence = validate_document(evidence)
    run_id = works["run_id"]

    retrieval_metrics: dict[str, dict] = {}
    if process_doc is not None:
        process_doc = validate_document(process_doc)
        for event in process_doc["items"]:
            if event.get("action") == "retrieval_finished" and has_text(event.get("target_work_id")):
                metrics = event.get("metrics") or {}
                if isinstance(metrics, dict):
                    retrieval_metrics[event["target_work_id"]] = metrics

    cand_by_target: dict[str, list[dict]] = {}
    for cand in candidates["items"]:
        cand_by_target.setdefault(cand["target_work_id"], []).append(cand)

    ctx_by_target: dict[str, list[dict]] = {}
    for ctx in contexts["items"]:
        ctx_by_target.setdefault(ctx["target_work_id"], []).append(ctx)

    ev_by_target: dict[str, list[dict]] = {}
    for ev in evidence["items"]:
        ev_by_target.setdefault(ev["target_work_id"], []).append(ev)

    items: list[dict] = []
    for work in works["items"]:
        target_id = work["paper"]["work_id"]
        cands = cand_by_target.get(target_id, [])
        ctxs = ctx_by_target.get(target_id, [])
        evs = ev_by_target.get(target_id, [])

        candidate_count = len(cands)
        m = retrieval_metrics.get(target_id)
        if m is not None:
            retrieved_count = int(m.get("retrieved_count", candidate_count))
            unique_count = int(m.get("unique_count", candidate_count))
            excluded_count = int(m.get("excluded_count", 0))
        else:
            retrieved_count = candidate_count
            unique_count = candidate_count
            excluded_count = 0

        full_text_attempted = sum(1 for c in ctxs if c.get("status") != "not_checked_budget")
        full_text_obtained = sum(1 for c in ctxs if c.get("status") in OBTAINED_STATUSES)
        citation_located = sum(1 for c in ctxs if c.get("status") == "located")

        included_count = sum(1 for e in evs if e.get("decision") == "included")
        filtered_count = sum(1 for e in evs if e.get("decision") == "filtered")
        unknown_count = sum(1 for e in evs if e.get("decision") == "unknown")

        items.append({
            "target_work_id": target_id,
            "retrieved_count": retrieved_count,
            "unique_count": unique_count,
            "excluded_count": excluded_count,
            "candidate_count": candidate_count,
            "full_text_attempted_count": full_text_attempted,
            "full_text_obtained_count": full_text_obtained,
            "citation_located_count": citation_located,
            "included_count": included_count,
            "filtered_count": filtered_count,
            "unknown_count": unknown_count,
        })

    return envelope(run_id, items)


def validate_run_artifacts(
    *,
    input_doc: dict | None,
    works: dict,
    candidates: dict,
    contexts: dict,
    evidence: dict,
    process_doc: dict | None = None,
    coverage_doc: dict | None = None,
    report_html: str | None = None,
    secret_values: list[str] | None = None,
) -> ValidationReport:
    """对整次运行的所有 v1.0 产物执行主外键、ID 唯一性、短引回查、统计分母与脱敏校验。"""
    errors: list[str] = []
    warnings: list[str] = []

    named_docs: list[tuple[str, dict]] = [
        ("works.json", works),
        ("candidates.json", candidates),
        ("contexts.json", contexts),
        ("evidence.json", evidence),
    ]
    if process_doc is not None:
        named_docs.append(("process.json", process_doc))
    if coverage_doc is not None:
        named_docs.append(("coverage.json", coverage_doc))

    run_ids: dict[str, str] = {}
    for filename, doc in named_docs:
        try:
            validate_document(doc)
        except ValueError as exc:
            errors.append(f"{filename} 顶层格式无效：{exc}")
            continue
        run_ids[filename] = doc["run_id"]

    if input_doc is not None:
        if not isinstance(input_doc, dict):
            errors.append("input.json 必须是 JSON 对象")
        else:
            if input_doc.get("schema_version") != SCHEMA_VERSION:
                errors.append("input.json 缺少 schema_version=1.0")
            if has_text(input_doc.get("run_id")):
                run_ids["input.json"] = input_doc["run_id"]
            else:
                errors.append("input.json 缺少有效的 run_id")

    unique_run_ids = set(run_ids.values())
    run_id = next(iter(unique_run_ids), "unknown")
    if len(unique_run_ids) > 1:
        detail = "，".join(f"{name}={rid}" for name, rid in sorted(run_ids.items()))
        errors.append(f"运行产物 run_id 不一致：{detail}")

    if errors:
        return ValidationReport(run_id=run_id, errors=errors, warnings=warnings)

    # 1. 校验 works.json
    work_ids: set[str] = set()
    for idx, item in enumerate(works["items"]):
        paper = item.get("paper") if isinstance(item, dict) else None
        wid = paper.get("work_id") if isinstance(paper, dict) else None
        if not has_text(wid):
            errors.append(f"works.json[{idx}] 缺少有效 paper.work_id")
            continue
        if wid in work_ids:
            errors.append(f"works.json 存在重复代表作 work_id：{wid}")
        work_ids.add(wid)
        if not isinstance(item.get("contributions"), list):
            errors.append(f"works.json[{wid}] 缺少 contributions 数组")
        if not has_text(item.get("selection_reason")):
            errors.append(f"works.json[{wid}] 缺少 selection_reason")

    # 2. 校验 candidates.json
    candidate_pairs: set[tuple[str, str]] = set()
    for idx, cand in enumerate(candidates["items"]):
        if not isinstance(cand, dict):
            errors.append(f"candidates.json[{idx}] 必须是对象")
            continue
        target_id = cand.get("target_work_id")
        citing = cand.get("citing_paper")
        citing_id = citing.get("work_id") if isinstance(citing, dict) else None
        if target_id not in work_ids:
            errors.append(f"candidates.json[{idx}] target_work_id 不在 works.json 中：{target_id}")
        if not has_text(citing_id):
            errors.append(f"candidates.json[{idx}] 缺少 citing_paper.work_id")
            continue
        key = (target_id, citing_id)
        if key in candidate_pairs:
            errors.append(f"candidates.json 存在重复论文对：{key}")
        candidate_pairs.add(key)
        if cand.get("chronology") not in CHRONOLOGY_VALUES:
            errors.append(f"candidates.json[{key}] 非法 chronology：{cand.get('chronology')}")
        prio = cand.get("priority")
        if type(prio) is not int or prio < 1:
            errors.append(f"candidates.json[{key}] priority 必须是正整数")

    # 3. 校验 contexts.json（必须是 C 产出的最终快照）
    context_map: dict[tuple[str, str], dict] = {}
    all_fragment_ids: set[str] = set()
    pair_fragments: dict[tuple[str, str], dict[str, dict]] = {}
    for idx, ctx in enumerate(contexts["items"]):
        if not isinstance(ctx, dict):
            errors.append(f"contexts.json[{idx}] 必须是对象")
            continue
        key = (ctx.get("target_work_id"), ctx.get("citing_work_id"))
        if key in context_map:
            errors.append(f"contexts.json 存在重复论文对：{key}")
            continue
        context_map[key] = ctx
        status = ctx.get("status")
        if status not in CONTEXT_STATUSES:
            errors.append(f"contexts.json[{key}] 非法 status：{status}")
        versions = ctx.get("versions")
        fragments = ctx.get("fragments")
        if not isinstance(versions, list) or not isinstance(fragments, list):
            errors.append(f"contexts.json[{key}] versions/fragments 必须是数组")
            continue
        version_ids: set[str] = set()
        for v in versions:
            if not isinstance(v, dict) or not has_text(v.get("version_id")):
                errors.append(f"contexts.json[{key}] version 缺少 version_id")
                continue
            vid = v["version_id"]
            if vid in version_ids:
                errors.append(f"contexts.json[{key}] 重复 version_id：{vid}")
            version_ids.add(vid)
            if v.get("kind") not in VERSION_KINDS or v.get("format") not in VERSION_FORMATS:
                errors.append(f"contexts.json[{key}] version {vid} kind/format 非法")
            if not _is_valid_http_url(v.get("url")):
                errors.append(f"contexts.json[{key}] version {vid} 缺少合法公开 URL")

        if (status == "located") != bool(fragments):
            errors.append(f"contexts.json[{key}] status={status} 与 fragments 数量({len(fragments)})矛盾")

        fmap: dict[str, dict] = {}
        for frag in fragments:
            if not isinstance(frag, dict) or not has_text(frag.get("fragment_id")):
                errors.append(f"contexts.json[{key}] fragment 缺少 fragment_id")
                continue
            fid = frag["fragment_id"]
            if fid in all_fragment_ids:
                errors.append(f"contexts.json 全局存在重复 fragment_id：{fid}")
            all_fragment_ids.add(fid)
            fmap[fid] = frag
            if frag.get("version_id") not in version_ids:
                errors.append(f"contexts.json[{key}] fragment {fid} 引用了未知 version_id：{frag.get('version_id')}")
            for text_col in ("quote", "context", "citation_marker", "matched_reference"):
                if not has_text(frag.get(text_col)):
                    errors.append(f"contexts.json[{key}] fragment {fid} 缺少非空字段 {text_col}")
            try:
                normalize_locator(frag.get("locator"))
            except ValueError as exc:
                errors.append(f"contexts.json[{key}] fragment {fid} locator 无效：{exc}")
        pair_fragments[key] = fmap

    if set(context_map.keys()) != candidate_pairs:
        missing = candidate_pairs - set(context_map.keys())
        extra = set(context_map.keys()) - candidate_pairs
        if missing:
            errors.append(f"contexts.json 缺失 {len(missing)} 条候选论文对：{sorted(missing)[:3]}")
        if extra:
            errors.append(f"contexts.json 多出 {len(extra)} 条未知论文对：{sorted(extra)[:3]}")

    # 4. 校验 evidence.json
    evidence_ids: set[str] = set()
    included_ids: set[str] = set()
    evidence_pairs: set[tuple[str, str]] = set()
    for idx, ev in enumerate(evidence["items"]):
        if not isinstance(ev, dict):
            errors.append(f"evidence.json[{idx}] 必须是对象")
            continue
        eid = ev.get("evidence_id")
        if not has_text(eid):
            errors.append(f"evidence.json[{idx}] 缺少 evidence_id")
            continue
        if eid in evidence_ids:
            errors.append(f"evidence.json 存在重复 evidence_id：{eid}")
        evidence_ids.add(eid)

        key = (ev.get("target_work_id"), ev.get("citing_work_id"))
        if key in evidence_pairs:
            errors.append(f"evidence.json 存在重复论文对：{key}")
        evidence_pairs.add(key)

        ctx = context_map.get(key)
        ctx_status = ev.get("context_status")
        if ctx is not None and ctx_status != ctx.get("status"):
            errors.append(
                f"evidence.json[{eid}] context_status={ctx_status} 与 contexts.json status={ctx.get('status')} 不一致"
            )

        decision = ev.get("decision")
        if decision not in DECISIONS:
            errors.append(f"evidence.json[{eid}] 非法 decision：{decision}")
        if decision == "included":
            included_ids.add(eid)

        fids = ev.get("fragment_ids")
        if not isinstance(fids, list) or len(fids) != len(set(fids)):
            errors.append(f"evidence.json[{eid}] fragment_ids 必须为无重复数组")
            fids = []
        valid_pair_fids = pair_fragments.get(key, {})
        for fid in fids:
            if fid not in valid_pair_fids:
                errors.append(f"evidence.json[{eid}] 无法在 contexts.json 同论文对中回查 fragment_id：{fid}")

        if ctx_status != "located" and decision != "unknown":
            errors.append(f"evidence.json[{eid}] context_status={ctx_status} 时 decision 必须为 unknown，实际为 {decision}")
        if decision in {"included", "filtered"} and not fids:
            errors.append(f"evidence.json[{eid}] decision={decision} 必须至少引用一段正文 fragment_id")

        labels = ev.get("labels")
        if not isinstance(labels, list) or len(labels) != len(set(labels)):
            errors.append(f"evidence.json[{eid}] labels 必须为无重复数组")
            labels = []
        bad_labels = [lbl for lbl in labels if lbl not in VALID_LABELS]
        if bad_labels:
            errors.append(f"evidence.json[{eid}] 包含非法标签：{bad_labels}")
        if decision == "included" and not SUPPORT_LABELS.intersection(labels):
            errors.append(f"evidence.json[{eid}] decision=included 至少需具备一项正向支持标签")

        if not isinstance(ev.get("assessment"), str):
            errors.append(f"evidence.json[{eid}] assessment 必须是字符串")

        checks = ev.get("author_checks")
        if not isinstance(checks, list):
            errors.append(f"evidence.json[{eid}] author_checks 必须是数组")
        else:
            for ac in checks:
                if not isinstance(ac, dict) or not has_text(ac.get("author_name")):
                    errors.append(f"evidence.json[{eid}] author_check 缺少 author_name")
                    continue
                if ac.get("status") not in AUTHOR_STATUSES:
                    errors.append(f"evidence.json[{eid}] author_check 状态非法：{ac.get('status')}")
                sources = ac.get("sources")
                if not isinstance(sources, list):
                    errors.append(f"evidence.json[{eid}] author_check.sources 必须是数组")
                elif ac.get("status") == "verified" and not any(_source_ref_valid(s) for s in sources):
                    errors.append(f"evidence.json[{eid}] 已核验作者 {ac['author_name']} 缺少有效公开来源")

    if evidence_pairs != candidate_pairs:
        missing = candidate_pairs - evidence_pairs
        extra = evidence_pairs - candidate_pairs
        if missing:
            errors.append(f"evidence.json 缺失 {len(missing)} 条候选论文对：{sorted(missing)[:3]}")
        if extra:
            errors.append(f"evidence.json 多出 {len(extra)} 条未知论文对：{sorted(extra)[:3]}")

    # 5. 校验 process.json
    if process_doc is not None:
        event_ids: set[str] = set()
        for idx, ev_item in enumerate(process_doc["items"]):
            if not isinstance(ev_item, dict):
                errors.append(f"process.json[{idx}] 必须是对象")
                continue
            ev_id = ev_item.get("event_id")
            if not has_text(ev_id):
                errors.append(f"process.json[{idx}] 缺少 event_id")
            elif ev_id in event_ids:
                errors.append(f"process.json 存在重复 event_id：{ev_id}")
            else:
                event_ids.add(ev_id)
            if ev_item.get("stage") not in EVENT_STAGES:
                errors.append(f"process.json[{ev_id}] 非法 stage：{ev_item.get('stage')}")
            if ev_item.get("outcome") not in EVENT_OUTCOMES:
                errors.append(f"process.json[{ev_id}] 非法 outcome：{ev_item.get('outcome')}")
            rem = ev_item.get("budget_remaining")
            if (
                not isinstance(rem, dict)
                or not _is_nonneg_int(rem.get("requests"))
                or not _is_nonneg_int(rem.get("model_calls"))
            ):
                errors.append(f"process.json[{ev_id}] budget_remaining 必须包含非负整数 requests 和 model_calls")
            refs = ev_item.get("artifact_refs")
            if not isinstance(refs, list):
                errors.append(f"process.json[{ev_id}] artifact_refs 必须是数组")
            else:
                for ref in refs:
                    if isinstance(ref, str) and ref.startswith("evidence.json#"):
                        ref_eid = ref.split("#", 1)[1]
                        if ref_eid not in evidence_ids:
                            errors.append(f"process.json[{ev_id}] 引用了不存在的证据编号：{ref}")
                    elif isinstance(ref, str) and ref.startswith("contexts.json#F"):
                        ref_fid = ref.split("#", 1)[1]
                        if ref_fid not in all_fragment_ids:
                            errors.append(f"process.json[{ev_id}] 引用了不存在的片段编号：{ref}")

    # 6. 校验 coverage.json
    if coverage_doc is not None:
        expected_cov = compute_coverage(works, candidates, contexts, evidence, process_doc)
        actual_by_target = {item.get("target_work_id"): item for item in coverage_doc["items"] if isinstance(item, dict)}
        if len(actual_by_target) != len(coverage_doc["items"]):
            errors.append("coverage.json 存在重复或缺失 target_work_id")
        expected_by_target = {item["target_work_id"]: item for item in expected_cov["items"]}
        if set(actual_by_target.keys()) != set(expected_by_target.keys()):
            errors.append("coverage.json 的 target_work_id 集合与 works.json 不一致")
        for tid, exp in expected_by_target.items():
            act = actual_by_target.get(tid)
            if act is None:
                continue
            for field_name, exp_val in exp.items():
                if field_name == "target_work_id":
                    continue
                act_val = act.get(field_name)
                if not _is_nonneg_int(act_val):
                    errors.append(f"coverage.json[{tid}].{field_name} 必须为非负整数")
                elif act_val != exp_val:
                    errors.append(
                        f"coverage.json[{tid}].{field_name} 统计不一致：文件为 {act_val}，按口径重算为 {exp_val}"
                    )
            total_decisions = (
                (act.get("included_count") or 0)
                + (act.get("filtered_count") or 0)
                + (act.get("unknown_count") or 0)
            )
            if total_decisions != act.get("candidate_count"):
                errors.append(f"coverage.json[{tid}] 判定三项之和({total_decisions})不等于 candidate_count")

    # 7. 校验 report.html 中的证据编号可回查
    if report_html is not None:
        cited_in_report = set(EVIDENCE_REF_RE.findall(report_html))
        dangling = sorted(cited_in_report - evidence_ids)
        if dangling:
            errors.append(f"report.html 引用了不存在的证据编号：{dangling}")
        missing_included = sorted(included_ids - cited_in_report)
        if missing_included:
            errors.append(f"report.html 遗漏了已纳入的正向证据编号：{missing_included}")

    # 8. 全产物密钥泄露扫描
    serialized_parts = [json.dumps(doc, ensure_ascii=False) for _, doc in named_docs]
    if input_doc is not None:
        serialized_parts.append(json.dumps(input_doc, ensure_ascii=False))
    if report_html is not None:
        serialized_parts.append(report_html)
    for hit in _scan_secrets("\n".join(serialized_parts), secret_values):
        errors.append(hit)

    return ValidationReport(
        run_id=run_id,
        errors=errors,
        warnings=warnings,
        checked_counts={
            "works": len(work_ids),
            "candidates": len(candidate_pairs),
            "contexts": len(context_map),
            "fragments": len(all_fragment_ids),
            "evidence": len(evidence_ids),
            "events": len(process_doc["items"]) if process_doc is not None else 0,
        },
    )


def export_evidence_csv(
    works: dict,
    candidates: dict,
    contexts: dict,
    evidence: dict,
    out_path: Path,
) -> Path:
    """导出带 UTF-8 BOM 的 CSV 证据表，便于 Excel 直接审阅与附录整理。"""
    work_titles = {w["paper"]["work_id"]: w["paper"].get("title", "") for w in works["items"]}
    cand_map = {(c["target_work_id"], c["citing_paper"]["work_id"]): c for c in candidates["items"]}
    ctx_map = {pair(c): c for c in contexts["items"]}

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "evidence_id",
        "target_work_id",
        "target_title",
        "citing_work_id",
        "citing_title",
        "citing_year",
        "chronology",
        "context_status",
        "decision",
        "labels",
        "labels_zh",
        "assessment",
        "verified_authors",
        "fragment_count",
        "quotes",
        "locators",
        "version_urls",
    ]
    with out_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for ev in evidence["items"]:
            key = pair(ev)
            cand = cand_map.get(key, {})
            citing_paper = cand.get("citing_paper") or {}
            ctx = ctx_map.get(key, {})
            fmap = {f["fragment_id"]: f for f in ctx.get("fragments") or []}
            vmap = {v["version_id"]: v for v in ctx.get("versions") or []}
            linked_frags = [fmap[fid] for fid in ev.get("fragment_ids") or [] if fid in fmap]

            verified_authors = [
                f"{ac['author_name']}（{ac['distinction']}）" if has_text(ac.get("distinction")) else ac["author_name"]
                for ac in ev.get("author_checks") or []
                if ac.get("status") == "verified"
            ]
            writer.writerow({
                "evidence_id": ev["evidence_id"],
                "target_work_id": ev["target_work_id"],
                "target_title": work_titles.get(ev["target_work_id"], ""),
                "citing_work_id": ev["citing_work_id"],
                "citing_title": citing_paper.get("title", ""),
                "citing_year": citing_paper.get("publication_year") or "",
                "chronology": cand.get("chronology", ""),
                "context_status": ev["context_status"],
                "decision": ev["decision"],
                "labels": ";".join(ev.get("labels") or []),
                "labels_zh": "、".join(LABEL_NAMES_ZH.get(lbl, lbl) for lbl in ev.get("labels") or []),
                "assessment": ev.get("assessment", ""),
                "verified_authors": "；".join(verified_authors),
                "fragment_count": len(linked_frags),
                "quotes": " || ".join(f"[{f['fragment_id']}] {f['quote']}" for f in linked_frags),
                "locators": " || ".join(f"[{f['fragment_id']}] {_format_locator(f.get('locator'))}" for f in linked_frags),
                "version_urls": " ; ".join(
                    dict.fromkeys(vmap[f["version_id"]]["url"] for f in linked_frags if f["version_id"] in vmap)
                ),
            })
    return out_path


def _e(value: Any) -> str:
    return html.escape("" if value is None else str(value), quote=True)


def _ev_link(evidence_id: str) -> str:
    safe = _e(evidence_id)
    return f'<a class="ev-ref" href="#evidence-{safe}" data-evidence-id="{safe}">[{safe}]</a>'


def _ev_links(ids: list[str]) -> str:
    if not ids:
        return ""
    return " ".join(_ev_link(eid) for eid in ids)


def _build_work_summary_html(
    work: dict,
    evs: list[dict],
    cov: dict,
) -> str:
    """按作业第 3 页示例的克制写法，生成单篇代表作的影响力综述段落。"""
    title = work["paper"].get("title") or work["paper"]["work_id"]
    included = [e for e in evs if e["decision"] == "included"]
    filtered = [e for e in evs if e["decision"] == "filtered"]
    unknown = [e for e in evs if e["decision"] == "unknown"]

    paragraphs: list[str] = []

    if included:
        praise_ids = [e["evidence_id"] for e in included if "explicit_praise" in e["labels"]]
        adopt_ids = [e["evidence_id"] for e in included if "method_adoption" in e["labels"]]
        ext_ids = [e["evidence_id"] for e in included if "extension" in e["labels"]]
        # 严格区分“仅资源复用”与“方法采用”
        resource_only_ids = [
            e["evidence_id"]
            for e in included
            if "resource_reuse" in e["labels"] and "method_adoption" not in e["labels"] and "extension" not in e["labels"]
        ]
        resource_with_method_ids = [
            e["evidence_id"]
            for e in included
            if "resource_reuse" in e["labels"] and ("method_adoption" in e["labels"] or "extension" in e["labels"])
        ]

        clauses: list[str] = []
        if praise_ids:
            clauses.append(f"{len(praise_ids)} 篇在正文中给出明确正面评价（{_ev_links(praise_ids)}）")
        if adopt_ids:
            clauses.append(f"{len(adopt_ids)} 篇直接采用原方法（{_ev_links(adopt_ids)}）")
        if ext_ids:
            clauses.append(f"{len(ext_ids)} 篇在原文基础上完成后续扩展（{_ev_links(ext_ids)}）")
        if resource_with_method_ids:
            clauses.append(f"{len(resource_with_method_ids)} 篇同时复用相关资源或评测基准（{_ev_links(resource_with_method_ids)}）")

        lead = (
            f"在本次已核查的 {cov['candidate_count']} 篇候选施引论文中（完成正文定位 {cov['citation_located_count']} 篇），"
            f"共确认 <strong>{len(included)} 篇</strong>论文对提供了正向实质影响力证据："
        )
        if clauses:
            lead += "；".join(clauses) + "。"
        else:
            lead += f"详见证据条目 {_ev_links([e['evidence_id'] for e in included])}。"
        if resource_only_ids:
            lead += (
                f"此外，有 {len(resource_only_ids)} 篇论文仅复用了相关数据集或资源，"
                f"正文中未见直接采用原方法本身的证据，按规范单独列示为资源复用（{_ev_links(resource_only_ids)}）。"
            )

        notable_parts: list[str] = []
        for ev in included:
            verified = [ac for ac in ev.get("author_checks") or [] if ac.get("status") == "verified" and has_text(ac.get("distinction"))]
            if verified:
                names = "、".join(f"{_e(ac['author_name'])}（{_e(ac['distinction'])}）" for ac in verified)
                notable_parts.append(f"{names} 参与署名的研究团队（{_ev_link(ev['evidence_id'])}）")
        if notable_parts:
            lead += (
                "已核验的高影响力学者署名线索包括："
                + "；".join(notable_parts)
                + "（注：学者作为合作者署名表示参与该论文，具体引用判断均归属于对应施引论文团队，不等同于个人显性评价）。"
            )
        paragraphs.append(f"<p>{lead}</p>")
    else:
        paragraphs.append(
            f"<p>在本次已核查的 {cov['candidate_count']} 篇候选施引论文中（完成正文定位 {cov['citation_located_count']} 篇），"
            f"暂未在已读正文中确认符合纳入标准的高价值正向实质影响力证据（《{_e(title)}》）。"
            "未发现不代表在未核查文献或更广范围内不存在正向影响。</p>"
        )

    # 过滤与未知说明（严格区分已读过滤 vs 缺全文/预算未查）
    tail_parts: list[str] = []
    if filtered:
        f_counts = Counter(lbl for e in filtered for lbl in e["labels"])
        f_desc = "、".join(
            f"{LABEL_NAMES_ZH.get(k, k)} {v} 次"
            for k, v in f_counts.most_common()
            if k in FILTER_LABELS
        )
        f_ids = [e["evidence_id"] for e in filtered]
        detail_note = f"（涉及标签：{f_desc}）" if f_desc else ""
        tail_parts.append(
            f"其余已定位正文的文献中，<strong>{len(filtered)} 篇</strong>属于基线对比、泛泛背景提及或局限性讨论，"
            f"已按规则过滤未计入正向影响力证据{detail_note}（{_ev_links(f_ids)}）"
        )

    if unknown:
        by_status = Counter(e["context_status"] for e in unknown)
        u_reasons: list[str] = []
        for st in ("located", "citation_not_located", "full_text_unavailable", "parse_failed", "not_checked_budget"):
            cnt = by_status.get(st, 0)
            if not cnt:
                continue
            if st == "located":
                u_reasons.append(f"{cnt} 篇已定位正文但因证据不足、模型限制或预算上限暂保留未知")
            elif st == "citation_not_located":
                u_reasons.append(f"{cnt} 篇已读正文但未能核对到目标引用位置")
            elif st == "full_text_unavailable":
                u_reasons.append(f"{cnt} 篇未能取得公开全文")
            elif st == "parse_failed":
                u_reasons.append(f"{cnt} 篇已下载但正文解析失败")
            elif st == "not_checked_budget":
                u_reasons.append(f"{cnt} 篇超出单篇全文核查预算尚未检查")
        tail_parts.append(
            f"另有 <strong>{len(unknown)} 篇</strong>引用用途未确认，未纳入正向统计（" + "；".join(u_reasons) + "）"
        )

    if tail_parts:
        paragraphs.append(
            "<p>" + "；".join(tail_parts) + "。<strong>本次结论严格限定于本次实际核查材料。</strong></p>"
        )
    else:
        paragraphs.append("<p><strong>本次结论严格限定于本次实际核查材料。</strong></p>")

    return "\n".join(paragraphs)


def render_report_html(
    *,
    input_doc: dict,
    works: dict,
    candidates: dict,
    contexts: dict,
    evidence: dict,
    process_doc: dict,
    coverage_doc: dict,
    amendments: list[dict] | None = None,
) -> str:
    """渲染单文件自包含、可回查、克制表述的中文 HTML 学术影响力调研报告。"""
    run_id = works["run_id"]
    scholar = input_doc.get("scholar") or {}
    scope = input_doc.get("scope") or {}
    focus = input_doc.get("focus") or ""

    cand_map = {(c["target_work_id"], c["citing_paper"]["work_id"]): c for c in candidates["items"]}
    ctx_map = {pair(c): c for c in contexts["items"]}
    cov_map = {c["target_work_id"]: c for c in coverage_doc["items"]}
    work_map = {w["paper"]["work_id"]: w for w in works["items"]}

    ev_by_target: dict[str, list[dict]] = {w["paper"]["work_id"]: [] for w in works["items"]}
    for ev in evidence["items"]:
        ev_by_target.setdefault(ev["target_work_id"], []).append(ev)

    # 全局预算与汇总指标
    max_req = scope.get("max_requests", 0)
    max_calls = scope.get("max_model_calls", 0)
    final_budget = _latest_budget(process_doc["items"], input_doc)
    req_used = max(0, max_req - final_budget["requests"]) if max_req else 0
    calls_used = sum(
        int((e.get("metrics") or {}).get("model_calls_used", 0))
        for e in process_doc["items"]
        if isinstance(e.get("metrics"), dict)
    )
    if calls_used == 0 and max_calls:
        calls_used = max(0, max_calls - final_budget["model_calls"])

    totals = {
        key: sum(item[key] for item in coverage_doc["items"])
        for key in (
            "retrieved_count",
            "unique_count",
            "excluded_count",
            "candidate_count",
            "full_text_attempted_count",
            "full_text_obtained_count",
            "citation_located_count",
            "included_count",
            "filtered_count",
            "unknown_count",
        )
    }

    # 汇总引用者身份核验记录
    all_author_checks: list[tuple[str, str, dict]] = []
    for ev in evidence["items"]:
        for ac in ev.get("author_checks") or []:
            all_author_checks.append((ev["evidence_id"], ev["target_work_id"], ac))

    # 汇总关键智能体决策事件
    key_events = [e for e in process_doc["items"] if e.get("action") in KEY_DECISION_ACTIONS or e.get("outcome") == "failed"]

    # 构造覆盖统计表行
    cov_rows: list[str] = []
    for work in works["items"]:
        wid = work["paper"]["work_id"]
        c = cov_map[wid]
        short_title = (work["paper"].get("title") or wid).split(":", 1)[0]
        cov_rows.append(
            f"<tr>"
            f"<td><a href='#work-{_e(wid)}'><strong>{_e(short_title)}</strong></a><div class='muted small'>{_e(wid)}</div></td>"
            f"<td class='num'>{c['retrieved_count']}</td>"
            f"<td class='num'>{c['unique_count']}</td>"
            f"<td class='num'>{c['excluded_count']}</td>"
            f"<td class='num'>{c['candidate_count']}</td>"
            f"<td class='num'>{c['full_text_attempted_count']}</td>"
            f"<td class='num'>{c['full_text_obtained_count']}</td>"
            f"<td class='num'>{c['citation_located_count']}</td>"
            f"<td class='num strong-ok'>{c['included_count']}</td>"
            f"<td class='num'>{c['filtered_count']}</td>"
            f"<td class='num'>{c['unknown_count']}</td>"
            f"</tr>"
        )
    cov_rows.append(
        f"<tr class='total-row'>"
        f"<td><strong>合计（单位：论文对）</strong></td>"
        f"<td class='num'>{totals['retrieved_count']}</td>"
        f"<td class='num'>{totals['unique_count']}</td>"
        f"<td class='num'>{totals['excluded_count']}</td>"
        f"<td class='num'>{totals['candidate_count']}</td>"
        f"<td class='num'>{totals['full_text_attempted_count']}</td>"
        f"<td class='num'>{totals['full_text_obtained_count']}</td>"
        f"<td class='num'>{totals['citation_located_count']}</td>"
        f"<td class='num strong-ok'>{totals['included_count']}</td>"
        f"<td class='num'>{totals['filtered_count']}</td>"
        f"<td class='num'>{totals['unknown_count']}</td>"
        f"</tr>"
    )

    # 构造逐篇代表作综述与证据卡片
    work_sections_html: list[str] = []
    evidence_sections_html: list[str] = []

    for w_idx, work in enumerate(works["items"], start=1):
        paper = work["paper"]
        wid = paper["work_id"]
        evs = ev_by_target.get(wid, [])
        cov = cov_map[wid]

        ids_badges = " ".join(
            f"<span class='tag'>{_e(k)}: {_e(v)}</span>"
            for k, v in (paper.get("ids") or {}).items()
            if not isinstance(v, list)
        )
        contrib_items = "".join(f"<li>{_e(c)}</li>" for c in work.get("contributions") or [])
        id_src_links = " · ".join(
            f"<a href='{_e(s['url'])}' target='_blank' rel='noopener'>{_e(s['provider'])}</a>"
            for s in work.get("identity_sources") or []
            if _is_valid_http_url(s.get("url"))
        )
        ver_links = " · ".join(
            f"<a href='{_e(v['url'])}' target='_blank' rel='noopener'>{_e(v['kind'])} ({_e(v['format'])})</a>"
            for v in paper.get("versions") or []
            if _is_valid_http_url(v.get("url"))
        )

        summary_html = _build_work_summary_html(work, evs, cov)
        work_sections_html.append(f"""
        <article class="card work-card" id="work-{_e(wid)}">
          <div class="work-header">
            <span class="work-index">代表作 {w_idx}</span>
            <h3>{_e(paper.get('title') or wid)}</h3>
          </div>
          <div class="meta-line">
            <span>发表年份：{_e(paper.get('publication_year') or '未知')}</span>
            <span>最早公开日期：{_e(paper.get('first_public_date') or '未知')}</span>
            <span>作者：{_e(_author_summary(paper, 6))}</span>
          </div>
          <div class="tags-row">{ids_badges}</div>
          <div class="meta-grid">
            <div>
              <strong>入选依据：</strong>{_e(work.get('selection_reason') or '')}
            </div>
            <div>
              <strong>身份消歧依据：</strong>{_e(work.get('identity_reason') or '')}
              {f'<div class="small muted">核验来源：{id_src_links}</div>' if id_src_links else ''}
            </div>
          </div>
          {f'<div class="small muted">公开版本入口：{ver_links}</div>' if ver_links else ''}
          {f'<div class="contrib-box"><strong>核心贡献要点：</strong><ul>{contrib_items}</ul></div>' if contrib_items else ''}
          <div class="summary-box">
            <h4>单篇引用影响力摘要</h4>
            {summary_html}
          </div>
        </article>
        """)

        # 构造该代表作下所有证据条目
        ev_cards: list[str] = []
        for ev in evs:
            eid = ev["evidence_id"]
            key = pair(ev)
            cand = cand_map.get(key, {})
            citing_paper = cand.get("citing_paper") or {}
            ctx = ctx_map.get(key, {})
            vmap = {v["version_id"]: v for v in ctx.get("versions") or []}
            fmap = {f["fragment_id"]: f for f in ctx.get("fragments") or []}

            decision = ev["decision"]
            status = ev["context_status"]
            labels = ev.get("labels") or []
            label_badges = (
                "".join(
                    f"<span class='badge label-{'support' if lbl in SUPPORT_LABELS else 'filter'}'>{_e(LABEL_NAMES_ZH.get(lbl, lbl))}</span>"
                    for lbl in labels
                )
                if labels
                else "<span class='badge label-neutral'>无定性标签</span>"
            )

            # 关联的原文片段（优先展示 evidence.fragment_ids；若为空但 B 有片段则附注供复核）
            linked_ids = ev.get("fragment_ids") or []
            frag_blocks: list[str] = []
            for fid in linked_ids:
                frag = fmap.get(fid)
                if not frag:
                    continue
                ver = vmap.get(frag["version_id"], {})
                ver_url = ver.get("url", "")
                ver_badge = (
                    f"<a href='{_e(ver_url)}' target='_blank' rel='noopener'>{_e(ver.get('kind', 'unknown'))} / {_e(ver.get('format', 'unknown'))}</a>"
                    if _is_valid_http_url(ver_url)
                    else _e(frag["version_id"])
                )
                frag_blocks.append(f"""
                <div class="fragment-box">
                  <div class="fragment-meta">
                    <span class="mono strong">{_e(fid)}</span>
                    <span>位置：{_e(_format_locator(frag.get('locator')))}</span>
                    <span>引用标记：<code>{_e(frag.get('citation_marker'))}</code></span>
                    <span>所读版本：{ver_badge}</span>
                  </div>
                  <blockquote>“{_e(frag.get('quote'))}”</blockquote>
                  <div class="small muted">匹配参考文献：{_e(frag.get('matched_reference'))}</div>
                  <details class="context-details">
                    <summary>查看邻近原文上下文</summary>
                    <p class="context-text">{_e(frag.get('context'))}</p>
                  </details>
                </div>
                """)

            if not frag_blocks and ctx.get("fragments"):
                frag_blocks.append(
                    f"<div class='note-muted small'>正文已定位 {len(ctx['fragments'])} 段候选片段，但本次未形成可确认引用结论（详见评估说明）。</div>"
                )

            # 作者核验明细
            ac_blocks: list[str] = []
            for ac in ev.get("author_checks") or []:
                src_html = " · ".join(
                    f"<a href='{_e(s['url'])}' target='_blank' rel='noopener'>{_e(s['provider'])}</a>"
                    for s in ac.get("sources") or []
                    if _is_valid_http_url(s.get("url"))
                )
                dist_text = f" · 头衔/荣誉：<strong>{_e(ac['distinction'])}</strong>" if has_text(ac.get("distinction")) else ""
                ac_blocks.append(
                    f"<li><span class='badge ac-{_e(ac['status'])}'>{_e(AUTHOR_STATUS_LABELS_ZH.get(ac['status'], ac['status']))}</span> "
                    f"<strong>{_e(ac['author_name'])}</strong>{dist_text} —— {_e(ac.get('reason') or '')}"
                    f"{f'（来源：{src_html}）' if src_html else ''}</li>"
                )
            ac_html = (
                f"<div class='author-check-box'><strong>引用者身份核验：</strong><ul>{''.join(ac_blocks)}</ul></div>"
                if ac_blocks
                else ""
            )

            paper_sources_html = " · ".join(
                f"<a href='{_e(s['url'])}' target='_blank' rel='noopener'>{_e(s['provider'])}</a>"
                for s in citing_paper.get("sources") or []
                if _is_valid_http_url(s.get("url"))
            )

            ev_cards.append(f"""
            <div class="evidence-item decision-{_e(decision)}" id="evidence-{_e(eid)}" data-decision="{_e(decision)}" data-work="{_e(wid)}">
              <div class="evidence-top">
                <div class="evidence-title-wrap">
                  <span class="ev-id-pill" data-evidence-id="{_e(eid)}">[{_e(eid)}]</span>
                  <span class="badge badge-{_e(decision)}">{_e(DECISION_SHORT_ZH.get(decision, decision))}</span>
                  <span class="badge badge-status">{_e(STATUS_LABELS_ZH.get(status, status))}</span>
                  <strong class="citing-title">{_e(citing_paper.get('title') or ev['citing_work_id'])}</strong>
                </div>
                <div class="small muted mono">{_e(ev['citing_work_id'])}</div>
              </div>
              <div class="meta-line small">
                <span>年份：{_e(citing_paper.get('publication_year') or '未知')}</span>
                <span>作者：{_e(_author_summary(citing_paper))}</span>
                <span>优先级：#{_e(cand.get('priority', '-'))}</span>
                <span>时间关系：{_e(CHRONOLOGY_LABELS_ZH.get(cand.get('chronology', ''), cand.get('chronology', '未知')))}</span>
                {f'<span>图谱来源：{paper_sources_html}</span>' if paper_sources_html else ''}
              </div>
              <div class="labels-row">{label_badges}</div>
              <div class="assessment-box">
                <strong>核查判断：</strong>{_e(ev.get('assessment') or '无说明')}
              </div>
              {f'<div class="small muted">正文定位记录：{_e(ctx.get("detail"))}</div>' if has_text(ctx.get('detail')) else ''}
              {ac_html}
              {''.join(frag_blocks)}
            </div>
            """)

        short_title = (paper.get("title") or wid).split(":", 1)[0]
        evidence_sections_html.append(f"""
        <div class="work-evidence-group" data-work-group="{_e(wid)}">
          <h3 class="group-heading">代表作 {w_idx} · {_e(short_title)}（共 {len(evs)} 条候选证据）</h3>
          {''.join(ev_cards)}
        </div>
        """)

    # 引用者身份核验汇总板块
    if all_author_checks:
        ac_rows = []
        for eid, tid, ac in all_author_checks:
            src_links = " · ".join(
                f"<a href='{_e(s['url'])}' target='_blank' rel='noopener'>{_e(s['provider'])}</a>"
                for s in ac.get("sources") or []
                if _is_valid_http_url(s.get("url"))
            )
            ac_rows.append(
                f"<tr>"
                f"<td>{_ev_link(eid)}</td>"
                f"<td><strong>{_e(ac['author_name'])}</strong></td>"
                f"<td><span class='badge ac-{_e(ac['status'])}'>{_e(AUTHOR_STATUS_LABELS_ZH.get(ac['status'], ac['status']))}</span></td>"
                f"<td>{_e(ac.get('distinction') or '—')}</td>"
                f"<td>{_e(ac.get('reason') or '')}</td>"
                f"<td>{src_links or '—'}</td>"
                f"</tr>"
            )
        author_section_html = f"""
        <p class="small muted">注：以下记录来自独立于大模型的身份核验来源。知名学者作为合著者出现说明其参与该研究，正文引用判断均归属于对应施引论文团队，不自动等同于学者个人显性评价。</p>
        <div class="table-wrap">
          <table>
            <thead>
              <tr><th>证据编号</th><th>署名作者</th><th>核验状态</th><th>头衔 / 荣誉</th><th>核验说明</th><th>公开来源</th></tr>
            </thead>
            <tbody>{''.join(ac_rows)}</tbody>
          </table>
        </div>
        """
    else:
        author_section_html = (
            "<p class='note-muted'>本次运行未接入外部或本地权威作者头衔核验来源（<code>author_checks: []</code>），"
            "因此不对任何施引论文作者作“知名学者 / Fellow / 院士”头衔推断；所有引用判断均严格归属于对应施引论文作者团队。</p>"
        )

    # 关键决策与过程轨迹
    key_event_cards: list[str] = []
    for ev_item in key_events:
        refs_html = " ".join(f"<code class='ref-chip'>{_e(r)}</code>" for r in ev_item.get("artifact_refs") or [])
        rem = ev_item.get("budget_remaining") or {}
        key_event_cards.append(f"""
        <div class="event-card outcome-{_e(ev_item.get('outcome'))}">
          <div class="event-head">
            <span class="mono strong">{_e(ev_item.get('event_id'))}</span>
            <span class="badge badge-stage">{_e(STAGE_LABELS_ZH.get(ev_item.get('stage', ''), ev_item.get('stage', '')))}</span>
            <code class="action-chip">{_e(ev_item.get('action'))}</code>
            <span class="badge badge-outcome-{_e(ev_item.get('outcome'))}">{_e(OUTCOME_LABELS_ZH.get(ev_item.get('outcome', ''), ev_item.get('outcome', '')))}</span>
            <span class="small muted">剩余预算：请求 {_e(rem.get('requests', '-'))} / 模型 {_e(rem.get('model_calls', '-'))}</span>
          </div>
          <div class="small"><strong>触发原因：</strong>{_e(ev_item.get('trigger'))}</div>
          <div class="small"><strong>处理详情：</strong>{_e(ev_item.get('detail'))}</div>
          {f'<div class="small muted">关联产物：{refs_html}</div>' if refs_html else ''}
        </div>
        """)

    all_event_rows = []
    for ev_item in process_doc["items"]:
        rem = ev_item.get("budget_remaining") or {}
        all_event_rows.append(
            f"<tr>"
            f"<td class='mono'>{_e(ev_item.get('event_id'))}</td>"
            f"<td>{_e(STAGE_LABELS_ZH.get(ev_item.get('stage', ''), ev_item.get('stage', '')))}</td>"
            f"<td class='mono'>{_e(ev_item.get('action'))}</td>"
            f"<td>{_e(OUTCOME_LABELS_ZH.get(ev_item.get('outcome', ''), ev_item.get('outcome', '')))}</td>"
            f"<td>{_e(ev_item.get('trigger'))}</td>"
            f"<td>{_e(ev_item.get('detail'))}</td>"
            f"<td class='mono small'>{_e(rem.get('requests', '-'))} / {_e(rem.get('model_calls', '-'))}</td>"
            f"</tr>"
        )

    # 技术限制自动归纳
    status_counter = Counter(e["context_status"] for e in evidence["items"])
    failed_events = [e for e in process_doc["items"] if e.get("outcome") == "failed"]
    limitation_items = [
        f"<strong>时间与文献范围限制：</strong>本次仅覆盖 {_e(scope.get('start_date', '未知'))} 至 {_e(scope.get('end_date', '未知'))} 期间，"
        f"来源限定为 {_e('、'.join(scope.get('sources') or []))}，每篇代表作至多纳入 {_e(scope.get('max_candidates_per_work', '-'))} 篇候选、"
        f"至多尝试核查 {_e(scope.get('max_full_text_checks_per_work', '-'))} 篇全文。",
        f"<strong>正文可得性与解析限制：</strong>在 {totals['candidate_count']} 条候选论文对中，预算外未核查 {status_counter['not_checked_budget']} 对、"
        f"未取得公开全文 {status_counter['full_text_unavailable']} 对、正文解析失败 {status_counter['parse_failed']} 对、"
        f"已读正文但未定位目标引用 {status_counter['citation_not_located']} 对。以上记录均严格记为“未知”，未计入正向结论，也不代表不存在正向引用。",
        f"<strong>接口、解析与模型调用异常：</strong>过程日志共记录 {len(failed_events)} 次失败事件（含网络/全文解析/模型校验失败），"
        "失败条目均已按保守原则降级保留或标记未知，避免臆测。",
    ]

    # 可选人工核查修正附录
    amendments_html = ""
    if amendments:
        am_rows = []
        for am in amendments:
            eid = am.get("evidence_id", "")
            am_rows.append(
                f"<tr>"
                f"<td>{_ev_link(eid) if has_text(eid) else '—'}</td>"
                f"<td>{_e(am.get('original_decision') or '')} / {_e(am.get('original_summary') or '')}</td>"
                f"<td>{_e(am.get('revised_decision') or '')} / {_e(am.get('revised_summary') or '')}</td>"
                f"<td>{_e(am.get('reason') or '')}</td>"
                f"</tr>"
            )
        amendments_html = f"""
        <section class="card" id="sec-amendments">
          <h2>七、人工核查修正记录（独立附录）</h2>
          <p class="small muted">以下修正均由人工复核原文后单独补充，系统原始输出保持未改写状态。</p>
          <div class="table-wrap">
            <table>
              <thead><tr><th>证据编号</th><th>系统原始输出</th><th>人工修正意见</th><th>修正理由</th></tr></thead>
              <tbody>{''.join(am_rows)}</tbody>
            </table>
          </div>
        </section>
        """

    scholar_links = []
    if _is_valid_http_url(scholar.get("homepage")):
        scholar_links.append(f"<a href='{_e(scholar['homepage'])}' target='_blank' rel='noopener'>个人主页</a>")
    if _is_valid_http_url(scholar.get("profile_url")):
        scholar_links.append(f"<a href='{_e(scholar['profile_url'])}' target='_blank' rel='noopener'>官方教师名录</a>")
    if has_text(scholar.get("orcid")):
        scholar_links.append(f"ORCID: <code>{_e(scholar['orcid'])}</code>")

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>学者引用影响力调研报告 · {_e(scholar.get('name') or '目标学者')} ({_e(run_id)})</title>
  <style>
    :root {{
      --bg: #f6f8fb;
      --surface: #ffffff;
      --border: #dfe5ee;
      --text: #1c2536;
      --muted: #5a677d;
      --primary: #144d73;
      --primary-soft: #eaf3fa;
      --ok: #137333;
      --ok-bg: #e6f4ea;
      --filter: #5f6368;
      --filter-bg: #f1f3f4;
      --warn: #b06000;
      --warn-bg: #fef7e0;
      --err: #b3261e;
      --err-bg: #fce8e6;
      --radius: 10px;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.65;
    }}
    a {{ color: var(--primary); text-decoration: none; }}
    a:hover {{ text-decoration: underline; }}
    code, .mono {{ font-family: ui-monospace, SFMono-Regular, Consolas, "Liberation Mono", monospace; font-size: 0.9em; }}
    .container {{ max-width: 1120px; margin: 0 auto; padding: 24px 20px 64px; }}
    .hero {{
      background: linear-gradient(135deg, #103b58 0%, #1d5d86 100%);
      color: #fff;
      padding: 28px 32px;
      border-radius: 14px;
      margin-bottom: 20px;
      box-shadow: 0 8px 24px rgba(16, 59, 88, 0.14);
    }}
    .hero h1 {{ margin: 0 0 8px; font-size: 1.75rem; line-height: 1.3; }}
    .hero a {{ color: #c7e6ff; }}
    .hero-meta {{ display: flex; flex-wrap: wrap; gap: 10px 20px; font-size: 0.92rem; opacity: 0.95; margin-top: 10px; }}
    .kpi-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
      gap: 12px;
      margin-bottom: 20px;
    }}
    .kpi {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 14px 16px;
    }}
    .kpi .kpi-label {{ font-size: 0.82rem; color: var(--muted); }}
    .kpi .kpi-val {{ font-size: 1.55rem; font-weight: 700; color: var(--primary); margin-top: 2px; }}
    .kpi.kpi-ok .kpi-val {{ color: var(--ok); }}
    .card {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 22px 24px;
      margin-bottom: 18px;
    }}
    h2 {{
      margin: 0 0 14px;
      font-size: 1.25rem;
      color: var(--primary);
      border-bottom: 2px solid var(--primary-soft);
      padding-bottom: 6px;
    }}
    h3 {{ margin: 0 0 8px; font-size: 1.08rem; }}
    h4 {{ margin: 0 0 8px; font-size: 0.98rem; color: var(--primary); }}
    .small {{ font-size: 0.87rem; }}
    .muted {{ color: var(--muted); }}
    .strong {{ font-weight: 600; }}
    .strong-ok {{ color: var(--ok); font-weight: 700; }}
    .scope-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
      gap: 10px 18px;
      font-size: 0.92rem;
    }}
    .table-wrap {{ overflow-x: auto; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 0.88rem; }}
    th, td {{ border-bottom: 1px solid var(--border); padding: 9px 10px; text-align: left; vertical-align: top; }}
    th {{ background: #f2f6fa; color: #24344d; font-weight: 600; white-space: nowrap; }}
    td.num, th.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
    tr.total-row td {{ background: #f8fafd; border-top: 2px solid var(--border); }}
    .work-header {{ display: flex; align-items: baseline; gap: 10px; flex-wrap: wrap; }}
    .work-index {{
      background: var(--primary);
      color: #fff;
      font-size: 0.78rem;
      padding: 2px 8px;
      border-radius: 999px;
      font-weight: 600;
    }}
    .meta-line {{ display: flex; flex-wrap: wrap; gap: 6px 16px; margin: 6px 0; }}
    .meta-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 10px 18px; margin: 10px 0; font-size: 0.92rem; }}
    .tags-row, .labels-row {{ display: flex; flex-wrap: wrap; gap: 6px; margin: 8px 0; }}
    .tag {{
      background: #f0f4f8;
      border: 1px solid #d9e2ec;
      color: #334e68;
      padding: 2px 8px;
      border-radius: 6px;
      font-size: 0.8rem;
      font-family: ui-monospace, monospace;
    }}
    .contrib-box {{ background: #fafbfd; border-left: 3px solid var(--primary); padding: 10px 14px; margin: 10px 0; font-size: 0.92rem; }}
    .contrib-box ul {{ margin: 6px 0 0 18px; padding: 0; }}
    .summary-box {{ background: #f4f9fd; border: 1px solid #cfe3f2; border-radius: 8px; padding: 14px 16px; margin-top: 12px; }}
    .summary-box p {{ margin: 6px 0; }}
    .ev-ref {{
      display: inline-block;
      background: var(--primary-soft);
      color: var(--primary);
      padding: 0 5px;
      border-radius: 4px;
      font-family: ui-monospace, monospace;
      font-weight: 600;
      font-size: 0.88em;
    }}
    .filter-bar {{ display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 14px; align-items: center; }}
    .filter-btn {{
      border: 1px solid var(--border);
      background: #fff;
      color: var(--text);
      padding: 5px 12px;
      border-radius: 999px;
      cursor: pointer;
      font-size: 0.86rem;
    }}
    .filter-btn.active {{ background: var(--primary); color: #fff; border-color: var(--primary); }}
    .group-heading {{ margin: 18px 0 10px; color: #24344d; font-size: 1.04rem; }}
    .evidence-item {{
      border: 1px solid var(--border);
      border-left: 4px solid #9aa5b1;
      border-radius: 8px;
      padding: 14px 16px;
      margin-bottom: 12px;
      background: #fff;
    }}
    .evidence-item.decision-included {{ border-left-color: var(--ok); }}
    .evidence-item.decision-filtered {{ border-left-color: #80868b; }}
    .evidence-item.decision-unknown {{ border-left-color: var(--warn); }}
    .evidence-top {{ display: flex; justify-content: space-between; align-items: flex-start; gap: 10px; flex-wrap: wrap; }}
    .evidence-title-wrap {{ display: flex; flex-wrap: wrap; align-items: center; gap: 6px; }}
    .ev-id-pill {{ font-family: ui-monospace, monospace; font-weight: 700; color: var(--primary); }}
    .citing-title {{ font-size: 0.98rem; }}
    .badge {{
      display: inline-block;
      padding: 2px 8px;
      border-radius: 999px;
      font-size: 0.78rem;
      font-weight: 600;
    }}
    .badge-included {{ background: var(--ok-bg); color: var(--ok); }}
    .badge-filtered {{ background: var(--filter-bg); color: var(--filter); }}
    .badge-unknown {{ background: var(--warn-bg); color: var(--warn); }}
    .badge-status {{ background: #eef2f6; color: #3e4c59; }}
    .label-support {{ background: #e6f4ea; color: #137333; }}
    .label-filter {{ background: #f1f3f4; color: #4a5568; }}
    .label-neutral {{ background: #f8f9fa; color: #6c757d; }}
    .badge-stage {{ background: #e8f0fe; color: #1967d2; }}
    .badge-outcome-ok {{ background: var(--ok-bg); color: var(--ok); }}
    .badge-outcome-failed {{ background: var(--err-bg); color: var(--err); }}
    .badge-outcome-skipped {{ background: var(--filter-bg); color: var(--filter); }}
    .badge-outcome-stopped {{ background: var(--warn-bg); color: var(--warn); }}
    .ac-verified {{ background: var(--ok-bg); color: var(--ok); }}
    .ac-unverified {{ background: var(--filter-bg); color: var(--filter); }}
    .ac-ambiguous {{ background: var(--warn-bg); color: var(--warn); }}
    .assessment-box {{ margin: 8px 0; font-size: 0.92rem; }}
    .fragment-box {{
      background: #fafcff;
      border: 1px solid #e1ebf4;
      border-radius: 6px;
      padding: 10px 12px;
      margin-top: 8px;
    }}
    .fragment-meta {{ display: flex; flex-wrap: wrap; gap: 6px 14px; font-size: 0.83rem; color: var(--muted); }}
    .fragment-box blockquote {{
      margin: 6px 0;
      padding: 6px 12px;
      border-left: 3px solid #6b9ac4;
      background: #fff;
      font-size: 0.9rem;
      color: #1f2933;
    }}
    .context-details {{ margin-top: 6px; font-size: 0.84rem; }}
    .context-details summary {{ cursor: pointer; color: var(--primary); }}
    .context-text {{ background: #f7f9fb; padding: 8px 10px; border-radius: 4px; white-space: pre-wrap; margin: 6px 0 0; }}
    .author-check-box {{ background: #f7fbf8; border: 1px solid #d4ead9; border-radius: 6px; padding: 8px 12px; margin: 8px 0; font-size: 0.88rem; }}
    .author-check-box ul {{ margin: 4px 0 0 18px; padding: 0; }}
    .note-muted {{ background: #f8f9fa; border: 1px dashed var(--border); padding: 10px 12px; border-radius: 6px; color: var(--muted); }}
    .event-card {{
      border: 1px solid var(--border);
      border-left: 4px solid var(--primary);
      border-radius: 8px;
      padding: 10px 14px;
      margin-bottom: 10px;
      background: #fcfdff;
    }}
    .event-card.outcome-failed {{ border-left-color: var(--err); }}
    .event-card.outcome-stopped {{ border-left-color: var(--warn); }}
    .event-head {{ display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-bottom: 4px; }}
    .action-chip, .ref-chip {{ background: #edf2f7; padding: 1px 6px; border-radius: 4px; }}
    .hidden {{ display: none !important; }}
    .toc {{ display: flex; flex-wrap: wrap; gap: 10px 16px; font-size: 0.9rem; margin-bottom: 16px; }}
    @media print {{
      body {{ background: #fff; }}
      .filter-bar, .toc {{ display: none; }}
      .card, .evidence-item {{ break-inside: avoid; box-shadow: none; }}
    }}
  </style>
</head>
<body>
  <div class="container">
    <header class="hero">
      <h1>学者引用影响力调研报告：{_e(scholar.get('name') or '未命名学者')}</h1>
      <div>{_e(scholar.get('affiliation') or '')} {(' · ' + ' · '.join(scholar_links)) if scholar_links else ''}</div>
      <div class="hero-meta">
        <span>运行编号：<code>{_e(run_id)}</code></span>
        <span>调查区间：{_e(scope.get('start_date', '未知'))} 至 {_e(scope.get('end_date', '未知'))}</span>
        <span>数据源：{_e('、'.join(scope.get('sources') or []))}</span>
        <span>外部请求消耗：{req_used} / {max_req}</span>
        <span>模型调用消耗：{calls_used} / {max_calls}</span>
      </div>
    </header>

    <nav class="toc">
      <a href="#sec-scope">一、调研范围与规则</a>
      <a href="#sec-coverage">二、覆盖统计</a>
      <a href="#sec-works">三、代表作影响力综述</a>
      <a href="#sec-authors">四、高影响力引用者核验</a>
      <a href="#sec-evidence">五、完整可回查证据表</a>
      <a href="#sec-process">六、智能体决策轨迹</a>
      <a href="#sec-limits">七、局限与边界说明</a>
    </nav>

    <section class="kpi-grid">
      <div class="kpi"><div class="kpi-label">入选代表作</div><div class="kpi-val">{len(works['items'])}</div></div>
      <div class="kpi"><div class="kpi-label">入队候选论文对</div><div class="kpi-val">{totals['candidate_count']}</div></div>
      <div class="kpi"><div class="kpi-label">完成正文定位</div><div class="kpi-val">{totals['citation_located_count']}</div></div>
      <div class="kpi kpi-ok"><div class="kpi-label">纳入正向影响力</div><div class="kpi-val">{totals['included_count']}</div></div>
      <div class="kpi"><div class="kpi-label">按规则过滤</div><div class="kpi-val">{totals['filtered_count']}</div></div>
      <div class="kpi"><div class="kpi-label">用途未知 / 未查</div><div class="kpi-val">{totals['unknown_count']}</div></div>
    </section>

    <section class="card" id="sec-scope">
      <h2>一、调研范围、筛选规则与预算说明</h2>
      <div class="scope-grid">
        <div><strong>代表作筛选规则：</strong>{_e(scope.get('work_selection') or '未说明')}</div>
        <div><strong>候选施引筛选规则：</strong>{_e(scope.get('citation_selection') or '未说明')}</div>
        <div><strong>重点关注方向：</strong>{_e(focus or '未指定')}</div>
        <div>
          <strong>预算与截断设置：</strong>
          最多 {scope.get('max_representative_works', '-')} 篇代表作；
          每篇至多 {scope.get('max_candidates_per_work', '-')} 篇候选；
          每篇至多尝试 {scope.get('max_full_text_checks_per_work', '-')} 篇全文；
          总请求上限 {max_req}，总模型调用上限 {max_calls}。
        </div>
      </div>
    </section>

    <section class="card" id="sec-coverage">
      <h2>二、覆盖统计（单位：论文对）</h2>
      <p class="small muted">同一篇施引论文的多处引用或不同版本（如预印本与正式版）已归并为一个论文对，仅计一次独立支持；<code>已纳入 + 已过滤 + 未知 = 入队候选数</code>。</p>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>代表作</th>
              <th class="num">原始检索</th>
              <th class="num">去重唯一</th>
              <th class="num">规则排除</th>
              <th class="num">入队候选</th>
              <th class="num">尝试全文</th>
              <th class="num">取得正文</th>
              <th class="num">定位引用</th>
              <th class="num">已纳入</th>
              <th class="num">已过滤</th>
              <th class="num">未知</th>
            </tr>
          </thead>
          <tbody>
            {''.join(cov_rows)}
          </tbody>
        </table>
      </div>
    </section>

    <section id="sec-works">
      <div class="card">
        <h2>三、代表作筛选依据与逐篇影响力综述</h2>
        <p class="small muted">点击任意证据编号（如 <code>[E001]</code>）即可跳转至下方对应原文短引、页码/章节位置与来源链接。</p>
      </div>
      {''.join(work_sections_html)}
    </section>

    <section class="card" id="sec-authors">
      <h2>四、高影响力引用者身份核验</h2>
      {author_section_html}
    </section>

    <section class="card" id="sec-evidence">
      <h2>五、完整可回查证据表</h2>
      <div class="filter-bar">
        <span class="small muted">按判定筛选：</span>
        <button type="button" class="filter-btn active" data-filter="all">全部 ({totals['candidate_count']})</button>
        <button type="button" class="filter-btn" data-filter="included">已纳入 ({totals['included_count']})</button>
        <button type="button" class="filter-btn" data-filter="filtered">已过滤 ({totals['filtered_count']})</button>
        <button type="button" class="filter-btn" data-filter="unknown">未知 ({totals['unknown_count']})</button>
      </div>
      {''.join(evidence_sections_html)}
    </section>

    <section class="card" id="sec-process">
      <h2>六、智能体关键决策与过程轨迹</h2>
      <p class="small muted">以下高亮展示由中间证据触发的补查、身份核验、扩读、停止或异常降级事件，可用于核验智能体自主决策路径。</p>
      {''.join(key_event_cards) if key_event_cards else '<p class="note-muted">本次运行未记录特殊补查或停止事件。</p>'}
      <details style="margin-top: 14px;">
        <summary class="small strong" style="cursor: pointer; color: var(--primary);">展开完整过程事件账本（共 {len(process_doc['items'])} 条事件）</summary>
        <div class="table-wrap" style="margin-top: 10px;">
          <table>
            <thead>
              <tr><th>编号</th><th>阶段</th><th>动作</th><th>结果</th><th>触发原因</th><th>详情</th><th>剩余预算(请求/模型)</th></tr>
            </thead>
            <tbody>{''.join(all_event_rows)}</tbody>
          </table>
        </div>
      </details>
    </section>

    <section class="card" id="sec-limits">
      <h2>七、方法局限与技术边界说明</h2>
      <ul>
        {''.join(f'<li>{item}</li>' for item in limitation_items)}
      </ul>
    </section>

    {amendments_html}
  </div>
  <script>
    (function () {{
      var buttons = document.querySelectorAll('.filter-btn');
      var items = document.querySelectorAll('.evidence-item');
      buttons.forEach(function (btn) {{
        btn.addEventListener('click', function () {{
          buttons.forEach(function (b) {{ b.classList.remove('active'); }});
          btn.classList.add('active');
          var mode = btn.getAttribute('data-filter');
          items.forEach(function (el) {{
            var dec = el.getAttribute('data-decision');
            if (mode === 'all' || dec === mode) {{
              el.classList.remove('hidden');
            }} else {{
              el.classList.add('hidden');
            }}
          }});
        }});
      }});
    }})();
  </script>
</body>
</html>
"""


def build_report_bundle(
    *,
    input_doc: dict,
    works: dict,
    candidates: dict,
    contexts: dict,
    evidence: dict,
    search_events: list[dict] | None = None,
    fulltext_events: list[dict] | None = None,
    assessment_events: list[dict] | None = None,
    output_dir: Path,
    amendments: list[dict] | None = None,
    secret_values: list[str] | None = None,
    export_csv: bool = True,
) -> dict[str, Any]:
    """一站式完成事件合并、覆盖统计、HTML 报告与 CSV 导出，并执行严格自检。"""
    works = validate_document(works)
    run_id = works["run_id"]

    # 若未显式传入 B 的事件且已有事件中不含 full_text 阶段，则自动生成规范 full_text 汇总事件
    existing_stages = {
        e.get("stage")
        for bucket in (search_events or [], fulltext_events or [], assessment_events or [])
        for e in bucket
    }
    inferred_ft = list(fulltext_events or [])
    if "full_text" not in existing_stages:
        pre_budget = _latest_budget(search_events or [], input_doc)
        inferred_ft = build_fulltext_events(works, contexts, pre_budget)

    preliminary_process = merge_process_events(
        run_id,
        search_events=search_events,
        fulltext_events=inferred_ft,
        assessment_events=assessment_events,
    )
    coverage_doc = compute_coverage(works, candidates, contexts, evidence, preliminary_process)

    # 先进行预校验，记录报告阶段事件
    final_budget = _latest_budget(preliminary_process["items"], input_doc)
    report_event = {
        "event_id": "D001",
        "timestamp": utc_timestamp(),
        "stage": "report",
        "target_work_id": None,
        "citing_work_id": None,
        "action": "generate_report",
        "trigger": "A/B/C 产物齐备，执行集成校验与中文报告生成",
        "outcome": "ok",
        "detail": (
            f"汇总 {len(works['items'])} 篇代表作、{len(candidates['items'])} 条候选论文对、"
            f"{len(evidence['items'])} 条证据记录，产出 process.json、coverage.json 与 report.html。"
        ),
        "artifact_refs": ["process.json", "coverage.json", "report.html"],
        "metrics": {
            "works": len(works["items"]),
            "candidates": len(candidates["items"]),
            "included": sum(c["included_count"] for c in coverage_doc["items"]),
            "filtered": sum(c["filtered_count"] for c in coverage_doc["items"]),
            "unknown": sum(c["unknown_count"] for c in coverage_doc["items"]),
        },
        "budget_remaining": final_budget,
    }
    process_doc = merge_process_events(
        run_id,
        search_events=search_events,
        fulltext_events=inferred_ft,
        assessment_events=assessment_events,
        report_events=[report_event],
    )

    report_html = render_report_html(
        input_doc=input_doc,
        works=works,
        candidates=candidates,
        contexts=contexts,
        evidence=evidence,
        process_doc=process_doc,
        coverage_doc=coverage_doc,
        amendments=amendments,
    )

    # 若配置了密钥，额外走一次脱敏防御后再做最终校验
    if secret_values:
        for secret in secret_values:
            if has_text(secret):
                redactor = Redactor(secret)
                process_doc = redactor.document(process_doc)
                coverage_doc = redactor.document(coverage_doc)
                report_html = redactor.text(report_html)

    validation = validate_run_artifacts(
        input_doc=input_doc,
        works=works,
        candidates=candidates,
        contexts=contexts,
        evidence=evidence,
        process_doc=process_doc,
        coverage_doc=coverage_doc,
        report_html=report_html,
        secret_values=secret_values,
    )
    if not validation.ok:
        raise ValueError("集成契约校验未通过：\n- " + "\n- ".join(validation.errors))

    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "process.json", process_doc)
    write_json(output_dir / "coverage.json", coverage_doc)
    (output_dir / "report.html").write_text(report_html, encoding="utf-8", newline="\n")
    csv_path = None
    if export_csv:
        csv_path = export_evidence_csv(works, candidates, contexts, evidence, output_dir / "evidence.csv")

    return {
        "run_id": run_id,
        "output_dir": output_dir,
        "process": process_doc,
        "coverage": coverage_doc,
        "validation": validation,
        "report_html_path": output_dir / "report.html",
        "evidence_csv_path": csv_path,
    }
