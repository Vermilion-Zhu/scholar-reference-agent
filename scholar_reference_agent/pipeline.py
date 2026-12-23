"""组员 D：端到端流水线编排、作者核验接入与运行目录归档。

串联：
  A（学术检索与代表作筛选）-> B（全文获取与引用定位）
  -> C（智能体证据判定与扩读/作者核验）-> D（事件合并、覆盖统计、契约校验与中文报告）

同时支持：
- `assemble_report`：从已有 A/B/C 产物离线生成 process.json、coverage.json、report.html 与 evidence.csv；
- `validate_run_dir`：对任意运行目录执行完整 interface-v1.0 契约体检；
- `run_pipeline`：从配置一键跑通完整流程并归档到全新的运行目录，支持离线/在线模型及复用历史检索/全文快照。
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Sequence
from copy import deepcopy
from pathlib import Path
from typing import Any

from .assessment import Budget, assess_run
from .assessment.authors import AuthorVerifier, IdentityRecord, RemoteAuthorVerifier
from .assessment.contexts import JsonContexts, validate_document
from .assessment.models import DEFAULT_TIMEOUT, Model, OfflineModel, OpenAICompatibleModel
from .assessment.redaction import Redactor
from .config import OPENAI_SETTINGS, has_text, load_config, load_openai_settings
from .reporting import (
    ValidationReport,
    build_fulltext_events,
    build_report_bundle,
    read_json,
    utc_timestamp,
    validate_run_artifacts,
    write_json,
)
from .retrieval import collect


def _retag_run_id(doc: dict, run_id: str) -> dict:
    cloned = deepcopy(doc)
    cloned["run_id"] = run_id
    return cloned


def load_author_registry(
    path: Path,
    *,
    record_unmatched: bool = False,
) -> Callable[[dict], Sequence[IdentityRecord] | None]:
    """从本地 JSON 名录加载经官方来源核验的学者记录，供模块 C 的 author_verifier 注入。

    文件格式：
    {
      "schema_version": "1.0",
      "records": [
        {
          "name": "Example Fellow",
          "ids": {"orcid": "0000-0000-0000-0000", "openalex": "A1234567890"},
          "distinction": "ACL Fellow",
          "sources": [{"provider": "acl", "url": "https://...", "retrieved_at": "2026-12-10T00:00:00Z"}]
        }
      ]
    }
    """
    raw = read_json(path)
    entries = raw.get("records") if isinstance(raw, dict) else raw
    if not isinstance(entries, list):
        raise ValueError("作者核验名录必须是数组或包含 records 数组的对象")

    records: list[IdentityRecord] = []
    for idx, item in enumerate(entries):
        if not isinstance(item, dict) or not has_text(item.get("name")):
            raise ValueError(f"作者核验名录第 {idx + 1} 条缺少有效 name")
        ids = item.get("ids") or {}
        if not isinstance(ids, dict) or not all(has_text(k) and has_text(v) for k, v in ids.items()):
            raise ValueError(f"作者核验名录第 {idx + 1} 条 ids 格式非法")
        sources = item.get("sources") or []
        if not isinstance(sources, list):
            raise ValueError(f"作者核验名录第 {idx + 1} 条 sources 必须是数组")
        distinction = item.get("distinction")
        if distinction is not None and not isinstance(distinction, str):
            raise ValueError(f"作者核验名录第 {idx + 1} 条 distinction 必须是字符串或 null")
        records.append(IdentityRecord(name=item["name"], ids=dict(ids), distinction=distinction, sources=list(sources)))

    def lookup(author: dict) -> Sequence[IdentityRecord] | None:
        sig = " ".join((author.get("name") or "").split()).casefold()
        author_ids = author.get("ids") or {}
        matched = [
            rec
            for rec in records
            if " ".join(rec.name.split()).casefold() == sig
            or any(has_text(author_ids.get(k)) and author_ids.get(k) == v for k, v in rec.ids.items())
        ]
        if matched:
            return matched
        return () if record_unmatched else None

    return lookup


def build_openalex_author_verifier(
    *,
    min_h_index: int = 40,
    min_cited_by_count: int = 10000,
    timeout: float = 20.0,
) -> RemoteAuthorVerifier:
    """基于 OpenAlex 公开作者档案的远程身份核验器（严格走 C 的共享请求预算）。

    仅当作者档案满足客观高被引统计门槛时附注公开指标事实（如 h-index 与总被引次数），
    绝不推断未在来源中声明的 Fellow/院士/奖项头衔。
    """

    def url_for(author: dict) -> str | None:
        ids = author.get("ids") or {}
        oa_id = ids.get("openalex")
        if has_text(oa_id):
            clean = oa_id.rsplit("/", 1)[-1]
            return f"https://api.openalex.org/authors/{clean}"
        return None

    def decode(payload: object) -> Sequence[IdentityRecord]:
        if not isinstance(payload, dict) or not has_text(payload.get("display_name")):
            return ()
        oa_url = payload.get("id") or ""
        oa_id = oa_url.rsplit("/", 1)[-1] if has_text(oa_url) else ""
        ids: dict[str, str] = {}
        if oa_id:
            ids["openalex"] = oa_id
        orcid = payload.get("orcid")
        if has_text(orcid):
            ids["orcid"] = orcid.rsplit("/", 1)[-1]

        stats = payload.get("summary_stats") or {}
        h_index = stats.get("h_index")
        cited_by = payload.get("cited_by_count")
        distinction = None
        if (
            isinstance(h_index, int)
            and isinstance(cited_by, int)
            and (h_index >= min_h_index or cited_by >= min_cited_by_count)
        ):
            insts = [
                inst.get("display_name")
                for inst in (payload.get("last_known_institutions") or [])
                if isinstance(inst, dict) and has_text(inst.get("display_name"))
            ]
            inst_note = f"，机构：{' / '.join(insts[:2])}" if insts else ""
            distinction = f"OpenAlex 高被引学者（h-index={h_index}，总被引={cited_by}{inst_note}）"

        source_url = oa_url if has_text(oa_url) and oa_url.startswith("https://") else f"https://openalex.org/{oa_id}"
        return (
            IdentityRecord(
                name=payload["display_name"],
                ids=ids,
                distinction=distinction,
                sources=[{"provider": "openalex", "url": source_url, "retrieved_at": utc_timestamp()}],
            ),
        )

    return RemoteAuthorVerifier(url_for, decode, timeout=timeout)


def load_amendments(path: Path) -> list[dict]:
    raw = read_json(path)
    items = raw.get("items") if isinstance(raw, dict) else raw
    if not isinstance(items, list):
        raise ValueError("人工复核修正文件必须是数组或包含 items 数组的对象")
    return items


def assemble_report(
    *,
    run_dir: Path | None = None,
    input_path: Path | None = None,
    works_path: Path | None = None,
    candidates_path: Path | None = None,
    contexts_path: Path | None = None,
    evidence_path: Path | None = None,
    search_process_path: Path | None = None,
    assessment_events_path: Path | None = None,
    amendments_path: Path | None = None,
    output_dir: Path | None = None,
    export_csv: bool = True,
    secret_values: list[str] | None = None,
) -> dict[str, Any]:
    """从已有 A/B/C 产物离线组装 process.json、coverage.json、report.html 与 evidence.csv。"""
    def resolve(explicit: Path | None, default_name: str, required: bool = True) -> Path | None:
        if explicit is not None:
            return explicit
        if run_dir is not None:
            candidate = run_dir / default_name
            if candidate.exists():
                return candidate
        if required:
            raise FileNotFoundError(f"缺少必需输入文件：{default_name}")
        return None

    p_input = resolve(input_path, "input.json")
    p_works = resolve(works_path, "works.json")
    p_candidates = resolve(candidates_path, "candidates.json")
    p_contexts = resolve(contexts_path, "contexts.json")
    p_evidence = resolve(evidence_path, "evidence.json")
    p_search_proc = resolve(search_process_path, "process.json", required=False)
    p_assess_events = resolve(assessment_events_path, "assessment-events.json", required=False)

    assert p_input and p_works and p_candidates and p_contexts and p_evidence
    input_doc = read_json(p_input)
    works = validate_document(read_json(p_works))
    candidates = validate_document(read_json(p_candidates))
    contexts = validate_document(read_json(p_contexts))
    evidence = validate_document(read_json(p_evidence))

    search_events: list[dict] = []
    fulltext_events: list[dict] = []
    assessment_events: list[dict] = []

    if p_search_proc is not None:
        proc_doc = validate_document(read_json(p_search_proc))
        for item in proc_doc["items"]:
            stage = item.get("stage")
            if stage == "search":
                search_events.append(item)
            elif stage == "full_text":
                fulltext_events.append(item)
            elif stage == "assessment" and p_assess_events is None:
                assessment_events.append(item)

    if p_assess_events is not None:
        assessment_events = validate_document(read_json(p_assess_events))["items"]

    amendments = load_amendments(amendments_path) if amendments_path is not None else None
    target_out = output_dir or run_dir
    if target_out is None:
        raise ValueError("必须提供 --output 或 --run-dir 作为输出目录")

    # 如果输出到新的独立目录，一并把完整运行所需的核心输入/中间产物归档过去，保证目录自包含
    if run_dir is None or target_out.resolve() != run_dir.resolve():
        target_out.mkdir(parents=True, exist_ok=True)
        for name, doc in (
            ("input.json", input_doc),
            ("works.json", works),
            ("candidates.json", candidates),
            ("contexts.json", contexts),
            ("evidence.json", evidence),
        ):
            write_json(target_out / name, doc)

    return build_report_bundle(
        input_doc=input_doc,
        works=works,
        candidates=candidates,
        contexts=contexts,
        evidence=evidence,
        search_events=search_events,
        fulltext_events=fulltext_events or None,
        assessment_events=assessment_events,
        output_dir=target_out,
        amendments=amendments,
        secret_values=secret_values,
        export_csv=export_csv,
    )


def validate_run_dir(
    run_dir: Path,
    *,
    secret_values: list[str] | None = None,
) -> ValidationReport:
    """对一个完整的运行目录执行全量 interface-v1.0 契约校验。"""
    required = ("input.json", "works.json", "candidates.json", "contexts.json", "evidence.json")
    missing = [name for name in required if not (run_dir / name).exists()]
    if missing:
        return ValidationReport(
            run_id=run_dir.name,
            errors=[f"运行目录缺少必需文件：{', '.join(missing)}"],
        )

    input_doc = read_json(run_dir / "input.json")
    works = read_json(run_dir / "works.json")
    candidates = read_json(run_dir / "candidates.json")
    contexts = read_json(run_dir / "contexts.json")
    evidence = read_json(run_dir / "evidence.json")
    process_doc = read_json(run_dir / "process.json") if (run_dir / "process.json").exists() else None
    coverage_doc = read_json(run_dir / "coverage.json") if (run_dir / "coverage.json").exists() else None
    report_html = (run_dir / "report.html").read_text(encoding="utf-8") if (run_dir / "report.html").exists() else None

    return validate_run_artifacts(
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


def run_pipeline(
    *,
    config_path: Path | None = None,
    seed_evidence_path: Path | None = None,
    output_dir: Path,
    discover: bool = False,
    from_retrieval_dir: Path | None = None,
    reuse_contexts_path: Path | None = None,
    expansions_path: Path | None = None,
    passages_path: Path | None = None,
    author_registry_path: Path | None = None,
    verify_authors_openalex: bool = False,
    amendments_path: Path | None = None,
    max_fragments: int = 8,
    max_expansions: int = 1,
    live: bool = False,
    model_name: str | None = None,
    timeout: float = DEFAULT_TIMEOUT,
    raw_responses: bool = False,
    model_override: Model | None = None,
    author_verifier_override: AuthorVerifier | None = None,
) -> dict[str, Any]:
    """端到端运行 A -> B -> C -> D，并将全部 8+1 个标准产物归档到全新的运行目录。"""
    if output_dir.exists():
        raise ValueError(f"输出目录已存在，请使用新的运行目录以保护原始记录：{output_dir}")

    run_id = output_dir.name
    settings = load_openai_settings()
    secret_values = [v for v in (os.environ.get("OPENAI_API_KEY", ""), settings.get("OPENAI_API_KEY", "")) if has_text(v)]
    redactor = Redactor(secret_values[0] if secret_values else "")

    # 1. Stage A：学术检索（或复用已有 A 归档目录）
    if from_retrieval_dir is not None:
        input_doc = _retag_run_id(read_json(from_retrieval_dir / "input.json"), run_id)
        works = _retag_run_id(validate_document(read_json(from_retrieval_dir / "works.json")), run_id)
        candidates = _retag_run_id(validate_document(read_json(from_retrieval_dir / "candidates.json")), run_id)
        search_process_path = from_retrieval_dir / "process.json"
        search_events = (
            [e for e in validate_document(read_json(search_process_path))["items"] if e.get("stage") == "search"]
            if search_process_path.exists()
            else []
        )
        scope = input_doc["scope"]
        output_dir.mkdir(parents=True, exist_ok=True)
        write_json(output_dir / "input.json", input_doc)
        write_json(output_dir / "works.json", works)
        write_json(output_dir / "candidates.json", candidates)
        if search_events:
            remaining_requests = search_events[-1]["budget_remaining"]["requests"]
        else:
            remaining_requests = scope["max_requests"]
    else:
        if config_path is None or seed_evidence_path is None:
            raise ValueError("未指定 --from-retrieval 时，必须提供调研配置文件和 --seed-evidence")
        config = load_config(config_path)
        verified = read_json(seed_evidence_path)
        if discover:
            config["seed_works"] = []
        collect_result = collect(config, verified, output_dir)
        input_doc = read_json(output_dir / "input.json")
        works = read_json(output_dir / "works.json")
        candidates = read_json(output_dir / "candidates.json")
        search_events = read_json(output_dir / "process.json")["items"]
        scope = input_doc["scope"]
        remaining_requests = max(0, scope["max_requests"] - collect_result["requests"])

    max_model_calls = scope["max_model_calls"]
    max_per_work = scope["max_full_text_checks_per_work"]

    # 2. Stage B：全文获取与引用定位（或复用已有 B 快照）
    if reuse_contexts_path is not None:
        raw_contexts = _retag_run_id(validate_document(read_json(reuse_contexts_path)), run_id)
    else:
        from . import fulltext

        raw_contexts = fulltext.locate_citations(
            works,
            candidates,
            max_per_work=max_per_work,
            max_fragments=max_fragments,
        )
        raw_contexts = _retag_run_id(raw_contexts, run_id)

    fulltext_events = build_fulltext_events(
        works,
        raw_contexts,
        {"requests": remaining_requests, "model_calls": max_model_calls},
    )

    # 3. Stage C：智能体证据判定与扩读/作者核验
    raw_responses_log: list[dict] | None = [] if raw_responses else None
    if model_override is not None:
        model: Model = model_override
    elif live or model_name is not None:
        if model_name is not None:
            settings["OPENAI_MODEL"] = model_name
        missing = [name for name in OPENAI_SETTINGS if not has_text(settings.get(name))]
        if missing:
            raise ValueError("在线模式缺少模型配置：" + "、".join(missing))
        model = OpenAICompatibleModel(
            settings["OPENAI_BASE_URL"],
            settings["OPENAI_MODEL"],
            settings["OPENAI_API_KEY"],
            timeout=timeout,
            raw_responses=raw_responses_log,
        )
    else:
        model = OfflineModel()

    author_verifier: AuthorVerifier | None = author_verifier_override
    if author_verifier is None:
        if author_registry_path is not None:
            author_verifier = load_author_registry(author_registry_path)
        elif verify_authors_openalex:
            author_verifier = build_openalex_author_verifier()

    pool_doc = _retag_run_id(validate_document(read_json(expansions_path)), run_id) if expansions_path else None
    if passages_path is not None:
        # 复用 JsonContexts.load 的 TSV 解析逻辑，避免重复维护解析代码
        tmp_ctx_path = output_dir / ".b-contexts.tmp.json"
        write_json(tmp_ctx_path, raw_contexts)
        try:
            tmp_pool_path = None
            if pool_doc is not None:
                tmp_pool_path = output_dir / ".b-expansions.tmp.json"
                write_json(tmp_pool_path, pool_doc)
            source = JsonContexts.load(tmp_ctx_path, tmp_pool_path, passages=passages_path)
        finally:
            tmp_ctx_path.unlink(missing_ok=True)
            if pool_doc is not None:
                (output_dir / ".b-expansions.tmp.json").unlink(missing_ok=True)
    else:
        source = JsonContexts(raw_contexts, pool_doc)

    shared_budget = Budget(requests=remaining_requests, model_calls=max_model_calls)
    assessment = assess_run(
        source,
        model,
        shared_budget,
        max_expansions=max_expansions,
        works=works,
        candidates=candidates,
        author_verifier=author_verifier,
    )

    # 写出 C 产出的最终快照（注意：D 必须消费 C 输出的 contexts.json 快照）
    write_json(output_dir / "contexts.json", assessment.contexts)
    write_json(output_dir / "evidence.json", assessment.evidence)
    write_json(output_dir / "assessment-events.json", assessment.events)

    if raw_responses_log is not None:
        with (output_dir / "raw-responses.jsonl").open("w", encoding="utf-8", newline="\n") as audit:
            for row in raw_responses_log:
                audit.write(json.dumps(redactor.document(row), ensure_ascii=False) + "\n")

    # 4. Stage D：事件合并、覆盖统计、中文 HTML 报告与全量契约自检
    amendments = load_amendments(amendments_path) if amendments_path is not None else None
    bundle = build_report_bundle(
        input_doc=input_doc,
        works=works,
        candidates=candidates,
        contexts=assessment.contexts,
        evidence=assessment.evidence,
        search_events=search_events,
        fulltext_events=fulltext_events,
        assessment_events=assessment.events["items"],
        output_dir=output_dir,
        amendments=amendments,
        secret_values=secret_values,
        export_csv=True,
    )
    bundle["budget_remaining"] = {"requests": shared_budget.requests, "model_calls": shared_budget.model_calls}
    return bundle
