"""Command-line entry point."""

import argparse
import json
import math
import os
import sys
from pathlib import Path

from .assessment.models import DEFAULT_TIMEOUT
from .assessment.redaction import Redactor
from .config import load_config, load_openai_settings
from .pipeline import assemble_report, run_pipeline, validate_run_dir
from .retrieval import collect


def _active_redactor() -> tuple[Redactor, list[str]]:
    settings = load_openai_settings()
    secrets = [v for v in (os.environ.get("OPENAI_API_KEY", ""), settings.get("OPENAI_API_KEY", "")) if v]
    return Redactor(secrets[0] if secrets else ""), secrets


def main() -> int:
    redactor, secrets = _active_redactor()
    parser = argparse.ArgumentParser(description="学者引用调研智能体")
    subcommands = parser.add_subparsers(dest="command", required=True)

    validate = subcommands.add_parser("validate-config", help="校验调研配置")
    validate.add_argument("config", type=Path, help="JSON 配置文件路径")

    retrieve = subcommands.add_parser("retrieve", help="匿名检索已核验代表作的后续施引文献（组员 A）")
    retrieve.add_argument("config", type=Path, help="JSON 配置文件路径")
    retrieve.add_argument("--seed-evidence", required=True, type=Path, help="代表作身份与公开日期核验清单")
    retrieve.add_argument("--discover", action="store_true", help="自动消歧与筛选代表作，输入快照不固定 seed_works")
    retrieve.add_argument("--output", required=True, type=Path, help="新的运行目录")

    locate = subcommands.add_parser("locate", help="下载施引论文全文并定位引用（组员 B）")
    locate.add_argument("--works", type=Path, required=True, help="works.json 路径")
    locate.add_argument("--candidates", type=Path, required=True, help="candidates.json 路径")
    locate.add_argument("--out", type=Path, required=True, help="输出 contexts.json 路径")
    locate.add_argument("--max-per-work", type=int, default=None, help="每篇代表作最多核查的论文对数")
    locate.add_argument("--max-fragments", type=int, default=8, help="每条论文对最多保留的短引数")

    report = subcommands.add_parser("report", help="汇总 A/B/C 产物、校验契约并生成中文 HTML 报告（组员 D）")
    report.add_argument("--run-dir", type=Path, default=None, help="包含各阶段 JSON 产物的目录")
    report.add_argument("--input", dest="input_path", type=Path, default=None, help="input.json 路径")
    report.add_argument("--works", type=Path, default=None, help="works.json 路径")
    report.add_argument("--candidates", type=Path, default=None, help="candidates.json 路径")
    report.add_argument("--contexts", type=Path, default=None, help="C 输出的 contexts.json 快照路径")
    report.add_argument("--evidence", type=Path, default=None, help="C 输出的 evidence.json 路径")
    report.add_argument("--search-process", type=Path, default=None, help="A 的 process.json 路径")
    report.add_argument("--assessment-events", type=Path, default=None, help="C 的 assessment-events.json 路径")
    report.add_argument("--amendments", type=Path, default=None, help="可选人工复核修正附录 JSON")
    report.add_argument("--output", type=Path, default=None, help="报告与统计输出目录（默认写入 --run-dir）")
    report.add_argument("--no-csv", action="store_true", help="不额外导出 evidence.csv")

    check_run = subcommands.add_parser("validate-run", help="校验运行目录内全部 v1.0 产物的完整性与一致性（组员 D）")
    check_run.add_argument("run_dir", type=Path, help="待校验的运行目录")

    run_cmd = subcommands.add_parser("run", help="一键端到端执行 A→B→C→D 全流程并归档报告（组员 D）")
    run_cmd.add_argument("config", nargs="?", type=Path, default=None, help="JSON 调研配置文件路径")
    run_cmd.add_argument("--seed-evidence", type=Path, default=None, help="代表作身份与公开日期核验清单")
    run_cmd.add_argument("--discover", action="store_true", help="自动消歧与筛选代表作")
    run_cmd.add_argument("--from-retrieval", type=Path, default=None, help="跳过 A 检索，直接复用已有检索归档目录")
    run_cmd.add_argument("--reuse-contexts", type=Path, default=None, help="跳过 B 全文下载，直接复用已有 contexts.json")
    run_cmd.add_argument("--expansions", type=Path, default=None, help="可选可扩读章节池 JSON")
    run_cmd.add_argument("--passages", type=Path, default=None, help="可选独立原文校验 TSV")
    run_cmd.add_argument("--author-registry", type=Path, default=None, help="可选本地官方作者头衔核验名录 JSON")
    run_cmd.add_argument("--verify-authors-openalex", action="store_true", help="通过 OpenAlex API 远程核验施引作者公开指标")
    run_cmd.add_argument("--amendments", type=Path, default=None, help="可选人工复核修正附录 JSON")
    run_cmd.add_argument("--max-fragments", type=int, default=8, help="每条论文对最多保留的短引数")
    run_cmd.add_argument("--max-expansions", type=int, default=1, help="每条论文对最多扩读次数")
    online = run_cmd.add_mutually_exclusive_group()
    online.add_argument("--model", help="启用在线模型并显式指定调用名")
    online.add_argument("--live", action="store_true", help="启用 OPENAI_MODEL 指定的在线模型")
    run_cmd.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT, help="在线模型超时秒数")
    run_cmd.add_argument("--raw-responses", action="store_true", help="导出脱敏后的在线模型响应 JSONL")
    run_cmd.add_argument("--output", type=Path, required=True, help="新的独立运行归档目录")

    args = parser.parse_args()

    if args.command == "validate-config":
        try:
            load_config(args.config)
        except (OSError, ValueError) as error:
            print(f"配置校验失败：{error}", file=sys.stderr)
            return 1
        print(f"配置校验通过：{args.config}")
        return 0

    if args.command == "retrieve":
        try:
            config = load_config(args.config)
            verified = json.loads(args.seed_evidence.read_text(encoding="utf-8-sig"))
            if args.discover:
                config["seed_works"] = []
            result = collect(config, verified, args.output)
        except (OSError, ValueError, KeyError, TypeError) as error:
            print(f"学术检索失败：{error}", file=sys.stderr)
            return 1
        print(f"已保存 {result['works']} 篇代表作、{result['candidates']} 篇候选，使用 {result['requests']} 次请求：{args.output}")
        return 0

    if args.command == "locate":
        try:
            from . import fulltext

            works = json.loads(args.works.read_text(encoding="utf-8-sig"))
            candidates = json.loads(args.candidates.read_text(encoding="utf-8-sig"))
            result = fulltext.locate_citations(
                works,
                candidates,
                max_per_work=args.max_per_work,
                max_fragments=args.max_fragments,
            )
        except (OSError, ValueError) as error:
            print(f"全文定位失败：{error}", file=sys.stderr)
            return 1

        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        counts: dict[str, int] = {}
        for item in result["items"]:
            counts[item["status"]] = counts.get(item["status"], 0) + 1
        summary = "，".join(f"{status} {count}" for status, count in sorted(counts.items()))
        print(f"已写出 {args.out}（{len(result['items'])} 对：{summary}）")
        return 0

    if args.command == "report":
        try:
            bundle = assemble_report(
                run_dir=args.run_dir,
                input_path=args.input_path,
                works_path=args.works,
                candidates_path=args.candidates,
                contexts_path=args.contexts,
                evidence_path=args.evidence,
                search_process_path=args.search_process,
                assessment_events_path=args.assessment_events,
                amendments_path=args.amendments,
                output_dir=args.output,
                export_csv=not args.no_csv,
                secret_values=secrets,
            )
        except (OSError, ValueError, KeyError, TypeError) as error:
            print(redactor.text(f"报告汇总失败：{error}"), file=sys.stderr)
            return 1
        cov = bundle["coverage"]["items"]
        inc = sum(c["included_count"] for c in cov)
        flt = sum(c["filtered_count"] for c in cov)
        unk = sum(c["unknown_count"] for c in cov)
        print(
            redactor.text(
                f"已通过 v1.0 契约校验并生成报告：{bundle['report_html_path']}"
                f"（纳入 {inc}、过滤 {flt}、未知 {unk}）"
            )
        )
        return 0

    if args.command == "validate-run":
        try:
            check = validate_run_dir(args.run_dir, secret_values=secrets)
        except (OSError, ValueError) as error:
            print(redactor.text(f"运行目录校验异常：{error}"), file=sys.stderr)
            return 1
        if not check.ok:
            print(redactor.text(f"运行目录校验失败（{len(check.errors)} 项错误）："), file=sys.stderr)
            for err in check.errors:
                print(redactor.text(f"  - {err}"), file=sys.stderr)
            return 1
        counts = check.checked_counts
        print(
            redactor.text(
                f"运行目录校验通过（run_id={check.run_id}）："
                f"代表作 {counts.get('works', 0)}、候选 {counts.get('candidates', 0)}、"
                f"证据 {counts.get('evidence', 0)}、片段 {counts.get('fragments', 0)}、"
                f"事件 {counts.get('events', 0)}。"
            )
        )
        return 0

    if args.command == "run":
        if not math.isfinite(args.timeout) or args.timeout <= 0:
            print("参数错误：--timeout 必须为有限正数。", file=sys.stderr)
            return 1
        if args.raw_responses and not (args.live or args.model is not None):
            print("参数错误：--raw-responses 需要搭配 --live 或 --model 使用。", file=sys.stderr)
            return 1
        try:
            bundle = run_pipeline(
                config_path=args.config,
                seed_evidence_path=args.seed_evidence,
                output_dir=args.output,
                discover=args.discover,
                from_retrieval_dir=args.from_retrieval,
                reuse_contexts_path=args.reuse_contexts,
                expansions_path=args.expansions,
                passages_path=args.passages,
                author_registry_path=args.author_registry,
                verify_authors_openalex=args.verify_authors_openalex,
                amendments_path=args.amendments,
                max_fragments=args.max_fragments,
                max_expansions=args.max_expansions,
                live=args.live,
                model_name=args.model,
                timeout=args.timeout,
                raw_responses=args.raw_responses,
            )
        except (OSError, ValueError, KeyError, TypeError) as error:
            print(redactor.text(f"端到端运行失败：{error}"), file=sys.stderr)
            return 1
        cov = bundle["coverage"]["items"]
        inc = sum(c["included_count"] for c in cov)
        flt = sum(c["filtered_count"] for c in cov)
        unk = sum(c["unknown_count"] for c in cov)
        rem = bundle["budget_remaining"]
        print(
            redactor.text(
                f"端到端运行完成：{bundle['output_dir']}（纳入 {inc}、过滤 {flt}、未知 {unk}；"
                f"剩余预算 请求={rem['requests']}、模型={rem['model_calls']}）"
            )
        )
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
