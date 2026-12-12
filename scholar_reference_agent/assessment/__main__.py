"""Standalone C entry point. D can instead import assess_run and consume its three envelopes."""

import argparse
import json
import math
import os
import sys
from pathlib import Path

from ..config import OPENAI_SETTINGS, load_openai_settings
from . import Budget, assess_run
from .contexts import JsonContexts, read_document
from .models import DEFAULT_TIMEOUT, OfflineModel, OpenAICompatibleModel
from .redaction import Redactor


class RedactingParser(argparse.ArgumentParser):
    def __init__(self, redactor, **kwargs):
        super().__init__(**kwargs)
        self.redactor = redactor

    def _print_message(self, message, file=None):
        if message:
            super()._print_message(self.redactor.text(message), file)


def main() -> int:
    redactor = Redactor(os.environ.get("OPENAI_API_KEY", ""))
    try:
        settings = load_openai_settings()
        redactor = Redactor(settings.get("OPENAI_API_KEY", ""))
        run_cli(settings, redactor)
    except Exception as exc:
        print(redactor.text(f"模块 C 核查失败：{exc}"), file=sys.stderr)
        return 1
    return 0


def run_cli(settings, redactor):
    parser = RedactingParser(redactor, description="核查 B 的引用片段，导出 C 的证据和决策事件。")
    parser.add_argument("contexts", type=Path)
    parser.add_argument("--expansions", type=Path, help="人工核对的可扩读章节池")
    parser.add_argument("--passages", type=Path, help="独立按 PDF 页和章节抄录的原文 TSV")
    parser.add_argument("--works", type=Path)
    parser.add_argument("--candidates", type=Path)
    parser.add_argument("--output", type=Path, required=True, help="新的独立输出目录")
    parser.add_argument("--model-calls", type=int, required=True)
    parser.add_argument("--requests", type=int, default=0, help="D 交接的剩余数据请求预算")
    parser.add_argument("--max-expansions", type=int, default=1)
    online = parser.add_mutually_exclusive_group()
    online.add_argument("--model", help="启用在线模型，并指定调用名")
    online.add_argument("--live", action="store_true", help="启用 OPENAI_MODEL 指定的在线模型")
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT,
                        help="在线模型 socket 超时秒数（默认 %(default)s）")
    parser.add_argument("--raw-responses", action="store_true", help="导出已脱敏的在线响应 JSONL")
    args = parser.parse_args()
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout 必须为有限正数。")
    if args.output.exists():
        parser.error("请选择新的输出目录，以便保留原始运行记录。")
    live = args.live or args.model is not None
    if args.raw_responses and not live:
        parser.error("--raw-responses 需要 --live 或 --model。")
    raw_responses = [] if args.raw_responses else None
    if live:
        if args.model is not None:
            settings["OPENAI_MODEL"] = args.model
        missing = [name for name in OPENAI_SETTINGS if not settings.get(name, "").strip()]
        if missing:
            parser.error("请配置 " + "、".join(missing) + "。")
        model = OpenAICompatibleModel(settings["OPENAI_BASE_URL"], settings["OPENAI_MODEL"],
                                      settings["OPENAI_API_KEY"], timeout=args.timeout, raw_responses=raw_responses)
    else:
        model = OfflineModel()
    source = JsonContexts.load(args.contexts, args.expansions, passages=args.passages)
    run = assess_run(source, model, Budget(args.requests, args.model_calls),
                     max_expansions=args.max_expansions,
                     works=read_document(args.works) if args.works else None,
                     candidates=read_document(args.candidates) if args.candidates else None)
    args.output.mkdir(parents=True)
    for name, doc in (("evidence.json", run.evidence), ("assessment-events.json", run.events),
                      ("contexts.json", run.contexts)):
        (args.output / name).write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n",
                                       encoding="utf-8")
    if raw_responses is not None:
        with (args.output / "raw-responses.jsonl").open("w", encoding="utf-8") as audit:
            for row in raw_responses:
                audit.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(redactor.text(f"已导出 {len(run.evidence['items'])} 个论文对的判定：{args.output}"))
    failures = sum(e["outcome"] == "failed" for e in run.events["items"])
    if failures:
        print(redactor.text(f"事件账本记录了 {failures} 次失败，原因见 assessment-events.json。"))


if __name__ == "__main__":
    raise SystemExit(main())
