# D 组交接 · 集成校验、中文报告与端到端复现

本文件记录组员 D 的实现范围、契约校验规则、命令行入口与复现说明，对应 `docs/interface-v1.md` 中“D · 过程、预算与报告”约定。

## 模块结构

| 文件 | 职责 |
| --- | --- |
| `scholar_reference_agent/reporting.py` | 全量 `interface-v1.0` 契约校验（`validate_run_artifacts`）、四阶段事件归并（`merge_process_events` / `build_fulltext_events`）、覆盖统计计算（`compute_coverage`）、中文单文件 HTML 报告渲染（`render_report_html`）与 UTF-8 BOM CSV 证据表导出（`export_evidence_csv`）。 |
| `scholar_reference_agent/pipeline.py` | 端到端串联 A → B → C → D（`run_pipeline`）、离线产物汇总（`assemble_report`）、运行目录体检（`validate_run_dir`）、本地权威作者名录核验器（`load_author_registry`）与 OpenAlex 公开作者指标远程核验器（`build_openalex_author_verifier`）。 |
| `scholar_reference_agent/__main__.py` | 集成 `report`、`validate-run`、`run` 三个新子命令，保留原有的 `validate-config`、`retrieve`、`locate`。 |
| `tests/test_reporting_and_pipeline.py` | 离线单元测试，覆盖统计口径、契约违背拦截、报告 `[E###]` 完整性、克制表述检查、脱敏拦截、作者核验以及真实 A+B 双源快照的端到端穿透。 |

## 核心契约与防错设计

1. **严格消费 C 的 `contexts.json` 快照**：D 在校验 `evidence.fragment_ids` 与渲染原文短引时，严格读取同一次运行中模块 C 输出的 `contexts.json`（包含 B 原始片段与 C 扩读/裁剪后的新 `fragment_id`）。
2. **主外键与统计分母校验**：
   - `input.json`、`works.json`、`candidates.json`、`contexts.json`、`evidence.json`、`process.json`、`coverage.json` 必须共享同一 `run_id` 且符合 `schema_version = "1.0"`。
   - `candidates.json`、`contexts.json`、`evidence.json` 按 `(target_work_id, citing_work_id)` 一一精确匹配且无重复；`evidence_id`、`fragment_id`、`event_id` 整次运行全局唯一。
   - 仅当 `context_status == "located"` 时允许 `decision` 为 `included` 或 `filtered`，且 `fragment_ids` 非空；`decision == "included"` 至少具备一项正向支持标签。
   - `coverage.json` 严格按论文对口径计算，强制断言 `included_count + filtered_count + unknown_count == candidate_count`。
   - `report.html` 反向扫描全部 `[E###]` 引用，拦截任何不存在的幻觉编号，并确保所有 `included` 证据均已在报告中呈现。
   - 全产物扫描已配置的 `OPENAI_API_KEY` 与常见明文密钥模式，防止凭据泄露。
3. **表述克制约束**：
   - 仅含 `resource_reuse`（不含 `method_adoption` / `extension`）的论文对单独归类为资源/数据集复用，不表述为采用原方法。
   - `author_checks` 中已核验的知名学者必须附公开可回查来源，报告中统一表述为“参与署名的研究团队”，不自动等同于学者个人显性评价。
   - 未知条目按 `located`（证据不足/预算上限）、`citation_not_located`、`full_text_unavailable`、`parse_failed`、`not_checked_budget` 分开列示，并明确标注“本次结论严格限定于本次实际核查材料”。
   - 人工复核意见仅通过 `--amendments` 以独立附录呈现，绝不改写原始系统输出。

## 常用复现命令

```powershell
# 端到端全流程（真实在线模型）
python -m scholar_reference_agent run examples/survey.xiaobao-wu.json --seed-evidence examples/xiaobao-wu-seed-evidence.json --live --raw-responses --output runs/e2e-live-v1

# 复用已归档的 A 检索与 B 全文快照，仅在线重跑 C + D（适合网络波动或课堂演示复现）
python -m scholar_reference_agent run --from-retrieval examples/handoff/a-dual-source-20261210-v1 --reuse-contexts <已修复边界的contexts.json> --live --raw-responses --output runs/e2e-live-replay

# 对已有目录重新汇总报告与统计（可附加人工修正附录）
python -m scholar_reference_agent report --run-dir runs/e2e-live-v1 --amendments examples/amendments.example.json --output runs/e2e-live-v1-with-amendments

# 提交前执行全目录契约与脱敏自检
python -m scholar_reference_agent validate-run runs/e2e-live-v1
```
