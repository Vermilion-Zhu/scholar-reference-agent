# scholar-reference-agent

上海交通大学自然语言处理课程四人项目。系统将从指定授课老师的发表记录中选择代表作，检索后来引用这些论文的文献，从正文核查明确正面评价、方法采用、资源复用和后续扩展，并记录重要引用者的身份依据。

## 项目资料

- [作业原文](docs/自然语言处理_作业三_学者引用调研智能体.pdf)
- [参考网站调研](docs/source-research.md)
- [项目规划、模块接口与四人分工](docs/project-plan.md)
- [模块交接接口 v1.0](docs/interface-v1.md)
- [吴小宝老师的代表作与全文联调样本](docs/teacher-1-selection.md)
- [A 组首轮检索与 B 组交接](docs/group-b-handoff.md)
- [D 组集成、校验与中文报告说明](docs/group-d-handoff.md)

## 快速开始

在仓库根目录使用 Python 3.11 或更新版本。学术检索仅依赖 Python 标准库；全文定位额外使用 requests、pypdf、beautifulsoup4 和 tenacity。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e .
python -m scholar_reference_agent --help
python -m scholar_reference_agent validate-config examples/survey.example.json
python -m scholar_reference_agent validate-config examples/survey.xiaobao-wu.json
```

`validate-config` 校验输入文件的结构、时间窗口和调用预算。`survey.example.json` 是通用模板，`survey.xiaobao-wu.json` 是首轮真实调研输入。

运行以下命令可对两篇已核验代表作做后续施引检索。OpenAlex 为主来源，若 `scope.sources` 含 `semantic_scholar`，则匿名补查各代表作的首批结果。补查失败时保留主检索结果并记录原因。每次复跑使用新的输出目录。

```powershell
python -m scholar_reference_agent retrieve examples/survey.xiaobao-wu.json --seed-evidence examples/xiaobao-wu-seed-evidence.json --output runs/a-dual-source-rerun
```

命令生成 `works.json`、`candidates.json`、`process.json` 和 `input.json`。正文定位与引用判断由后续模块读取这些产物。

B 组可直接使用 A 的交接文件下载全文、缓存公开版本并定位引用。`--max-per-work` 对应每篇代表作的全文核查预算，超出预算的论文对记为 `not_checked_budget`。

```powershell
python -m scholar_reference_agent locate --works examples/handoff/a-dual-source-20261210-v1/works.json --candidates examples/handoff/a-dual-source-20261210-v1/candidates.json --out runs/b-fulltext-rerun/contexts.json --max-per-work 8
```

输出包含实际阅读版本、正文短引、引用标记、参考文献条目和页码或小节位置。下载缓存保存在 `.cache/fulltext/`，不会提交到仓库。

使用 `--discover` 可自动核对同名作者并筛选代表作。它读取已核验清单中的发表页面和身份线索，再用公开发表列表复核图谱结果。清单中的已核验论文可补足图谱缺失的作者 ID 或公开日期。

```powershell
python -m scholar_reference_agent retrieve examples/survey.xiaobao-wu.json --seed-evidence examples/xiaobao-wu-seed-evidence.json --discover --output runs/a-discovery-rerun
python -m unittest discover -s tests -v
```

[A 组自动筛选验收](docs/project-plan.md#a-组自动筛选验收)记录真实运行、候选筛选规则和产物。

### D 组集成、校验与中文报告

D 组提供三个子命令，支持从已有产物离线汇总报告、校验整个运行目录，或一键串联 A → B → C → D 端到端归档到全新的 `runs/<run_id>/`。

```powershell
# 1. 一键端到端运行（离线模型冒烟，可复用 A 检索与 B 全文快照或在线直跑）
python -m scholar_reference_agent run examples/survey.xiaobao-wu.json --seed-evidence examples/xiaobao-wu-seed-evidence.json --output runs/e2e-offline-demo

# 2. 使用真实在线模型（需先按 .env.example 配置 .env 或环境变量）并记录脱敏原始响应
python -m scholar_reference_agent run examples/survey.xiaobao-wu.json --seed-evidence examples/xiaobao-wu-seed-evidence.json --live --raw-responses --output runs/e2e-live-v1

# 3. 仅离线汇总已有 A/B/C 产物并生成 process.json、coverage.json、report.html 与 evidence.csv
python -m scholar_reference_agent report --run-dir runs/e2e-live-v1

# 4. 独立执行 interface-v1.0 完整契约与脱敏自检
python -m scholar_reference_agent validate-run runs/e2e-live-v1
```

可选参数：`--discover`（自动消歧筛选代表作）、`--from-retrieval <目录>`（复用历史 A 检索快照）、`--reuse-contexts <路径>`（复用历史 B 全文快照）、`--expansions <路径>` / `--passages <路径>`（接入扩读章节池与页文核对）、`--author-registry <路径>`（注入本地已核验官方作者头衔名录，模板见 `examples/author-registry.example.json`）、`--verify-authors-openalex`（通过 OpenAlex API 远程核验施引作者公开引用指标，计入共享请求预算）、`--amendments <路径>`（附带独立的人工核查修正附录，不改写原始系统输出）。

| 路径 | 用途 |
| --- | --- |
| `scholar_reference_agent/` | 命令行入口、配置读取、双源施引检索、全文定位、证据决策与集成报告 |
| `examples/survey.example.json` | 调研输入和预算示例 |
| `examples/author-registry.example.json` | 本地官方来源作者头衔核验名录模板 |
| `examples/amendments.example.json` | 人工复核修正附录模板 |
| `docs/` | 作业原文、调研、开发计划与各组交接文档 |

接入服务时可参照 `.env.example` 配置进程环境变量。真实密钥保存在本地。首次真实运行的提交材料应包含脱敏输入、原始报告、证据、过程记录和覆盖统计。
