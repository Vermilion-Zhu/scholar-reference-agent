# 模块 C 离线样本

在仓库根目录运行以下命令。每次使用新的输出目录。

```powershell
python -m scholar_reference_agent.assessment examples/module-c/contexts.json --expansions examples/module-c/expansions.json --passages examples/module-c/source-passages.tsv --model-calls 3 --requests 100 --output runs/module-c-offline
python -m unittest discover -s tests -v
```

输入和输出使用接口 v1.0。初始 `contexts.json` 有两个论文对，每对一段。
`expansions.json` 沿用 B 的格式，按论文对和章节提供扩读片段。模型在初判时只看到可请求的章节名。
`source-passages.tsv` 是人工核对正式 PDF 后按版本 URL、物理页、章节摘录的文本，拼接了版面断行。
S3 的初始片段取自第 5 页 §4.3。扩读池将第 7 页 §6.1 在该物理页上的正文整体作为一个输入片段。C 从章节开头定位定性比较的设置（20 Newsgroups，20 个主题），再从同一段 FASTopic 评价中取出正评和局限的短引。短引须逐字出现在对应版本和位置的原文中。断行连字已还原。
MRAG 的片段取自第 9 页 Limitations，参考文献指向 AntiLeakBench 的 2024 年预印本。
[S3 正式 PDF](https://aclanthology.org/2025.acl-long.32.pdf) · [MRAG 正式 PDF](https://aclanthology.org/2025.findings-emnlp.167.pdf#page=9)

## 真实模型冒烟

在仓库根目录的 `.env` 中填写 `OPENAI_BASE_URL=https://models.sjtu.edu.cn/api/v1`、本地密钥 `OPENAI_API_KEY` 和模型调用名 `OPENAI_MODEL`。DeepSeek V4 Flash 可填 `deepseek-chat` 或 `deepseek-reasoner`，Qwen3.8-27B 可填 `qwen` 或 `qwen3.8-27b`。已有进程环境变量优先，包括空值。`.env` 使用 UTF-8，每行写一个 `键=值`，值可以用成对的单引号或双引号包住。

```powershell
python -m scholar_reference_agent.assessment examples/module-c/contexts.json --expansions examples/module-c/expansions.json --passages examples/module-c/source-passages.tsv --live --model-calls 3 --raw-responses --output runs/live-smoke/module-c
```

输出目录包含 `evidence.json`、`assessment-events.json`、`contexts.json` 和 `raw-responses.jsonl`。JSONL 每次调用一行，保留脱敏后的响应正文、HTTP 状态和失败信息。重跑需使用新的输出目录。

## 对接 B 和 D

- B 可直接传入正式 `contexts.json`。默认使用 B 的版本、定位和上下文校验短引。提供独立页文时，还会用页文检查 B 输入的位置。其他扩读实现可提供 `ContextSource` 协议中的 `records`、`sections` 和 `expand`，对同一论文对的已知版本返回新片段。
- D 可调用 `assess_run(source, model, budget, works=works, candidates=candidates)`，其中后两个参数是 A 的 v1 文档。提供候选时会检查每个论文对恰有一条正文状态。调用前扣减 D 传入的共享预算，失败调用也计数。离线扩读使用本地文本，仅复判消耗一次模型预算。
- **D 回查 `evidence.fragment_ids` 必须消费同一运行中 C 输出的 `contexts.json` 快照。** 快照保留 B 原始片段和扩读内容。C 选出更短的引文时，为它分配运行内唯一 ID，原样继承父片段的版本、正文、页码、章节及参考文献。评价和适用条件都能按 ID 找到。统计单位始终是论文对。
- D 按 `target_work_id` 分组，从 `evidence.json` 的 `decision == "unknown"` 直接计 `unknown_count`。全文尝试、取得、定位三项各按 v1 定义的正文状态集合计数，使用 C 快照的 `status`（对应证据的 `context_status`）。v1 的证据记录没有独立的 `reason` 字段。对人可读的未知原因在 `assessment`，对应 `stop` 事件的 `trigger` 通过 `artifact_refs` 关联同一条证据；B 的正文处理说明保存在快照的 `detail`。
- `assessment-events.json` 保存 C 的事件供 D 合并到 `process.json`。扩读事件的 `detail` 记录目标章节和调用前后预算，`metrics.model_calls_used` 是该事件实际消耗，`budget_remaining` 记录动作后的余额。
- 单对默认最多扩读一次。初判后仍需补查、但预算或扩读次数耗尽时，保留已确认的片段和标签，最终判定为 `unknown`。尚未轮到的论文对保留 B 的正文状态。所有评价归属于施引论文团队，`author_checks: []` 表示本次没有独立核验身份或头衔。
- 默认的 `OfflineModel` 依靠英语分句、谓词和原文条件生成候选判断。在线可用 `--live` 读取 `OPENAI_MODEL`，也可用 `--model 模型调用名` 显式指定。两种客户端共用锚点与归属判定。`finding` 可为 `null` 或描述对象，对象中 `object`、`metric`、`direction` 为非空字符串，可选的 `finding.conditions` 为字符串或 `null`。提案顶层的 `conditions` 仍是原文锚点数组。字段类型错误会使该论文对进入 `unknown`。标签被纠正或触及个人背书时，采用校验器的团队表述。
- 离线回放旧版字符串描述时，在解析归档响应后对每条提案调用 `scholar_reference_agent.assessment.models.archived_claim`，再交给评估器。该转换保留旧文案，仍需通过原文和归属校验。
- 已定位正文且核查完所有待查章节时，成功返回的空提案记为 `filtered`。复判撤回此前的实质支持判断时，记为 `unknown`，并在账本记录原因。
- 在线客户端统一要求 HTTPS，拒绝重定向。响应可以是 JSON 对象文本或完整的单个代码围栏（允许省略语言标签）。超时、HTTP 错误、非法 JSON、锚点或目标归属校验失败，都只将当前论文对记为 `unknown`。该次调用记录 `outcome: failed` 和实际扣减的 1 次模型预算；后续论文对继续处理。模型调用总消耗等于所有事件的 `metrics.model_calls_used` 之和。
- 短引须在父片段的同一段落内唯一定位，纯排版空白差异会还原成原文子串。独立页文 TSV 中 PDF 按 URL、页码、章节匹配；HTML 允许 `page` 留空，并使用 `paragraph` 列按 URL、章节、段落核对。
- 每轮仍缺少实质用途证据时，若模型未指定补查章节，C 依次优先选择结果/评价/比较、讨论/分析、方法/实验，最后按来源顺序逐节核查。尚有未读章节且已达扩读或预算上限时，C 记录未覆盖章节并输出 `unknown`。每对的章节索引异常单独记为零模型成本的失败事件。复判返回全部可见正文的完整结论集，可以撤回先前判断。v1 中已完成扩展的标签为 `extension`。
- D 可通过 `author_verifier` 注入独立的官方资料查询。它接收候选施引论文的署名对象，返回 `IdentityRecord` 序列、空序列（查无材料）或 `None`（跳过）。署名、共同 ID 及公开出处支持身份和头衔时记录 `verified`；查无依据保留 `unverified`，证据冲突或同名难以区分时记录 `ambiguous`。该接口及数据类型在 `scholar_reference_agent.assessment.authors` 中。
- 本地资料使用纯本地查询函数。远程 JSON 来源使用 `RemoteAuthorVerifier(url_for, decode)`，回调分别选择 URL 和解析响应，HTTP 请求统一走共享 HTTPS 传输并在发送前扣减请求余额。D 从 `resolve_author` 事件读取 `metrics.requests_used` 与该次核验后的 `budget_remaining`。本地匹配与预算耗尽跳过的网络请求均记零成本。
