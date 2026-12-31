# agent harness 设计说明

## 1. 做什么

一个自实现的 ReAct 执行循环，加上围着它的任务集、打分器、轨迹回放与对照实验台。
要回答的问题很具体：改了 harness 的某处（上下文策略、控制策略、检索接法、prompt、预算）之后，
用同一套题量出来**成功率 / 引用命中变好还是变差，token 和时延贵了多少**。

不做：通用 Agent 框架、多模型供应商、多 Agent 协作、长期记忆向量库、产品级前端。
底料复用兄弟项目 `rag-hybrid-retrieval-qa` 的语料与检索链路（584 篇 / 16,869 chunk）。

## 2. 分层与数据流

```text
.env / 环境变量 → Settings（api_key / base_url / model）
configs/*.yaml  → Profile → LoopConfig（loop 参数 / control / pipeline / context 策略）

run_task（harness/loop.py，pipeline=agent）
  ├─ guard.CallBudget          单题 LLM 调用次数预算
  ├─ context.build_context     full / window / summary 生成发送视图
  ├─ llm.chat                  OpenAI 兼容接口，记 usage / latency / finish_reason
  ├─ tools.Toolbox             schema 校验 / 截断 / 异常兜底 / 权限 / 故障注入
  │    └─ search_docs / read_section / calc / finish
  │         └─ RagClient → rag_worker.py 子进程（RAG 项目的 venv 跑 bge 向量 + reranker）
  └─ trace.TraceWriter         trace.jsonl：run_start → step* → run_end

run_task 按 pipeline=fixed_rag 分发到 harness/fixed_rag.py（E3 基线：一次检索 + 一次生成，无循环）

eval/runner.py    按 profile 跑 eval/tasks.jsonl：断点续跑 + 配置快照 + 题级故障注入
                  → runs/batches/<id>/meta.json / results.jsonl / traces/<task_id>.jsonl
eval/scorers.py   score_run(task, trace) → result / process / failures；aggregate 汇总
eval/report.py    读批次 → 逐题打分 → report.json / report.md
eval/compare.py   多组 / 多轮批次并排比 → compare.json / compare.md
eval/audit.py     抽检单 + 人机一致率（人工填写 verdict）
```

## 3. 模块职责

| 文件 | 职责 | 关键约定 |
| --- | --- | --- |
| `harness/config.py` | 读 `.env` / 环境变量成 `Settings` | 缺 key 报错不泄露密钥 |
| `harness/llm.py` | `chat()` 封装：OpenAI 兼容调用，返回 content / tool_calls / usage | 异常统一转 `LLMError` 并对密钥脱敏 |
| `harness/prompt.py` | 系统提示词、消息组装、prompt_sha256 | agent 用 `v2`，fixed_rag 用 `fixed_rag_v1`，按 pipeline 取元信息 |
| `harness/context.py` | `full / window / summary` 三种发送视图（纯函数，不改入参） | 完整原文永远留在 loop 的 messages 和轨迹里 |
| `harness/loop.py` | ReAct 循环：预算、提醒注入、循环检测、落轨迹、control 策略、按 pipeline 分发 | `LoopConfig` 校验 `control` / `pipeline` / `max_llm_calls` |
| `harness/fixed_rag.py` | 固定 RAG 单次检索基线：一次 `search_docs(top_k=5)` + 一次生成 `finish` | 轨迹与 loop 同构，单个 step 记 search + finish 两条 tool_call |
| `harness/guard.py` | `CallBudget` / `CircuitBreaker` / `PermissionPolicy` | 默认 0 / None 即不限制，保持原行为 |
| `harness/profile.py` | yaml → `Profile(name, loop, context)` | 未知字段直接报 `ProfileError` |
| `harness/trace.py` | JSONL 轨迹写入 / 读取 / 回放 / 摘要 | 每步事件一行；`config_hash` 键排序 sha256 |
| `harness/sandbox.py` | JSON Schema 子集校验 + 输出截断 | 参数不合法/越界返回模型可读的错误 |
| `harness/tools/__init__.py` | `Toolbox`：解析、权限、校验、执行、截断 | 工具只写业务；`Toolbox.execute` 统一兜底 |
| `harness/tools/rag_client.py` / `rag_worker.py` | 常驻检索子进程，按行 JSON 通信 | 首次加载 ~20s 只付一次；JSON 协议只走 stdout |
| `harness/eval/scorers.py` | `score_run` + `aggregate` + 五类失败归因 | 只读轨迹与任务，不调模型 |
| `harness/eval/runner.py` | `run_batch`：快照、续跑、故障注入、连续异常熔断 | 快照不一致拒绝续跑，宁愿报错不混跑 |
| `harness/eval/report.py` | 批次打分渲染 | 指标口径全部来自 `scorers.aggregate` |
| `harness/eval/compare.py` | 多组对照、多轮均值与极差、`--kind` 筛选 | 同组 profile/context/任务集必须一致；跨组 model/prompt 不同只告警 |
| `harness/eval/audit.py` | 人工抽检单、判定校验、人机一致率 | 抽样确定性可复现（失败题优先 + 分层 + 固定 seed） |

## 4. 关键设计决策

**轨迹是唯一事实源。** `run_start / step / run_end` 写全每次 LLM 调用（usage、耗时、finish_reason、
reasoning）与每次工具调用（原始/解析参数、是否合法、结果、耗时）。scorer、report、compare、audit
都只消费 `(task, trace)`，换判分口径或做对照都不用重调模型。

**批次快照与 config_hash。** 每个批次 `meta.json` 存 `snapshot`：profile、model、prompt_version /
prompt_sha256、loop 参数（含 control / max_llm_calls / pipeline）、context、tools、tasks_sha256、
split。续跑和 `--force` 前核验快照指纹；不一致直接拒绝。代价是快照加字段后旧批次不能再 `--resume`
（只读报表 / 对照不受影响），换来的是不会把两套配置的结果混进同一个批次。

**工具协议收口在 Toolbox。** 参数 JSON 解析、权限确认、schema 校验、工具异常、输出截断都在这一层；
`Tool` 子类只写 `name / description / parameters / execute()`。新增工具只加一个文件，不动 loop。
`finish` 是唯一 `is_terminal` 工具，`loop` 见到成功 `finish` 就收尾。

**检索桥常驻子进程。** 向量模型 + cross-encoder 首次加载约 20 秒，每道题起一次进程不现实。
`RagClient` 用 RAG 项目的解释器拉起 `rag_worker.py`，stdin/stdout 按行 JSON 收发；
首次加载成本摊到一次启动，worker 的日志全部改道 stderr，避免污染协议通道。

**三条实验轴互相独立。** E1 只改 `context.strategy`，E2 只改 `loop.control`，E3 只改 `loop.pipeline`。
三者都进快照和 config_hash；对照时由 compare 的公平性校验兜底。

**风控默认零侵入。** `max_llm_calls=0` 不限、`max_consecutive_errors=0` 不熔断、`permission=None`
不校验权限，因此既有配置行为不变。批级熔断由 `runner.run_batch(max_consecutive_errors=N)` 的连续错误
计数实现（与 `CircuitBreaker` 同一语义）；模型行为类结束（`no_finish` / `max_steps` / 预算超限）不算系统故障。

**固定 RAG 单次检索。** E3 的对照基线不复用 Agent 循环：harness 先固定做一次 `search_docs(top_k=5)`，
把检索结果拼进 user 消息，模型只调一次 LLM、用 `finish` 提交答案与引用；不调 `read_section` /
`calc`，检索失败也不重试。轨迹格式与 loop 相同（一个 step，记 `search_docs` + `finish` 两条 tool_call），
所以 report / compare 的口径不变。

## 5. 打分口径

- **正样本 success** = 正常 `finish` + `answer_keywords` 全覆盖 + 引用命中 gold chunk（chunk 级）
  + `required_tools` 都成功调用过 + 没有编造引用（引用的 chunk_id 必须是本次运行工具返回过的）。
- **负样本 success** = 正常 `finish` + 明确拒答（命中拒答话术）+ `citations` 为空。
- **节级引用命中**只作参考指标，不参与 success。同一小节按 `(doc_id, title_path)` 判定。
- **重复调用**只算「同工具同参且上一次成功」的再次调用；失败后的重试（含故障注入后的自愈）不算。
- **五类失败归因**（只对 `success=False` 打标签）：`retrieval_miss` / `wrong_tool` / `bad_arguments`
  / `non_convergence` / `fabricated_citation`；多个命中时 `primary_failure` 按
  `non_convergence > fabricated_citation > retrieval_miss > bad_arguments > wrong_tool` 取第一个；
  五个都不沾的（如关键词没答全）归入「未归类」。
- **过程指标**：步数、工具调用数、工具成功率、非法调用率、重复调用率、注入故障数、token、时延 P50。

## 6. 实验矩阵与状态

| 实验 | 变量 | 配置 / 入口 | 状态 |
| --- | --- | --- | --- |
| E1 上下文策略 | `context.strategy`：full / window / summary | `configs/{baseline,window,summary}.yaml` | dev 30 题三组已实跑（本机 `runs/batches`，2026-12-29）：三组成功率 93.3%、引用命中 91.7% 一致；summary 平均 token 6700.5→6552.7（-2.2%）、P50 4345→4093 ms（-5.8%），差异很小 |
| E2 控制策略 | `loop.control`：react / plan_execute / reflect | `configs/{baseline,e2-plan,e2-reflect}.yaml` | 配置与离线单测就绪，真实跑批待额度 |
| E3 检索接法 | `loop.pipeline`：agent / fixed_rag（多跳专项 T1，`compare --kind multi_hop`） | `configs/{baseline,e3-fixed-rag}.yaml` | fixed_rag 基线代码与单测就绪（step14），真实跑批待额度 |
| E4 改动日志 | 单点改动前后的全量回归，至少两轮 | `docs/E4.md` 协议 + 模板 | 待额度（不得编造前后数字） |

**公平性约定**：所有对照必须同一任务集（`snapshot.tasks_sha256` 与 split 相同）；同组重复实验必须
同 profile / context / 模型；跨组 model 或 prompt_sha256 不同不拒绝，但在 compare 顶部「⚠ 公平性提醒」
标出。主张「主指标跑 3 轮取均值并报极差」——compare 支持一组多个批次，逐指标给均值与 `max-min`。

## 7. 已知限制

- **真实跑批依赖上游额度**：README 中 E2 / E3 命令与配置都已就绪，但 2026-12-29 之后 key 返回
  额度不足；本轮不烧 token，E2 / E3 / E4 无真实前后数字。
- **fixed_rag 只做一次检索**：输入仅为 `search_docs` 返回的 top-5 摘要，不读原文、不做 calc，
  检索失败直接 `search_failed` 收尾；它是对照基线，不追求最优效果。
- **summary 是抽取式截断**，不是模型摘要：旧步骤压成一条历史消息并保留出现过的 chunk_id，
  省 token 的幅度依赖 `keep_steps` 等阈值。
- **无并发控制**：runner 串行跑题；成本靠 token 上限、调用预算与熔断控制。
- **检索桥依赖兄弟项目**：默认找同级 `../rag-hybrid-retrieval-qa` 的 venv 与语料，可用
  `RAG_PROJECT_ROOT` / `RAG_PYTHON` / `RAG_CORPUS_PATH` 覆盖。
- **快照字段只增不减**：step12/13/14 依次给 `snapshot.loop` 加了 `control` / `max_llm_calls` /
  `pipeline`，更早的批次不能用新代码 `--resume`（只读 report / compare 不受影响）。
