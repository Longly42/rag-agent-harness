# agent harness

自己写的一个 RAG Agent 执行循环，外加围着它的一套东西：任务集、打分器、轨迹回放、对照实验配置。
目的很具体：改了 harness 的某处（上下文策略、控制策略、检索接法）之后，用同一套题量出来
**是变好还是变差、贵了多少**。

- 模型：DashScope `qwen4-max`（OpenAI 兼容接口），temperature=0
- Python 3.12
- 进度：step 0–11 已完成并离线验收（loop / 工具 / 上下文三策略 / 任务集 / 打分器 / 跑批 / 报表 / 抽检 / 批次对照）；step 12 E2 控制策略（`control: react | plan_execute | reflect`）、step 13 风控三件套（调用预算 / 熔断 / 工具权限确认）与 step 14 E3 固定 RAG 单次检索基线（`pipeline: fixed_rag`）已实现并单测覆盖；step 15 补齐 [docs/DESIGN.md](docs/DESIGN.md) 与 [docs/E4.md](docs/E4.md)；E2/E3 真实跑批需上游模型额度，本轮不烧 token，命令与配置已就绪；完整计划见 [docs/PLAN.md](docs/PLAN.md)

## 做到哪了

已完成（step 0–9）：

- LLM 封装、ReAct 循环（步数 / token 上限、循环检测、工具报错回传给模型）、
  四个工具（`search_docs` / `read_section` / `calc` / `finish`）、参数校验沙箱、JSONL 轨迹与回放
- 上下文三策略 `full` / `window` / `summary`，yaml 配置档案切换（换 profile 不改代码）
- 40 条任务集：multi_hop / compare / calc / unanswerable / fault_recovery 五类各 8 条，dev 30 / test 10
- 打分器 `harness/eval/scorers.py`：结果分 + 过程分 + 五类失败归因，另带 `aggregate` 汇总
- 跑批器 `harness/eval/runner.py`：按 profile 跑 `eval/tasks.jsonl`，断点续跑（`--resume`）、
  配置快照（config + tasks sha256 + prompt sha256，快照不一致拒绝续跑）、题级故障注入、
  逐题落 `results.jsonl` 与 `traces/<task_id>.jsonl`（单题异常也记一条，不拖垮整批）
- 报表 `harness/eval/report.py`：读批次目录、对每题轨迹调 `score_run` 打分，一条命令产出
  `report.json` + `report.md`（总览、按 kind、五类归因分布、逐题明细、失败题清单）

已完成并离线验收（step 10–15，2026-12-29/31）：

- step 10 人工抽检 `harness/eval/audit.py`、step 11 批次对照 `harness/eval/compare.py`
- **step 12 E2 控制策略**：`LoopConfig.control = react | plan_execute | reflect`（见下「E2 控制策略」）
- **step 13 风控三件套**：`CallBudget` 调用预算 / `CircuitBreaker` 批次熔断 / `PermissionPolicy` 工具权限确认（见下「风控三件套」）
- **step 14 E3 固定 RAG 单次检索基线**：`LoopConfig.pipeline = agent | fixed_rag`（见下「E3 固定 RAG 单次检索」），compare 增加 `--kind` 筛选
- **step 15 文档收尾**：`docs/DESIGN.md`（架构 / 关键决策 / 评测口径 / 实验矩阵）+ `docs/E4.md`（改动日志协议与模板）

接下来（都需要模型额度，本轮跳过）：

- E1 三组已在 12-29 跑过 dev 30 题（本机 `runs/batches/`，不入库）；E2 / E3 真实跑批与人工抽检待跑（工具与配置均已就绪）
- E4 两轮改动日志（协议与模板见 `docs/E4.md`）待跑

## 目录

```text
harness/
  config.py / llm.py / prompt.py    # .env 配置、chat 封装、系统提示词
  loop.py                           # ReAct 循环：预算、提醒注入、循环检测、落轨迹、控制策略（E2）
  fixed_rag.py                      # E3 固定 RAG 单次检索基线（一次检索 + 一次生成）
  guard.py                          # 风控三件套：CallBudget / CircuitBreaker / PermissionPolicy
  context.py / profile.py           # 上下文三策略 + yaml profile
  trace.py                          # JSONL 轨迹写入 / 回放 / 摘要
  sandbox.py                        # JSON Schema 子集校验 + 输出截断
  tools/
    base.py                         # Tool 协议 + ToolResult(ok, content, meta)
    search_docs.py / read_section.py  # 接 RAG 混合检索；按 chunk_id 读整节
    calc.py / finish.py             # AST 白名单算数；提交答案与引用（终止工具）
    rag_client.py / rag_worker.py   # 常驻检索子进程（用 RAG 项目的 venv 跑模型）
    corpus_store.py / rag_paths.py  # 语料索引、兄弟项目路径定位
  eval/scorers.py                   # 打分器（结果分 / 过程分 / 五类归因 / 汇总）
  eval/runner.py                    # 跑批器（断点续跑 / 配置快照 / 故障注入）
  eval/report.py                    # 报表（批次打分 -> report.json / report.md）
  eval/audit.py                     # 人工抽检（抽检单 + 人机一致率）
  eval/compare.py                   # 批次对照（多组 / 多轮均值与极差 / 相对基线变化）
eval/
  tasks.jsonl                       # 40 条任务
  README.md                         # 字段说明 + 故障注入约定
configs/                            # baseline / window / summary / e2-plan / e2-reflect / e3-fixed-rag.yaml
scripts/                            # smoke_tools.py / smoke_run.py
tests/                              # pytest（当前 179 passed）
runs/<run_id>/trace.jsonl           # 每次运行的轨迹（不入库）
runs/batches/<batch_id>/            # 跑批产物：meta.json / results.jsonl / traces/（不入库）
docs/PLAN.md                        # 模块规格、实验方案、排期
docs/DESIGN.md                      # 设计说明：分层、关键决策、评测口径、实验矩阵
docs/E4.md                          # E4 改动日志协议与模板（待跑）
```

目录名 `eval` 是 Python 关键字，不能当包名，所以评测代码放在 `harness/eval/`，数据仍在 `eval/`。

## 快速开始（PowerShell）

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env    # 填 LLM_API_KEY（变量名和 RAG 项目一样）

python -m harness.llm "用一句话介绍你自己"    # 冒烟：LLM 接入层
python scripts\smoke_tools.py                  # 冒烟：四个工具（会启动 RAG worker，首次约 30~45 秒）
pytest                                         # 单元测试

python -m harness.loop "Django 里 SESSION_COOKIE_AGE 默认多少秒？"          # 跑一题，落轨迹
python -m harness.loop "问题" --profile configs\window.yaml                 # 换配置档案
python -m harness.trace replay runs\<run_id>                                # 逐步回放
python scripts\smoke_run.py                                                 # 5 条冒烟题端到端（1~2 分钟）

# 跑批（批次默认落在 runs\batches\<profile>-<split>\）
python -m harness.eval.runner --profile configs\baseline.yaml --split dev --limit 2   # 先试 2 题
python -m harness.eval.runner --profile configs\baseline.yaml --split dev             # 跑完 dev 30 题
python -m harness.eval.runner --profile configs\baseline.yaml --split dev --resume    # 中断后续跑
python -m harness.eval.runner --profile configs\baseline.yaml --split test --batch-id baseline-test
python -m harness.eval.report --batch baseline-dev                                  # 出 report.json / report.md
```

批次目录里有 `meta.json`（配置快照 + 快照指纹 + 完成进度）、`results.jsonl`（逐题一行）、
`traces/<task_id>.jsonl`，出完报告后多 `report.json` / `report.md`。批次已存在时不带参数会直接报错；续跑前会核对快照（profile 参数 /
model / prompt sha256 / 任务集 sha256），任何一项变了都拒绝混跑，要新开 `--batch-id` 或 `--force`。
`fault_recovery` 题的故障注入由 runner 按题包装工具层完成（首次调用直接返回 `injected_fault`），
不依赖模型配合。

检索桥默认指向同级目录 `..\rag-hybrid-retrieval-qa`（借它的 venv 跑检索模型），
可以用 `RAG_PROJECT_ROOT` / `RAG_PYTHON` / `RAG_CORPUS_PATH` 覆盖。

## 对照实验（step11 起，E1–E3 共用）

多个批次的指标并排比，不重新调模型（只读各批次 `meta.json / results.jsonl / traces` 复算）：

```powershell
# E1 上下文策略：full（基线） vs window vs summary
.\\.venv\\Scripts\\python.exe -m harness.eval.compare --arm full=baseline-dev ^
    --arm window=window-dev --arm summary=summary-dev --base full --out runs\\compare\\e1

# 每组跑 3 轮取均值（批次 id 用逗号分隔）
.\\.venv\\Scripts\\python.exe -m harness.eval.compare --arm full=full-r1,full-r2,full-r3 ^
    --arm window=window-r1,window-r2,window-r3 --base full
```

- 输出 `compare.json` + `compare.md`：总览（各组 profile / context / 批次 / 题数）、指标对照表（多轮时给均值与跨轮极差 `max-min`）、**相对基线变化**（比率类给百分点 pp，数值类给绝对差 + 相对百分比）、E1 的 token 降幅 / 成功率 / 引用命中 / P50 时延专项表。
- `--kind multi_hop`（或逗号分隔多类）只统计指定任务类型，用于多跳专项对照（E3）。
- 公平性校验：所有批次必须同一任务集（`snapshot.tasks_sha256` 与 split 相同），同组内 profile / context / 模型必须一致，否则直接报错；跨组 model / prompt_sha256 不同不拒绝，但写进 warnings 并在报告顶部「⚠ 公平性提醒」标出。
- 指标口径完全复用 `harness.eval.report`（`aggregate`），`report.py` 一行未改。

### E2 控制策略（step12）

`configs/*.yaml` 的 `loop.control` 控制执行策略（默认 `react`，与之前行为一致；系统提示词不动，`prompt_sha256` 不变）：

| 值 | 行为 | 额外成本 |
| --- | --- | --- |
| `react` | 单步 ReAct：每步看 observation 再决定下一步 | 基线 |
| `plan_execute` | 进循环前先调一次**无工具** LLM 写 2~4 条执行计划，把计划（assistant）和一句 `[harness 计划]` 提示注入 messages 再进入 ReAct；计划调用计入 token 预算；计划调用失败只在轨迹记 `type=plan` 事件（`injected=false`）并退化为 react，不拦链路 | +1 次 LLM |
| `reflect` | 某步有工具失败（`ok=false`）且未终止时，下一步前注入 `[harness 反思]` 用户消息（列出失败工具与错误码，要求先分析原因再行动）；该步轨迹 step 事件多 `reflection` 字段 | 0 次 LLM（提示注入） |

- 轨迹：`run_start.config.control`、`run_end.llm_calls`（含计划调用）都落盘；`plan_execute` 多一条 `type=plan` 事件。
- 快照：`build_snapshot.loop` 新增 `control` 与 `max_llm_calls` 参与 config_hash —— **12-29 之前跑的旧批次快照没有这两个键**，续跑会报快照不一致，需新 `--batch-id` 或 `--force`；只读报表 / 对照不受影响。
- 配置档案：`configs/e2-plan.yaml`、`configs/e2-reflect.yaml`（context 固定 `full`，与 baseline 只差 control）。
- E2 三组对照（需模型额度，本轮未跑）：

```powershell
python -m harness.eval.runner --profile configs\baseline.yaml --split dev --batch-id e2-react-dev
python -m harness.eval.runner --profile configs\e2-plan.yaml --split dev --batch-id e2-plan-dev
python -m harness.eval.runner --profile configs\e2-reflect.yaml --split dev --batch-id e2-reflect-dev
python -m harness.eval.compare --arm react=e2-react-dev --arm plan=e2-plan-dev --arm reflect=e2-reflect-dev --base react --out runs\compare\e2
```

### E3 固定 RAG 单次检索（step14）

`configs/e3-fixed-rag.yaml` 把 `loop.pipeline` 设成 `fixed_rag`（默认 `agent` 是工具化多跳）。固定 RAG 不走工具循环：
harness 先固定做一次 `search_docs(query=问题, top_k=5)`，把检索结果拼进 user 消息，模型只调一次 LLM、
用 `finish` 提交答案与引用；不调 `read_section` / `calc`，检索失败也不重试。

- 轨迹与 loop 同构：`run_start → step → run_end`，单个 step 里记 `search_docs` + `finish` 两条 tool_call（`steps=1`，`llm_calls=1`），scorer / report / compare 口径不变。
- 提示词单独一份（`fixed_rag_v1`）：快照的 `prompt_version` / `prompt_sha256` 按 `pipeline` 切换，所以和 agent 组对照时 compare 会有一条 prompt 不同的公平性提醒（接法不同，属预期）。
- 快照：`build_snapshot.loop` 新增 `pipeline` 参与 config_hash —— 旧批次快照没有这个键，续跑同样要新 `--batch-id` 或 `--force`。
- 多跳专项 T1 对照（`--kind multi_hop` 只统计多跳题；需模型额度，本轮未跑）：

```powershell
python -m harness.eval.runner --profile configs\baseline.yaml --split dev --batch-id e3-agent-dev
python -m harness.eval.runner --profile configs\e3-fixed-rag.yaml --split dev --batch-id e3-fixed-dev
python -m harness.eval.compare --arm agent=e3-agent-dev --arm fixed=e3-fixed-dev --base agent --kind multi_hop --out runs\compare\e3
```

## 风控三件套（step13）

`harness/guard.py` 提供三个独立小件，分别接进 loop / runner / Toolbox；默认配置（0 / None）保持原行为不变：

| 件 | 类 | 接入 | 行为 |
| --- | --- | --- | --- |
| 调用预算 | `CallBudget` | `loop.run_task`：`LoopConfig.max_llm_calls`（默认 0 不限；CLI `--max-llm-calls N`） | 每次 LLM 调用前检查（`plan_execute` 的计划调用也算 1 次），用完以 `stop_reason=call_budget` 收尾并落轨迹；token 上限仍走 `max_total_tokens` → `token_budget`。`run_end.llm_calls` 记实际调用次数 |
| 熔断 | `CircuitBreaker` | `runner.run_batch(..., max_consecutive_errors=N)`（CLI `--max-consecutive-errors N`，默认 0 不熔断） | 连续 N 题系统级失败（`runner_exception` / `llm_error` / `internal_error` 或带 error 字段）就停批，剩余题不跑；`meta.json` 写 `aborted`、摘要 `stopped_early=true`，排查后 `--resume` 续跑。模型行为类结束（`no_finish` / `max_steps` / 预算超限）不算故障、不触发熔断 |
| 权限确认 | `PermissionPolicy` | `Toolbox(..., permission=policy)` / `build_default_tools(permission=policy)` | `allow` 白名单 + `requires_confirm` 工具集合 + `confirm(name, args)` 回调；无回调 / 回调返回 False / 回调异常一律拒绝，返回 `ToolResult(ok=False, error="permission_denied")` 并照常回填给模型；被拒绝的调用不会真的执行工具。`Tool.requires_confirm` 标记高危工具 |

```python
from harness.guard import PermissionPolicy
from harness.tools import build_default_tools

policy = PermissionPolicy(requires_confirm={"finish"}, confirm=lambda name, args: False)
toolbox = build_default_tools(permission=policy)   # finish 被拒绝：permission_denied
```

## 人工抽检（step10）

自动打分只能证明「关键词/引用/工具」这些可机检项，证明不了答案本身讲对了。baseline 定稿前用
`harness/eval/audit.py` 抽一部分题人工复判：

```powershell
.\\.venv\\Scripts\\python.exe -m harness.eval.audit --batch baseline-dev --sample 8
# 在 runs\batches\baseline-dev\audit_sheet.jsonl 里逐题填 verdict（pass|fail）和可选 note 后：
.\\.venv\\Scripts\\python.exe -m harness.eval.audit --batch baseline-dev --sample 8 --judgments runs\batches\baseline-dev\audit_sheet.jsonl
```

- **抽法确定性可复现**：所有失败题优先入样（失败多于 sample 时取报告顺序前 N 个）；名额没满就按 kind 分层、固定 seed 从通过题里补，同一批次同一 seed 抽出同一批。
- 产出：`audit_sheet.md`（逐题对照单：问题 / gold_answer / gold_chunks / 模型答案 / 引用 / 自动判分 / 轨迹路径）+ `audit_sheet.jsonl`（同内容，带空 `verdict`/`note` 可填）。
- 汇总（带 `--judgments`）：写 `audit.md`，给 **人机一致率**（只算已判题）与四格：都判通过 / 都判失败 / 自动漏判（自动 pass、人工 fail）/ 自动误判（自动 fail、人工 pass），以及分歧题的 qid、人工备注和原问题。人工判定文件里出现抽检单外的 task_id 或非法 verdict 会直接报错，不静默丢。

## 打分器与报表

跑完批次直接 `python -m harness.eval.report --batch <id>` 就会逐题打分并写出 `report.json` /
`report.md`（只读轨迹复算，不重新调模型）；也可以拿 `score_run` 对单条轨迹手动打分：

```python
import json
from pathlib import Path
from harness.eval import aggregate, score_run
from harness.trace import read_trace

tasks = {
    json.loads(line)["id"]: json.loads(line)
    for line in Path("eval/tasks.jsonl").read_text(encoding="utf-8").splitlines()
    if line.strip()
}
events = read_trace("runs/<run_id>")
score = score_run(tasks["t3-01"], events)
print(score["result"]["success"], score["primary_failure"])
```

`score_run(task, events)` 返回三块：

- `result`：`success`（0/1）、关键词命中与缺失、引用命中（chunk 级 + 节级）、是否拒答、
  编造引用列表、缺失的必需工具
- `process`：步数、工具调用数、工具错误数、非法调用数、重复调用数、注入故障数、token、时延
- `failures` / `primary_failure`：五类失败归因标签

判定口径（详见 `harness/eval/scorers.py` 顶部注释）：

- 正样本 success = 正常 finish + 关键词全覆盖 + 引用命中 gold chunk + 必需工具成功调用过 + 没有编造引用
- 负样本 success = 正常 finish + 明确拒答 + citations 为空
- 节级引用命中只作参考指标，不参与 success；重复调用只算「同工具同参、上一次还成功了」的再次调用，失败后的重试不算
- 五类失败：`retrieval_miss`（gold 没被任何检索结果带出来）、`wrong_tool`（必需工具没成功用过）、
  `bad_arguments`（非法或无效调用）、`non_convergence`（没有正常 finish）、
  `fabricated_citation`（引了本次运行没返回过的 chunk_id）。
  同时命中多个时，`primary_failure` 按 non_convergence > fabricated_citation > retrieval_miss >
  bad_arguments > wrong_tool 取第一个；五类都不沾的失败（比如关键词没答全）记 `None`，汇总里归入「未归类」

`aggregate(scores)` 把逐题结果压成汇总：成功率、引用命中率（chunk / 节级）、拒答正确率、工具成功率、
非法调用率、重复调用率、平均步数、平均 token、时延 P50、归因分布、按 kind 分组。

## 里程碑

| 阶段 | 目标 | 验收（DoD） |
|---|---|---|
| W1 | 骨架 + loop + 4 个工具 + trace + 5 条冒烟题 | 5 题端到端跑通；replay 可逐步回放；pytest 通过 |
| W2 | 40 条任务集 + scorer + runner + report + baseline | 一条命令出完整报告；人工抽检一致；基线数字定稿 |
| W3 | E1–E3 对照实验 + E4 改动日志 + 文档 | 实验表齐全；干净 venv 可复现；指标填实 |
| W4（可选） | 回放页 / Docker 沙箱 / Coding Agent 支线 | 能演示，不影响主线交付 |

模块规格、任务集设计、实验方案、风险应对见 [docs/PLAN.md](docs/PLAN.md)；设计说明见 [docs/DESIGN.md](docs/DESIGN.md)，任务字段见 [eval/README.md](eval/README.md)。

## 不做的

- 不做通用 Agent 框架
- 不做多模型供应商
- 不做多 Agent 协作花样
- 不做长期记忆向量库
- 不做产品级前端
