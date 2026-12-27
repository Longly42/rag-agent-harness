# 项目规划：RAG Agent Harness 与可复现评测平台

## 1. 定位与边界

一句话：一个自实现、可回放的 Agent 执行循环，加上围绕它的任务集、打分器与对照实验台。

- 做：loop / 工具协议 / 上下文策略 / 沙箱 / 轨迹 / 任务集 / scorer / 实验配置 / 报表
- 不做：通用 Agent 框架、多模型供应商、多 Agent 花活、长期记忆向量库、产品级前端
- 底料复用：已有 RAG 项目（584 篇 / 16,869 chunk 语料与检索链路、120 题评测集）、固定种子 + 版本快照的评测习惯

## 2. 模块规格与验收

| 模块 | 文件 | 职责 | 验收 |
|---|---|---|---|
| LLM 封装 | `harness/llm.py` | 重试、token 记账、seed、原始响应落盘 | 调用失败可重试；token 可统计 |
| Agent Loop | `harness/loop.py` | ReAct 循环、步数/token 上限、停止条件、错误回传 | 错误参数能触发模型自我修复 |
| 上下文组装 | `harness/prompt.py` | 系统提示 + full / window / summary 三策略 | 换 profile 即切换，其余代码不动 |
| 工具协议 | `harness/tools/` | 统一 `name / description / json_schema / execute() → {ok, content, meta}` | 新增工具只加一个文件，不改 loop |
| 工具集 | `harness/tools/` | `search_docs`（包现有检索）、`read_section`、`calc`（AST 白名单）、`finish` | 每个工具独立可测 |
| 沙箱 | `harness/sandbox.py` | 参数 schema 校验、超时、白名单、输出截断 | 超时/越权调用被拦截 |
| 轨迹 | `harness/trace.py` | 每步一行 JSONL；replay 按记录回放 | replay 能逐步打印完整对话 |
| 任务集 | `eval/tasks.jsonl` | 40 条（dev 30 / held-out 10） | gold_chunks 可在语料反查 |
| 打分器 | `eval/scorers.py` | 结果分 + 过程分 + 五类失败归因 | 单测覆盖各判分分支 |
| 跑批 | `eval/runner.py` | 断点续跑、config 快照（config + tasks hash + prompt sha256） | 中断后续跑不重复计费 |
| 报表 | `eval/report.py` | `report.json` / `report.md` | 一条命令产出报告 |

轨迹字段：run_id / task_id / step / config_hash / 工具名 + 参数 + 是否合法 / token / 耗时 / observation 长度 / stop_reason。

评测指标：任务完成率、引用命中率（chunk / 节级）、工具调用成功率、非法调用率、平均步数、重复调用率、平均 token、时延 P50、拒答正确率、可复现率；失败归因五类：检索未召回 / 工具选错 / 参数错 / 不收敛 / 编造引用。

## 3. 任务集（40 条）

沿用现有 584 篇语料，五类各 8 条，共 40 条（每类 6 dev + 2 test：dev 30 / held-out 10）。每条含 `gold_answer`、`gold_chunks`、`answer_keywords`、必需工具、最大步数；字段说明见 `eval/README.md`。

| 类型 | 练什么 | 举例 |
|---|---|---|
| T1 多跳 | 两个来源才能答 | Django 的 X 配置和 Vue 的 Y 默认值分别是什么，谁更严格 |
| T2 对比归纳 | 检索 + 归纳 | 比较两处错误码含义差异 |
| T3 计算 | 检索后计算 | 查 API 单次开销，算 N 次总成本 |
| T4 不可答 | 应明确拒答 | 语料没有的库版本问题 |
| T5 故障恢复 | 工具报错后自愈 | 故意传错参数、不存在的文档 id |

## 4. 对照实验

- E1 上下文策略：full vs window vs summary（token 降幅 vs 完成率）
- E2 控制策略：单步 ReAct vs Plan-then-Execute vs 工具出错后加一次 reflect
- E3 接法对比：原固定 RAG 单次检索 vs Agent 工具化多跳（多跳专项 T1）
- E4 改动日志：badcase → 归因 → 只改一处 → 全量回归 → 记前后数字（至少两轮）

要求：temperature=0 + 固定 seed，主指标跑 3 次取均值并报波动。

## 5. 排期（按每周 15–20 小时）

| 周 | 做什么 | DoD |
|---|---|---|
| W1 | 骨架 + loop + 3 工具 + trace + 5 条冒烟题 | 5 题端到端跑通；replay 可回放；pytest 通过 |
| W2 | 40 题任务集 + scorer + runner + report + baseline | 一条命令出完整报告；人工抽检一致；基线数字定稿 |
| W3 | E1–E3 配置跑批 + E4 两轮改动 + README / DESIGN | 实验表齐全；干净 venv 可复现；指标填实 |
| W4（可选，超时不做） | FastAPI 回放页 / Docker 沙箱 / Coding Agent 支线 | 能演示，不影响主线交付 |

## 6. 风险与应对

- 任务集难产 → 先从 120 题里挑需要跨文档的改写成 T1，每类先 6 条再补
- 模型输出翻转 → temp=0 + seed + 3 次均值，把翻转率本身当指标报
- 成本与时延 → 开发用小样本集，跑批并发 2–4，LLM 响应按 prompt hash 缓存
- 范围膨胀 → Non-goals 贴在 README，每周只认 DoD
- 沙箱安全 → subprocess 白名单 + 超时 + 输出截断；`calc` 用 AST 白名单，不用 eval
