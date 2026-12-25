# RAG Agent Harness 与可复现评测平台

自实现的 Agent 执行循环 + 可回放轨迹 + 任务集 / 打分器 / 对照实验台，用来回答一个问题：
**改动 harness 的哪一处，能让 RAG Agent 在多跳任务上变好多少。**

- 模型：DashScope（OpenAI 兼容接口，`qwen4-max`）
- 语言：Python 3.12
- 状态：Step 1 · LLM 接入层（config + llm 封装，已实测 tool calling）

## 目录结构

```
harness/        # Agent 核心：loop、上下文组装、工具协议、沙箱、轨迹
  tools/        # search_docs / read_section / calc / finish
eval/           # 任务集、打分器、跑批、报表
configs/        # 实验配置（baseline / window / plan ...）
tests/          # pytest 单元测试
runs/           # 运行产物（trace / report），不入库
docs/           # 设计与计划
```

## 快速开始（PowerShell）

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env    # 填入自己的 LLM_API_KEY（与 RAG 项目同名变量）

python -m harness.llm "用一句话介绍你自己"   # 冒烟：打印回复与 token 用量
pytest                                        # 单元测试
```

## 里程碑

| 周 | 目标 | 验收（DoD） |
|---|---|---|
| W1 | 骨架 + loop + 3 工具 + trace + 5 条冒烟题 | 5 题端到端跑通；replay 可逐步回放；pytest 通过 |
| W2 | 40 条任务集 + scorer + runner + report + baseline | 一条命令出完整报告；人工抽检一致；基线数字定稿 |
| W3 | E1–E3 对照实验 + E4 改动日志 + 文档 | 实验表齐全；干净 venv 可复现；指标填实 |
| W4（可选） | 回放页 / Docker 沙箱 / Coding Agent 支线 | 能演示，且不影响主线交付 |

详细的模块规格、任务集设计、实验方案与风险应对见 [docs/PLAN.md](docs/PLAN.md)。

## 非目标（Non-goals）

- 不做通用 Agent 框架
- 不做多模型供应商
- 不做多 Agent 协作花样
- 不做长期记忆向量库
- 不做产品级前端
