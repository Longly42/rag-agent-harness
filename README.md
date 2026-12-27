# RAG Agent Harness 与可复现评测平台

自实现的 Agent 执行循环 + 可回放轨迹 + 任务集 / 打分器 / 对照实验台，用来回答一个问题：
**改动 harness 的哪一处，能让 RAG Agent 在多跳任务上变好多少。**

- 模型：DashScope（OpenAI 兼容接口，`qwen4-max`）
- 语言：Python 3.12
- 状态：Step 7 · 打分器（结果分 + 过程分 + 五类失败归因；Step 6 任务集 40 条已入库并校验）

## 目录结构

```
harness/          # Agent 核心
  config.py       # 读取 .env（LLM_API_KEY / LLM_BASE_URL / LLM_MODEL）
  llm.py          # 一次 chat 调用封装（content / tool_calls / usage）
  prompt.py       # 系统提示词 + 消息组装（v2）
  context.py      # 上下文策略：full / window / summary（不改原 transcript）
  profile.py      # yaml 配置档案加载（loop + context）
  loop.py         # ReAct 执行循环（步数/token 预算、提醒注入、循环检测、轨迹落盘）
  trace.py        # JSONL 轨迹写入 + 回放 + 摘要
  sandbox.py      # JSON Schema 子集校验 + 输出截断
  tools/          # 工具层
    base.py       # Tool 协议 + ToolResult(ok, content, meta)
    calc.py       # 安全算数（AST 白名单 + Decimal）
    finish.py     # 提交答案与引用（terminal）
    read_section.py  # 按 chunk_id 读整节
    search_docs.py   # 把 RAG 混合检索包成工具
    rag_worker.py / rag_client.py  # 常驻检索子进程（JSONL 协议）
    corpus_store.py / rag_paths.py # 语料索引与路径定位
  eval/           # 评测代码（目录名叫 eval 的 Python 关键字，所以放这里）
    scorers.py    # 打分器：结果分（关键词 / 引用 chunk+节级 / 拒答 / 必需工具）
                  #   + 过程分（步数 / token / 非法调用 / 重复调用）
                  #   + 五类失败归因（检索未召回 / 工具选错 / 参数错 / 不收敛 / 编造引用）
eval/             # 任务集（tasks.jsonl 40 条 + README 字段说明）
configs/          # 实验配置档案（baseline.yaml / window.yaml / summary.yaml）
scripts/          # 冒烟脚本（smoke_tools.py / smoke_run.py）
tests/            # pytest 单元测试
runs/<run_id>/    # 每次运行的 trace.jsonl（不入库）
docs/             # 设计与计划
```

## 快速开始（PowerShell）

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env    # 填入自己的 LLM_API_KEY（与 RAG 项目同名变量）

python -m harness.llm "用一句话介绍你自己"   # 冒烟：LLM 接入层
python scripts\smoke_tools.py                  # 冒烟：四个工具（会启动 RAG worker，首次约 30~45s）
pytest                                         # 单元测试（当前 124 passed）

python -m harness.loop "Django 里 SESSION_COOKIE_AGE 默认多少秒？"                    # 跑一条任务，落轨迹
python -m harness.loop "问题" --profile configs\window.yaml                            # 换配置档案（上下文策略）
python -m harness.trace replay runs\<run_id>                                          # 逐步回放
python scripts\smoke_run.py                                                           # 5 条冒烟题端到端（约 1~2 分钟）
```

> 检索桥默认指向同级目录 `..\rag-hybrid-retrieval-qa`（用它的 venv 跑检索模型），
> 可用 `RAG_PROJECT_ROOT` / `RAG_PYTHON` / `RAG_CORPUS_PATH` 覆盖。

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
