# 评测任务集（40 条）

`tasks.jsonl` 每行一个 JSON 对象，五类各 8 条：**dev 30（每类 6）/ held-out test 10（每类 2）**。

> 目录名 `eval` 是 Python 关键字，不能当包名；后续的打分器 / 跑批代码放在 `harness/eval/`，
> 任务数据仍以本目录的 `tasks.jsonl` 为准。

## 字段

| 字段 | 类型 | 说明 |
|---|---|---|
| `id` | str | 唯一编号：`t1` multi_hop / `t2` compare / `t3` calc / `t4` unanswerable / `t5` fault_recovery |
| `kind` | str | 五类之一：`multi_hop` 多跳、`compare` 对比归纳、`calc` 检索+计算、`unanswerable` 拒答、`fault_recovery` 故障恢复 |
| `split` | str | `dev` 或 `test`（test 留作最终报告，调参只看 dev） |
| `question` | str | 给 Agent 的问题原文 |
| `gold_answer` | str | 参考答案（人工依据语料撰写，供打分与抽检对照） |
| `gold_chunks` | list[str] | 支撑答案的 chunk_id；拒答题为空数组 |
| `answer_keywords` | list[str] | 自动判分关键词（小写、去空格后做子串匹配）；拒答题为空数组，改由拒答规则判定 |
| `required_tools` | list[str] | 除 `finish` 外，完成该题必须用到的工具（`calc` 类必须含 `calc`） |
| `max_steps` | int | 该题步数上限（跑批时覆盖 LoopConfig 默认值） |
| `negative` | bool | 是否为拒答题 |
| `fault` | object \| null | 仅 `fault_recovery`：`{"kind": "tool_error_once", "tool": "search_docs", "times": 1, "message": "..."}` |
| `notes` | str | 命题 / 判分备注 |

## 故障注入约定（给跑批器）

`fault.kind == "tool_error_once"`：跑批器在调用 `Toolbox.execute` 前拦截指定工具的前 `times` 次调用，
不真正执行，直接返回 `ToolResult(ok=False, content=fault.message, meta={"error": "injected_fault"})`；
该失败照常回填给模型，轨迹里 `tool_calls[*].result` 应能看到。拦截计数器按「每道题」重置。

## 覆盖

- **multi_hop**：答案必须综合 2 个 chunk（多为两个 Django 配置项，以及 v-show/v-if、列表推导式/生成器表达式）
- **compare**：概念对比（Python / Vue / Django 三类）
- **calc**：Django 配置默认值换算、占比、倍数；decimal 默认精度
- **unanswerable**：语料完全没有的主题（K8s PDB、tokio、Prometheus、gRPC、Spring Boot、间隙锁、BBR/CUBIC、HTTP/3）
- **fault_recovery**：首次 `search_docs` 注入一次超时失败，考重试与自愈

## 校验

`tests/test_tasks.py` 负责离线校验：条数 / 每类配比 / 字段类型 / gold_chunks 全部存在于语料 / 拒答题与故障题约束。
