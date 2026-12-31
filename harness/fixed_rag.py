"""E3 固定 RAG 单次检索基线（step14）：一次检索 + 一次生成，不走 ReAct 工具循环。

和 Agent（pipeline=agent）的差别只在「接法」：
  - 检索由 harness 先固定做一次：search_docs(query=原问题, top_k=5)
  - 检索结果拼进 user 消息，模型只调用一次 LLM，用 finish 提交答案与引用
  - 没有第二轮工具调用，不调 read_section / calc，检索失败也不重试

轨迹格式与 loop 相同（run_start / step / run_end），所以 scorer / report / compare / audit
都能直接打分。只有一个 step 事件（1 次生成），tool_calls 记两条：search_docs + finish。

命令行经 `harness.loop` / `harness.eval.runner` 用 profile 切换，不单独提供入口。
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from harness.config import Settings, get_settings
from harness.llm import LLMError, chat
from harness.loop import RUNS_DIR, LoopConfig, RunResult, new_run_id
from harness.prompt import build_fixed_rag_messages, prompt_meta
from harness.tools import Toolbox, build_default_tools
from harness.tools.base import ToolResult
from harness.trace import TraceWriter, config_hash, now_iso

FIXED_TOP_K = 5   # 单次检索取回条数：对应原 RAG 的 top-5


def _tool_record(
    call_id: str,
    name: str,
    arguments_raw: str,
    arguments_parsed: Any,
    tool_ms: float,
    result: ToolResult,
) -> dict[str, Any]:
    return {
        "id": call_id,
        "name": name,
        "arguments_raw": arguments_raw,
        "arguments_parsed": arguments_parsed,
        "valid_arguments": isinstance(arguments_parsed, dict),
        "tool_ms": round(tool_ms, 1),
        "result": result.to_dict(),
        "observation_chars": len(result.content),
    }


def run_fixed_rag(
    question: str,
    *,
    task_id: str | None = None,
    toolbox: Toolbox | None = None,
    settings: Settings | None = None,
    config: LoopConfig | None = None,
    run_id: str | None = None,
    trace_path: str | Path | None = None,
    write_trace: bool = True,
    profile: str | None = None,
) -> RunResult:
    """固定 RAG 单次检索跑一题，返回与 run_task 同构的 RunResult 和轨迹。"""
    question = (question or "").strip()
    if not question:
        raise ValueError("question 不能为空")

    settings = settings or get_settings()
    toolbox = toolbox or build_default_tools()
    config = config or LoopConfig(pipeline="fixed_rag")
    run_id = run_id or new_run_id()

    t_start = time.perf_counter()

    writer: TraceWriter | None = None
    trace_file: str | None = None
    if write_trace:
        path = Path(trace_path) if trace_path else RUNS_DIR / run_id / "trace.jsonl"
        writer = TraceWriter(path)
        trace_file = str(writer.path)

    prompt_version, prompt_sha = prompt_meta("fixed_rag")
    snapshot = {
        "pipeline": "fixed_rag",
        "model": settings.model,
        "prompt_version": prompt_version,
        "prompt_sha256": prompt_sha,
        "temperature": config.temperature,
        "max_tokens": config.max_tokens,
        "top_k": FIXED_TOP_K,
        "tools": ["search_docs", "finish"],
    }
    if writer:
        writer.write(
            {
                "type": "run_start",
                "run_id": run_id,
                "task_id": task_id,
                "profile": profile,
                "started_at": now_iso(),
                "question": question,
                "config_hash": config_hash(snapshot),
                "config": snapshot,
                "tools": ["search_docs", "finish"],
            }
        )

    usage_total = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    llm_calls = 0
    finished = False
    stop_reason = ""
    answer = ""
    citations: list[str] = []
    steps = 0

    search_args = {"query": question, "top_k": FIXED_TOP_K}
    search_args_raw = json.dumps(search_args, ensure_ascii=False)
    step_event: dict[str, Any] = {
        "type": "step",
        "step": 1,
        "ts": now_iso(),
        "llm": {"latency_ms": 0.0, "usage": None, "finish_reason": None,
                "content": "", "reasoning_content": None, "error": None},
        "tool_calls": [],
    }

    try:
        steps = 1

        # 1) 固定检索一次（模型不参与选查询/条数）
        t_tool = time.perf_counter()
        search_result = toolbox.execute("search_docs", search_args)
        tool_ms = (time.perf_counter() - t_tool) * 1000
        step_event["tool_calls"].append(
            _tool_record("fixed-search-1", "search_docs", search_args_raw, search_args, tool_ms, search_result)
        )

        if not search_result.ok:
            # 固定 RAG 不重试：检索失败就到此为止
            stop_reason = "search_failed"
        else:
            # 2) 单次生成（只给 finish 工具）
            messages = build_fixed_rag_messages(question, search_result.content)
            finish_tool = toolbox.get("finish")
            tool_specs = [finish_tool.spec()] if finish_tool is not None else []
            llm_calls += 1
            t_llm = time.perf_counter()
            try:
                response = chat(
                    messages,
                    tools=tool_specs,
                    temperature=config.temperature,
                    max_tokens=config.max_tokens,
                    settings=settings,
                )
            except LLMError as exc:
                step_event["llm"] = {
                    "latency_ms": round((time.perf_counter() - t_llm) * 1000, 1),
                    "usage": None,
                    "finish_reason": None,
                    "content": "",
                    "reasoning_content": None,
                    "error": str(exc),
                }
                stop_reason = "llm_error"
            else:
                usage = {
                    "prompt_tokens": response.usage.prompt_tokens,
                    "completion_tokens": response.usage.completion_tokens,
                    "total_tokens": response.usage.total_tokens,
                }
                for key in usage_total:
                    usage_total[key] += usage[key]
                step_event["llm"] = {
                    "latency_ms": round((time.perf_counter() - t_llm) * 1000, 1),
                    "usage": usage,
                    "finish_reason": response.finish_reason,
                    "content": response.content or "",
                    "reasoning_content": response.reasoning_content,
                    "error": None,
                }

                for tc in response.tool_calls:
                    t_call = time.perf_counter()
                    call_result = toolbox.execute(tc.name, tc.arguments)
                    call_ms = (time.perf_counter() - t_call) * 1000
                    try:
                        parsed_args: Any = json.loads(tc.arguments) if tc.arguments else {}
                        valid_args = isinstance(parsed_args, dict)
                    except json.JSONDecodeError:
                        parsed_args, valid_args = None, False
                    step_event["tool_calls"].append(
                        {
                            "id": tc.id,
                            "name": tc.name,
                            "arguments_raw": tc.arguments,
                            "arguments_parsed": parsed_args,
                            "valid_arguments": valid_args,
                            "tool_ms": round(call_ms, 1),
                            "result": call_result.to_dict(),
                            "observation_chars": len(call_result.content),
                        }
                    )
                    tool = toolbox.get(tc.name)
                    if tool is not None and tool.is_terminal and call_result.ok:
                        finished = True
                        answer = str(call_result.meta.get("answer", ""))
                        citations = [str(c) for c in (call_result.meta.get("citations") or [])]
                        stop_reason = "finish"

                if not finished:
                    answer = (response.content or "").strip()
                    stop_reason = "no_finish"

        step_event["stop"] = stop_reason
        if writer:
            writer.write(step_event)
    except Exception:
        stop_reason = stop_reason or "internal_error"
        raise
    finally:
        latency_ms = (time.perf_counter() - t_start) * 1000
        stop_reason = stop_reason or "unknown"
        if writer:
            writer.write(
                {
                    "type": "run_end",
                    "run_id": run_id,
                    "task_id": task_id,
                    "ended_at": now_iso(),
                    "finished": finished,
                    "stop_reason": stop_reason,
                    "steps": steps,
                    "answer": answer,
                    "citations": citations,
                    "usage_total": usage_total,
                    "llm_calls": llm_calls,
                    "latency_ms": round(latency_ms, 1),
                }
            )
            writer.close()

    return RunResult(
        run_id=run_id,
        task_id=task_id,
        finished=finished,
        stop_reason=stop_reason,
        answer=answer,
        citations=citations,
        steps=steps,
        usage_total=usage_total,
        latency_ms=round(latency_ms, 1),
        trace_path=trace_file,
        llm_calls=llm_calls,
    )
