"""Agent Loop：ReAct 风格执行循环 + 轨迹落盘。

一轮（step）：
  1. 预算检查（token 上限）
  2. 调 LLM（带 tools）；记录 latency / usage / content / reasoning
  3. 无 tool_calls → 模型没走 finish，按协议违规记 stop_reason="no_finish"
  4. 逐个执行 tool_calls：结果（含失败）都回填成 role=tool 的 observation
     - finish 且成功 → 终止
     - 同工具同参连续重复 REPEAT_LIMIT 次 → 判循环终止
  5. 写一步轨迹；停下或进入下一轮

命令行：
  python -m harness.loop "Django 登录后跳回登录页不报错，常见原因是什么？"
"""

from __future__ import annotations

import argparse
import json
import secrets
import sys
import time
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Any

from harness.config import ConfigError, Settings, get_settings
from harness.context import ContextConfig, build_context, context_stats
from harness.llm import LLMError, chat
from harness.prompt import PROMPT_VERSION, build_messages, system_prompt_sha256
from harness.tools import Toolbox, build_default_tools
from harness.tools.base import ToolResult
from harness.trace import TraceWriter, config_hash, now_iso

RUNS_DIR = Path(__file__).resolve().parents[1] / "runs"
REPEAT_LIMIT = 3  # 同工具同参连续调用达到这个次数，判为陷入循环


@dataclass(frozen=True)
class LoopConfig:
    max_steps: int = 8
    max_total_tokens: int = 40000
    temperature: float = 0.0
    max_tokens: int | None = None
    context: ContextConfig = ContextConfig()


@dataclass
class RunResult:
    run_id: str
    task_id: str | None
    finished: bool
    stop_reason: str
    answer: str = ""
    citations: list[str] = field(default_factory=list)
    steps: int = 0
    usage_total: dict[str, int] = field(
        default_factory=lambda: {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    )
    latency_ms: float = 0.0
    trace_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "task_id": self.task_id,
            "finished": self.finished,
            "stop_reason": self.stop_reason,
            "answer": self.answer,
            "citations": self.citations,
            "steps": self.steps,
            "usage_total": self.usage_total,
            "latency_ms": self.latency_ms,
            "trace_path": self.trace_path,
        }


def new_run_id() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + secrets.token_hex(3)


def _config_snapshot(settings: Settings, config: LoopConfig, toolbox: Toolbox) -> dict[str, Any]:
    return {
        "model": settings.model,
        "prompt_version": PROMPT_VERSION,
        "prompt_sha256": system_prompt_sha256(),
        "temperature": config.temperature,
        "max_tokens": config.max_tokens,
        "max_steps": config.max_steps,
        "max_total_tokens": config.max_total_tokens,
        "context": config.context.to_dict(),
        "tools": toolbox.names(),
    }


def run_task(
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
    """跑一条任务，返回结果；写轨迹时落到 runs/<run_id>/trace.jsonl。"""
    question = (question or "").strip()
    if not question:
        raise ValueError("question 不能为空")

    settings = settings or get_settings()
    toolbox = toolbox or build_default_tools()
    config = config or LoopConfig()
    if config.max_steps < 1:
        raise ValueError("max_steps 至少为 1")
    run_id = run_id or new_run_id()

    t_start = time.perf_counter()

    writer: TraceWriter | None = None
    trace_file: str | None = None
    if write_trace:
        path = Path(trace_path) if trace_path else RUNS_DIR / run_id / "trace.jsonl"
        writer = TraceWriter(path)
        trace_file = str(writer.path)

    snapshot = _config_snapshot(settings, config, toolbox)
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
                "tools": toolbox.names(),
            }
        )

    messages: list[dict[str, Any]] = build_messages(question)
    tool_specs = toolbox.specs()
    usage_total = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    finished = False
    stop_reason = ""
    answer = ""
    citations: list[str] = []
    steps = 0
    last_sig: tuple[str, str] | None = None
    repeat = 0

    try:
        for step in range(1, config.max_steps + 1):
            if usage_total["total_tokens"] >= config.max_total_tokens:
                stop_reason = "token_budget"
                break

            steps = step
            remaining_steps = config.max_steps - step + 1
            reminder: str | None = None
            if step > 1 and remaining_steps <= 2:
                reminder = (
                    f"[harness 提醒] 当前第 {step}/{config.max_steps} 步（剩余 {remaining_steps} 步）。"
                    "不要再调用检索类工具，请立即用 finish 提交已有结论与引用。"
                )
            elif step > 1 and usage_total["total_tokens"] >= 0.8 * config.max_total_tokens:
                reminder = (
                    f"[harness 提醒] token 预算即将用尽（已用 {usage_total['total_tokens']}/{config.max_total_tokens}）。"
                    "请立即用 finish 提交已有结论与引用。"
                )
            if reminder:
                messages.append({"role": "user", "content": reminder})

            # 按上下文策略生成「实际发送」的视图；messages 本身始终保留完整原文
            sent_messages = build_context(messages, config.context)
            ctx_info = context_stats(messages, sent_messages, config.context.strategy)

            t_llm = time.perf_counter()
            try:
                result = chat(
                    sent_messages,
                    tools=tool_specs,
                    temperature=config.temperature,
                    max_tokens=config.max_tokens,
                    settings=settings,
                )
            except LLMError as exc:
                llm_ms = (time.perf_counter() - t_llm) * 1000
                if writer:
                    writer.write(
                        {
                            "type": "step",
                            "step": step,
                            "ts": now_iso(),
                            "reminder": reminder,
                            "context": ctx_info,
                            "llm": {
                                "latency_ms": round(llm_ms, 1),
                                "usage": None,
                                "finish_reason": None,
                                "content": "",
                                "reasoning_content": None,
                                "error": str(exc),
                            },
                            "tool_calls": [],
                            "stop": "llm_error",
                        }
                    )
                stop_reason = "llm_error"
                break
            llm_ms = (time.perf_counter() - t_llm) * 1000

            usage = {
                "prompt_tokens": result.usage.prompt_tokens,
                "completion_tokens": result.usage.completion_tokens,
                "total_tokens": result.usage.total_tokens,
            }
            for key in usage_total:
                usage_total[key] += usage[key]

            assistant_msg: dict[str, Any] = {"role": "assistant", "content": result.content or ""}
            if result.tool_calls:
                assistant_msg["tool_calls"] = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.name, "arguments": tc.arguments},
                    }
                    for tc in result.tool_calls
                ]
            messages.append(assistant_msg)

            step_event: dict[str, Any] = {
                "type": "step",
                "step": step,
                "ts": now_iso(),
                "reminder": reminder,
                "context": ctx_info,
                "llm": {
                    "latency_ms": round(llm_ms, 1),
                    "usage": usage,
                    "finish_reason": result.finish_reason,
                    "content": result.content or "",
                    "reasoning_content": result.reasoning_content,
                    "error": None,
                },
                "tool_calls": [],
            }

            if not result.tool_calls:
                # 没调用任何工具就输出文本：不满足「必须 finish 提交」的协议
                answer = (result.content or "").strip()
                stop_reason = "no_finish"
                step_event["stop"] = stop_reason
                if writer:
                    writer.write(step_event)
                break

            terminal: ToolResult | None = None
            for tc in result.tool_calls:
                t_tool = time.perf_counter()
                tool_result = toolbox.execute(tc.name, tc.arguments)
                tool_ms = (time.perf_counter() - t_tool) * 1000

                # 失败也回填 observation，让模型自己看错误、改参数
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "name": tc.name,
                        "content": tool_result.content,
                    }
                )

                sig = (tc.name, tc.arguments)
                if sig == last_sig:
                    repeat += 1
                else:
                    last_sig, repeat = sig, 1

                try:
                    parsed_args: Any = json.loads(tc.arguments) if tc.arguments else {}
                    valid_args = isinstance(parsed_args, dict)
                except json.JSONDecodeError:
                    parsed_args = None
                    valid_args = False

                step_event["tool_calls"].append(
                    {
                        "id": tc.id,
                        "name": tc.name,
                        "arguments_raw": tc.arguments,
                        "arguments_parsed": parsed_args,
                        "valid_arguments": valid_args,
                        "tool_ms": round(tool_ms, 1),
                        "result": tool_result.to_dict(),
                        "observation_chars": len(tool_result.content),
                    }
                )

                tool = toolbox.get(tc.name)
                if tool is not None and tool.is_terminal and tool_result.ok:
                    terminal = tool_result

            if terminal is not None:
                finished = True
                answer = str(terminal.meta.get("answer", ""))
                citations = [str(c) for c in (terminal.meta.get("citations") or [])]
                stop_reason = "finish"
                step_event["stop"] = "finish"
            elif repeat >= REPEAT_LIMIT:
                stop_reason = "loop_detected"
                step_event["stop"] = stop_reason

            if writer:
                writer.write(step_event)
            if stop_reason:
                break
        else:
            stop_reason = "max_steps"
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
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m harness.loop", description="跑一条 Agent 任务")
    parser.add_argument("question")
    parser.add_argument("--task-id", default=None)
    parser.add_argument("--profile", default=None, help="配置档案 yaml，例如 configs/window.yaml")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--max-tokens", type=int, default=None)
    parser.add_argument("--token-budget", type=int, default=None)
    parser.add_argument("--no-trace", action="store_true", help="不写轨迹文件")
    args = parser.parse_args(argv)

    profile_name: str | None = None
    if args.profile:
        from harness.profile import ProfileError, load_profile

        try:
            profile = load_profile(args.profile)
        except ProfileError as exc:
            print(f"[error] {exc}", file=sys.stderr)
            return 1
        config = profile.loop
        profile_name = profile.name
    else:
        config = LoopConfig()

    overrides: dict[str, Any] = {}
    if args.max_steps is not None:
        overrides["max_steps"] = max(1, args.max_steps)
    if args.temperature is not None:
        overrides["temperature"] = args.temperature
    if args.max_tokens is not None:
        overrides["max_tokens"] = args.max_tokens
    if args.token_budget is not None:
        overrides["max_total_tokens"] = args.token_budget
    if overrides:
        config = replace(config, **overrides)

    try:
        result = run_task(
            args.question,
            task_id=args.task_id,
            config=config,
            write_trace=not args.no_trace,
            profile=profile_name,
        )
    except (ConfigError, ValueError) as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return 1

    print(
        f"finished={result.finished} stop={result.stop_reason} steps={result.steps} "
        f"tokens={result.usage_total['total_tokens']} latency={result.latency_ms:.0f}ms"
    )
    print("answer:", result.answer or "(empty)")
    print("citations:", ", ".join(result.citations) or "(none)")
    if result.trace_path:
        print("trace:", result.trace_path)
    return 0 if result.finished else 2


if __name__ == "__main__":
    raise SystemExit(main())
