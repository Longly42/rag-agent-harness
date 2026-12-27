"""轨迹（JSONL）与回放：每一步一行，写入即可回放。

事件类型：
  run_start  开头一行：run_id / task_id / question / config 快照 + config_hash / 工具列表
  step       每轮一步：LLM 调用信息（耗时、usage、content、reasoning、finish_reason、error）
             以及本轮全部 tool_calls 记录（原始/解析后的参数、是否合法、工具返回、耗时）
  run_end    结尾一行：finished / stop_reason / answer / citations / usage_total / latency_ms

命令行：
  python -m harness.trace replay runs/<run_id> [--full]
  python -m harness.trace summary runs/<run_id>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

TRACE_FILENAME = "trace.jsonl"


class TraceError(RuntimeError):
    """轨迹文件缺失或格式错误。"""


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="milliseconds")


def config_hash(config: dict[str, Any]) -> str:
    """配置快照的稳定指纹（键排序，不受字典顺序影响）。"""
    raw = json.dumps(config, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def prompt_hash(prompt: str) -> str:
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()


def resolve_trace_path(path: str | Path) -> Path:
    """传 runs/<run_id> 目录或 .../trace.jsonl 文件路径都可以。"""
    p = Path(path)
    if p.exists() and p.is_dir():
        return p / TRACE_FILENAME
    if p.suffix.lower() != ".jsonl":
        # 未以 .jsonl 结尾（通常是不存在的 run 目录）→ 当目录处理
        return p / TRACE_FILENAME
    return p


class TraceWriter:
    """逐行追加写；每行 flush，进程异常退出也不丢已完成的步骤。"""

    def __init__(self, path: str | Path):
        self.path = resolve_trace_path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = None

    def write(self, event: dict[str, Any]) -> None:
        if self._fh is None:
            self._fh = self.path.open("a", encoding="utf-8", newline="\n")
        self._fh.write(json.dumps(event, ensure_ascii=False, default=str) + "\n")
        self._fh.flush()

    def close(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None

    def __enter__(self) -> "TraceWriter":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


def read_trace(path: str | Path) -> list[dict[str, Any]]:
    p = resolve_trace_path(path)
    if not p.exists():
        raise TraceError(f"轨迹文件不存在：{p}")
    events: list[dict[str, Any]] = []
    with p.open(encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError as exc:
                raise TraceError(f"{p} 第 {lineno} 行不是合法 JSON：{exc}") from exc
            if not isinstance(event, dict):
                raise TraceError(f"{p} 第 {lineno} 行不是 JSON 对象")
            events.append(event)
    return events


def summarize_trace(events: list[dict[str, Any]]) -> dict[str, Any]:
    start = next((e for e in events if e.get("type") == "run_start"), {})
    end = next((e for e in reversed(events) if e.get("type") == "run_end"), None)
    steps = [e for e in events if e.get("type") == "step"]
    summary: dict[str, Any] = {
        "run_id": start.get("run_id"),
        "task_id": start.get("task_id"),
        "question": start.get("question"),
        "config_hash": start.get("config_hash"),
        "steps": len(steps),
        "complete": end is not None,
        "finished": bool(end and end.get("finished")),
        "stop_reason": end.get("stop_reason") if end else None,
        "answer": end.get("answer", "") if end else "",
        "citations": end.get("citations", []) if end else [],
        "usage_total": end.get("usage_total") if end else None,
        "latency_ms": end.get("latency_ms") if end else None,
    }
    return summary


def _clip(text: str, limit: int | None) -> str:
    if limit is None or len(text) <= limit:
        return text
    return text[:limit] + f"…(+{len(text) - limit} chars)"


def _block(text: str, limit: int | None) -> list[str]:
    if not text:
        return []
    clipped = _clip(text, limit)
    return clipped.splitlines() or [""]


def format_replay(events: list[dict[str, Any]], *, full: bool = False, preview_chars: int = 200) -> str:
    """把轨迹事件排成人能读的逐步回放。full=True 时不截断内容。"""
    lines: list[str] = []
    start = next((e for e in events if e.get("type") == "run_start"), None)
    end = next((e for e in reversed(events) if e.get("type") == "run_end"), None)

    if start:
        cfg = start.get("config") or {}
        lines.append(
            "[run_start] run={} task={} model={} config_hash={} prompt_sha={}".format(
                start.get("run_id"),
                start.get("task_id"),
                cfg.get("model"),
                str(start.get("config_hash", ""))[:8],
                str(cfg.get("prompt_sha256", ""))[:8],
            )
        )
        if start.get("question"):
            lines.append("  Q: " + _clip(str(start["question"]), None if full else preview_chars * 2))
    else:
        lines.append("[warn] 缺少 run_start，按剩余事件尽力回放")

    for event in events:
        if event.get("type") != "step":
            continue
        lines.append(f"[step {event.get('step')}]")
        if event.get("reminder"):
            lines.append("  reminder: " + str(event["reminder"]))
        ctx = event.get("context") or {}
        if ctx and ctx.get("strategy", "full") != "full":
            lines.append(
                "  context: strategy={} messages={}/{} chars={}/{}".format(
                    ctx.get("strategy"),
                    ctx.get("messages_sent"),
                    ctx.get("messages_full"),
                    ctx.get("chars_sent"),
                    ctx.get("chars_full"),
                )
            )
        llm = event.get("llm") or {}
        if llm.get("reasoning_content"):
            reasoning = " ".join(str(llm["reasoning_content"]).split())
            lines.append("  thinking: " + _clip(reasoning, None if full else 120))
        if llm.get("content"):
            lines.append("  assistant:")
            for row in _block(str(llm["content"]), None if full else 300):
                lines.append("    " + row)
        if llm.get("error"):
            lines.append("  llm_error: " + str(llm["error"]))
        elif llm.get("finish_reason"):
            lines.append(f"  finish_reason: {llm.get('finish_reason')}")
        usage = llm.get("usage") or {}
        if usage:
            lines.append(
                "  usage: prompt={} completion={} total={}".format(
                    usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0), usage.get("total_tokens", 0)
                )
            )

        for call in event.get("tool_calls") or []:
            args_raw = str(call.get("arguments_raw", ""))
            lines.append(f"  -> {call.get('name')}({_clip(args_raw, None if full else 300)})")
            result = call.get("result") or {}
            lines.append(
                "     ok={} tool_ms={} observation={} chars".format(
                    result.get("ok"), call.get("tool_ms"), call.get("observation_chars")
                )
            )
            meta = result.get("meta") or {}
            if meta.get("error"):
                lines.append(f"     error={meta.get('error')}")
            content = str(result.get("content", ""))
            for row in _block(content, None if full else preview_chars):
                lines.append("     | " + row)

    if end:
        lines.append(
            "[run_end] finished={} stop_reason={} steps={} tokens={} latency_ms={}".format(
                end.get("finished"),
                end.get("stop_reason"),
                end.get("steps"),
                (end.get("usage_total") or {}).get("total_tokens"),
                end.get("latency_ms"),
            )
        )
        if end.get("answer"):
            lines.append("  answer: " + _clip(" ".join(str(end["answer"]).split()), None if full else preview_chars * 2))
        citations = end.get("citations") or []
        lines.append("  citations: " + (", ".join(citations) if citations else "(none)"))
    else:
        lines.append("[run_end] 缺失：轨迹不完整（可能中途崩溃）")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m harness.trace", description="轨迹回放 / 摘要")
    sub = parser.add_subparsers(dest="cmd", required=True)

    replay_p = sub.add_parser("replay", help="逐步回放一条轨迹")
    replay_p.add_argument("path", help="runs/<run_id> 目录或 trace.jsonl 路径")
    replay_p.add_argument("--full", action="store_true", help="不截断任何内容")
    replay_p.add_argument("--preview-chars", type=int, default=200)

    summary_p = sub.add_parser("summary", help="输出 JSON 摘要")
    summary_p.add_argument("path")

    args = parser.parse_args(argv)
    try:
        events = read_trace(args.path)
    except TraceError as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return 1

    if args.cmd == "replay":
        print(format_replay(events, full=args.full, preview_chars=args.preview_chars))
    else:
        print(json.dumps(summarize_trace(events), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
