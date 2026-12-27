"""上下文策略：full / window / summary（E1 实验的基础）。

约定：
  - loop 里维护的 messages 永远是**完整原文**（轨迹、审计都用它）；
  - 每次调 LLM 前，build_context() 按策略产出「实际发送」的视图，不改原列表。

三种策略：
  full     全量发送，不做压缩（基线）
  window   保留 system+问题+最近 keep_steps 步完整内容；更早步骤的 tool observation 截成短摘要
  summary  保留 system+问题+最近 keep_steps 步完整内容；更早步骤压成一条【历史摘要】user 消息，
           并在摘要里保留已出现过的 chunk_id 清单（引用线索不丢）
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

STRATEGIES = ("full", "window", "summary")

_CHUNK_ID_RE = re.compile(r"chunk_id[:：]\s*([^\s（(，,。;；]+)")


@dataclass(frozen=True)
class ContextConfig:
    strategy: str = "full"
    keep_steps: int = 2
    old_obs_chars: int = 160  # window：旧步骤 observation 截断长度
    summary_obs_chars: int = 120  # summary：摘要里每条 observation 的摘录长度
    summary_max_chars: int = 1200  # summary：摘要整体上限

    def __post_init__(self) -> None:
        if self.strategy not in STRATEGIES:
            raise ValueError(f"未知上下文策略：{self.strategy}（可选 {STRATEGIES}）")
        if self.keep_steps < 1:
            raise ValueError("keep_steps 至少为 1")
        if self.old_obs_chars < 0 or self.summary_obs_chars < 0:
            raise ValueError("截断长度不能为负")
        if self.summary_max_chars < 100:
            raise ValueError("summary_max_chars 至少为 100")

    def to_dict(self) -> dict[str, Any]:
        return {
            "strategy": self.strategy,
            "keep_steps": self.keep_steps,
            "old_obs_chars": self.old_obs_chars,
            "summary_obs_chars": self.summary_obs_chars,
            "summary_max_chars": self.summary_max_chars,
        }


@dataclass
class _Segment:
    assistant: dict[str, Any]
    tools: list[dict[str, Any]]
    notes: list[dict[str, Any]]


def _parse(messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[_Segment]]:
    """把消息切成 head（system/问题）+ 若干步（assistant + 它的 tool 回复 + 注入提醒）。"""
    head: list[dict[str, Any]] = []
    segments: list[_Segment] = []
    current: _Segment | None = None
    for msg in messages:
        role = msg.get("role")
        if role == "assistant":
            current = _Segment(assistant=msg, tools=[], notes=[])
            segments.append(current)
        elif role == "tool":
            if current is None:
                head.append(msg)
            else:
                current.tools.append(msg)
        else:  # system / user
            if current is None:
                head.append(msg)
            elif current.tools or current.notes:
                current.notes.append(msg)  # harness 注入的提醒
            else:
                head.append(msg)
    return head, segments


def _flat(text: str) -> str:
    return " ".join(str(text).split())


def _brief(text: str, limit: int) -> str:
    flat = _flat(text)
    if len(flat) <= limit:
        return flat
    return flat[:limit] + f"…[截断，原文 {len(flat)} 字]"


def _window_view(
    head: list[dict[str, Any]], segments: list[_Segment], cfg: ContextConfig
) -> list[dict[str, Any]]:
    split = max(0, len(segments) - cfg.keep_steps)
    out: list[dict[str, Any]] = list(head)
    for index, seg in enumerate(segments):
        old = index < split
        out.append(seg.assistant)
        for tool in seg.tools:
            if old:
                out.append({**tool, "content": _brief(str(tool.get("content", "")), cfg.old_obs_chars)})
            else:
                out.append(tool)
        for note in seg.notes:
            if not old:
                out.append(note)
    return out


def _summary_view(
    head: list[dict[str, Any]], segments: list[_Segment], cfg: ContextConfig
) -> list[dict[str, Any]]:
    split = max(0, len(segments) - cfg.keep_steps)
    old, recent = segments[:split], segments[split:]

    lines = [f"【历史摘要】较早 {len(old)} 步的原文已省略（最近 {cfg.keep_steps} 步保留完整）："]
    chunk_ids: list[str] = []
    for step_no, seg in enumerate(old, 1):
        calls = seg.assistant.get("tool_calls") or []
        if not calls:
            text = _brief(str(seg.assistant.get("content", "")), cfg.summary_obs_chars)
            lines.append(f"- 第 {step_no} 步 助手文本：{text}")
            continue
        for i, call in enumerate(calls):
            fn = call.get("function") or {}
            name = str(fn.get("name", "?"))
            args = _brief(str(fn.get("arguments", "")), 80)
            matched = next(
                (t for t in seg.tools if t.get("tool_call_id") == call.get("id")),
                seg.tools[i] if i < len(seg.tools) else None,
            )
            content = str((matched or {}).get("content", ""))
            lines.append(f"- 第 {step_no} 步 {name}({args}) -> {_brief(content, cfg.summary_obs_chars)}")
            for cid in _CHUNK_ID_RE.findall(content):
                if cid not in chunk_ids:
                    chunk_ids.append(cid)
    if chunk_ids:
        lines.append("已出现的 chunk_id：" + ", ".join(chunk_ids[:20]))

    summary_text = "\n".join(lines)
    if len(summary_text) > cfg.summary_max_chars:
        summary_text = summary_text[: cfg.summary_max_chars - 8].rstrip() + "\n…（略）"

    out: list[dict[str, Any]] = list(head) + [{"role": "user", "content": summary_text}]
    for seg in recent:
        out.append(seg.assistant)
        out.extend(seg.tools)
        out.extend(seg.notes)
    return out


def build_context(messages: list[dict[str, Any]], config: ContextConfig | None = None) -> list[dict[str, Any]]:
    """按策略生成实际发送给 LLM 的消息视图（纯函数，不改入参）。"""
    cfg = config or ContextConfig()
    if cfg.strategy == "full":
        return list(messages)

    head, segments = _parse(messages)
    if len(segments) <= cfg.keep_steps:
        # 步数还没超过窗口，没有需要压缩的历史
        return list(messages)

    if cfg.strategy == "window":
        return _window_view(head, segments, cfg)
    return _summary_view(head, segments, cfg)


def _message_chars(message: dict[str, Any]) -> int:
    total = len(str(message.get("content", "")))
    for call in message.get("tool_calls") or []:
        fn = call.get("function") or {}
        total += len(str(fn.get("name", ""))) + len(str(fn.get("arguments", "")))
    return total


def context_stats(
    full_messages: list[dict[str, Any]], sent_messages: list[dict[str, Any]], strategy: str
) -> dict[str, Any]:
    """给轨迹用：发送视图 vs 完整原文的规模对比。"""
    return {
        "strategy": strategy,
        "messages_sent": len(sent_messages),
        "messages_full": len(full_messages),
        "chars_sent": sum(_message_chars(m) for m in sent_messages),
        "chars_full": sum(_message_chars(m) for m in full_messages),
    }
