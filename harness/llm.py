"""LLM 调用封装：一次 chat 调用，返回 content / tool_calls / usage。

命令行冒烟：
    python -m harness.llm "用一句话介绍你自己"
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field
from typing import Any

from openai import OpenAI

from harness.config import ConfigError, Settings, get_settings

# OpenAI 兼容格式的消息列表，例如 [{"role": "user", "content": "..."}]
Message = dict[str, Any]


@dataclass
class ToolCall:
    """模型请求的一次工具调用；arguments 是原始 JSON 字符串，由工具层解析校验。"""

    id: str
    name: str
    arguments: str


@dataclass
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


@dataclass
class ChatResult:
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    finish_reason: str | None = None
    reasoning_content: str | None = None


class LLMError(RuntimeError):
    """模型调用失败；消息里的密钥已被脱敏。"""


def _sanitize(text: str, settings: Settings) -> str:
    if settings.api_key and len(settings.api_key) >= 4:
        return text.replace(settings.api_key, "***")
    return text


def _extract_reasoning(message: Any) -> str | None:
    value = getattr(message, "reasoning_content", None)
    if value is None:
        extra = getattr(message, "model_extra", None)
        if isinstance(extra, dict):
            value = extra.get("reasoning_content")
    return value if isinstance(value, str) and value else None


def chat(
    messages: list[Message],
    *,
    tools: list[dict[str, Any]] | None = None,
    temperature: float = 0.0,
    max_tokens: int | None = None,
    settings: Settings | None = None,
) -> ChatResult:
    """发起一次 chat completion 调用。tools 使用 OpenAI function calling 格式。"""
    settings = settings or get_settings()
    client = OpenAI(api_key=settings.api_key, base_url=settings.base_url, timeout=60.0)

    kwargs: dict[str, Any] = {
        "model": settings.model,
        "messages": messages,
        "temperature": temperature,
    }
    if tools:
        kwargs["tools"] = tools
    if max_tokens is not None:
        kwargs["max_tokens"] = max_tokens

    try:
        response = client.chat.completions.create(**kwargs)
    except Exception as exc:  # 统一转成 LLMError，并对密钥脱敏
        raise LLMError(
            f"LLM 调用失败（{type(exc).__name__}）：{_sanitize(str(exc), settings)}"
        ) from exc

    choice = response.choices[0]
    message = choice.message
    usage = response.usage

    tool_calls: list[ToolCall] = []
    for tc in getattr(message, "tool_calls", None) or []:
        tool_calls.append(
            ToolCall(
                id=tc.id,
                name=tc.function.name,
                arguments=tc.function.arguments or "{}",
            )
        )

    return ChatResult(
        content=message.content or "",
        tool_calls=tool_calls,
        usage=Usage(
            prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
            total_tokens=getattr(usage, "total_tokens", 0) or 0,
        ),
        finish_reason=getattr(choice, "finish_reason", None),
        reasoning_content=_extract_reasoning(message),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="LLM 冒烟调用（读 .env）")
    parser.add_argument("prompt", nargs="?", default="用一句话介绍一下你自己")
    args = parser.parse_args(argv)

    try:
        result = chat([{"role": "user", "content": args.prompt}])
    except (ConfigError, LLMError) as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return 1

    if result.reasoning_content:
        print(f"[reasoning] {len(result.reasoning_content)} chars")
    print(result.content)
    print(
        "[usage] "
        f"prompt={result.usage.prompt_tokens} "
        f"completion={result.usage.completion_tokens} "
        f"total={result.usage.total_tokens} "
        f"finish={result.finish_reason}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
