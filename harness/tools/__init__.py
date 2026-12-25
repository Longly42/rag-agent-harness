"""工具层统一入口：Toolbox 负责解析 / 校验 / 截断 / 异常兜底，工具只写业务。"""

from __future__ import annotations

import json
from typing import Any, Iterable

from harness.sandbox import truncate_text, validate_arguments
from harness.tools.base import Tool, ToolResult, failure
from harness.tools.calc import CalcTool
from harness.tools.finish import FinishTool
from harness.tools.read_section import ReadSectionTool
from harness.tools.search_docs import SearchDocsTool

__all__ = [
    "Tool",
    "ToolResult",
    "Toolbox",
    "build_default_tools",
    "CalcTool",
    "FinishTool",
    "ReadSectionTool",
    "SearchDocsTool",
]


class Toolbox:
    def __init__(self, tools: Iterable[Tool]):
        self._tools: dict[str, Tool] = {}
        for tool in tools:
            if tool.name in self._tools:
                raise ValueError(f"工具重名：{tool.name}")
            self._tools[tool.name] = tool

    def names(self) -> list[str]:
        return list(self._tools)

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def specs(self) -> list[dict[str, Any]]:
        """OpenAI function calling 的 tools 列表。"""
        return [tool.spec() for tool in self._tools.values()]

    def execute(self, name: str, arguments: str | dict[str, Any]) -> ToolResult:
        tool = self._tools.get(name)
        if tool is None:
            return failure(f"未知工具：{name}（可用：{', '.join(self._tools)}）", error="unknown_tool")

        if isinstance(arguments, str):
            raw = arguments.strip() or "{}"
            try:
                parsed = json.loads(raw)
            except json.JSONDecodeError as exc:
                return failure(f"参数不是合法 JSON：{exc}", error="invalid_json")
        else:
            parsed = arguments

        if not isinstance(parsed, dict):
            return failure("参数必须是 JSON 对象", error="invalid_arguments")

        errors = validate_arguments(tool.parameters, parsed)
        if errors:
            return failure("参数校验失败：" + "；".join(errors), error="invalid_arguments", errors=errors)

        try:
            result = tool.execute(parsed)
        except Exception as exc:  # 工具内部异常不外泄，转成模型能看懂的失败
            result = failure(f"工具执行异常（{type(exc).__name__}）：{exc}", error="tool_exception")

        content, truncated = truncate_text(result.content, tool.max_output_chars)
        if truncated:
            result = ToolResult(
                ok=result.ok,
                content=content,
                meta={**result.meta, "truncated": True, "original_chars": len(result.content)},
            )
        return result


def build_default_tools(search_client: Any = None) -> Toolbox:
    """四个默认工具；search_client 便于测试时注入假客户端。"""
    return Toolbox(
        [
            SearchDocsTool(client=search_client),
            ReadSectionTool(),
            CalcTool(),
            FinishTool(),
        ]
    )
