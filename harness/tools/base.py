"""工具协议：所有工具统一返回 ToolResult(ok, content, meta)。"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ToolResult:
    ok: bool
    content: str
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """喂给轨迹 / JSON 的形态。"""
        return {"ok": self.ok, "content": self.content, "meta": self.meta}


def success(content: str, **meta: Any) -> ToolResult:
    return ToolResult(ok=True, content=content, meta=dict(meta))


def failure(content: str, error: str = "tool_error", **meta: Any) -> ToolResult:
    return ToolResult(ok=False, content=content, meta={"error": error, **meta})


class Tool(ABC):
    """一个工具的固定三件套：name / description / parameters(JSON Schema)。

    - spec() 产出 OpenAI function calling 需要的格式；
    - execute() 只关心业务，不处理参数解析/校验/截断（那些在 Toolbox / sandbox 里）；
    - is_terminal=True 的工具（finish）会结束整条轨迹，由 loop 判断。
    """

    name: str = ""
    description: str = ""
    parameters: dict[str, Any] = {}
    max_output_chars: int = 6000
    is_terminal: bool = False
    requires_confirm: bool = False   # True 时执行前必须过 PermissionPolicy 的确认回调

    @abstractmethod
    def execute(self, arguments: dict[str, Any]) -> ToolResult:
        raise NotImplementedError

    def spec(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }
