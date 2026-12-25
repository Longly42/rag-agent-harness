"""finish 工具：提交最终答案与引用，结束 Agent 轨迹。"""

from __future__ import annotations

from typing import Any

from harness.tools.base import Tool, ToolResult, success


class FinishTool(Tool):
    name = "finish"
    description = (
        "提交最终答案并结束任务。回答必须基于检索到的内容，"
        "并在 citations 里列出支撑结论的 chunk_id；无法回答时 answer 说明原因、citations 传空数组。"
    )
    parameters = {
        "type": "object",
        "properties": {
            "answer": {
                "type": "string",
                "minLength": 1,
                "maxLength": 4000,
                "description": "给用户的最终回答，简洁、直接回答问题",
            },
            "citations": {
                "type": "array",
                "items": {"type": "string", "minLength": 1},
                "maxItems": 20,
                "description": "支撑回答的 chunk_id 列表（来自 search_docs 结果）；拒答时传 []",
            },
        },
        "required": ["answer", "citations"],
        "additionalProperties": False,
    }
    is_terminal = True

    def execute(self, arguments: dict[str, Any]) -> ToolResult:
        answer = str(arguments["answer"]).strip()
        citations: list[str] = []
        for raw in arguments["citations"]:
            cid = str(raw).strip()
            if cid and cid not in citations:
                citations.append(cid)
        return success(
            "已提交最终答案。",
            finished=True,
            answer=answer,
            citations=citations,
        )
