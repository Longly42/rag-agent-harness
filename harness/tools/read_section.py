"""read_section 工具：按 chunk_id 读取所属小节的完整正文。"""

from __future__ import annotations

from typing import Any

from harness.tools.base import Tool, ToolResult, failure, success
from harness.tools.corpus_store import get_corpus_store


class ReadSectionTool(Tool):
    name = "read_section"
    description = (
        "根据 search_docs 返回的 chunk_id，读取它所在小节的完整正文"
        "（同一小节可能被切成多块，会一起返回并标出当前块）。"
        "需要看细节、原文或代码时调用。"
    )
    parameters = {
        "type": "object",
        "properties": {
            "chunk_id": {
                "type": "string",
                "minLength": 1,
                "description": "来自 search_docs 结果的 chunk_id",
            },
            "max_chars": {
                "type": "integer",
                "minimum": 200,
                "maximum": 6000,
                "description": "返回正文的最大字符数，默认 2000",
            },
        },
        "required": ["chunk_id"],
        "additionalProperties": False,
    }

    def execute(self, arguments: dict[str, Any]) -> ToolResult:
        chunk_id = str(arguments["chunk_id"]).strip()
        max_chars = int(arguments.get("max_chars", 2000))
        store = get_corpus_store()

        chunk = store.get(chunk_id)
        if chunk is None:
            return failure(f"未找到 chunk_id：{chunk_id}", error="not_found")

        pieces = store.section_chunks(chunk_id)
        header_lines = [
            f"文档：{chunk.get('page_title', '')}",
            f"章节：{chunk.get('title_path', '')}",
            f"URL：{chunk.get('url', '')}",
            f"小节共 {len(pieces)} 块",
            "---",
        ]
        blocks: list[str] = []
        for index, piece in enumerate(pieces, 1):
            mark = "（当前块）" if piece["chunk_id"] == chunk_id else ""
            blocks.append(f"[{index}/{len(pieces)}] chunk_id: {piece['chunk_id']}{mark}")
            blocks.append(str(piece.get("text", "")).strip())
            blocks.append("")

        body = "\n".join(header_lines + blocks).rstrip()
        truncated = False
        if len(body) > max_chars:
            body = body[: max(0, max_chars - 14)].rstrip() + "\n…（已截断）"
            truncated = True

        return success(
            body,
            chunk_id=chunk_id,
            doc_id=chunk.get("doc_id", ""),
            title_path=chunk.get("title_path", ""),
            url=chunk.get("url", ""),
            section_chunks=[piece["chunk_id"] for piece in pieces],
            truncated=truncated,
        )
