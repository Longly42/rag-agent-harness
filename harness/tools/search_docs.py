"""search_docs 工具：把 RAG 项目的混合检索（BM25 + 向量 + RRF + 重排）包成工具。"""

from __future__ import annotations

from typing import Any

from harness.tools.base import Tool, ToolResult, failure, success
from harness.tools.rag_client import RagClient, RagError, get_rag_client

SNIPPET_CHARS = 240


def _snippet(text: str, limit: int = SNIPPET_CHARS) -> str:
    flat = " ".join(text.split())
    if len(flat) <= limit:
        return flat
    return flat[:limit] + "…"


class SearchDocsTool(Tool):
    name = "search_docs"
    description = (
        "在 Python 标准库、Django、Vue 等官方文档语料中做混合检索（BM25 + 向量召回 + RRF 融合 + 重排）。"
        "返回相关文档块的 chunk_id、标题路径与摘要。"
        "一次没查到时换关键词多查几次；需要完整正文或代码时，再用 read_section 读对应的 chunk_id。"
    )
    parameters = {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "minLength": 1,
                "maxLength": 300,
                "description": "检索词或自然语言问题，中英文均可",
            },
            "top_k": {
                "type": "integer",
                "minimum": 1,
                "maximum": 8,
                "description": "返回条数，默认 4",
            },
        },
        "required": ["query"],
        "additionalProperties": False,
    }
    max_output_chars = 8000

    def __init__(self, client: RagClient | None = None):
        self._client = client

    def execute(self, arguments: dict[str, Any]) -> ToolResult:
        query = str(arguments["query"]).strip()
        if not query:
            return failure("query 不能为空", error="empty_query")
        top_k = int(arguments.get("top_k", 4))

        client = self._client or get_rag_client()
        try:
            results = client.search(query, top_k=top_k)
        except RagError as exc:
            return failure(f"检索失败：{exc}", error="search_unavailable", query=query)

        if not results:
            return success("没有检索到相关文档，可以换一组关键词再试。", query=query, count=0, results=[])

        lines: list[str] = [f"查询：{query}，命中 {len(results)} 条（按相关度排序）", ""]
        meta_results: list[dict[str, Any]] = []
        for rank, item in enumerate(results, 1):
            chunk_id = str(item.get("chunk_id", ""))
            title = str(item.get("title_path") or item.get("page_title") or "")
            url = str(item.get("url", ""))
            lines.append(f"[{rank}] chunk_id: {chunk_id}")
            if title:
                lines.append(f"    标题：{title}")
            if url:
                lines.append(f"    链接：{url}")
            lines.append(f"    摘要：{_snippet(str(item.get('text', '')))}")
            lines.append("")
            meta_results.append(
                {
                    "rank": rank,
                    "chunk_id": chunk_id,
                    "score": round(float(item.get("score", 0.0)), 6),
                    "doc_id": item.get("doc_id", ""),
                    "title_path": title,
                    "url": url,
                }
            )

        return success(
            "\n".join(lines).rstrip(),
            query=query,
            count=len(results),
            results=meta_results,
        )
