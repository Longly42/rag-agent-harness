"""语料读取：chunk 索引与「同一小节」归组，给 read_section 用。"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from harness.tools.rag_paths import corpus_path


class CorpusStore:
    def __init__(self, rows: list[dict[str, Any]]):
        self.rows = rows
        self.by_id: dict[str, dict[str, Any]] = {r["chunk_id"]: r for r in rows}
        self.sections: dict[tuple[str, str], list[str]] = {}
        for row in rows:
            key = (row.get("doc_id", ""), row.get("title_path", ""))
            self.sections.setdefault(key, []).append(row["chunk_id"])

    def get(self, chunk_id: str) -> dict[str, Any] | None:
        return self.by_id.get(chunk_id)

    def section_chunks(self, chunk_id: str) -> list[dict[str, Any]]:
        """chunk 所属小节的全部块，按语料原顺序。不存在时返回空列表。"""
        row = self.by_id.get(chunk_id)
        if row is None:
            return []
        key = (row.get("doc_id", ""), row.get("title_path", ""))
        return [self.by_id[cid] for cid in self.sections.get(key, []) if cid in self.by_id]


def load_corpus_file(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


@lru_cache(maxsize=4)
def _load_store(path_str: str) -> CorpusStore:
    return CorpusStore(load_corpus_file(Path(path_str)))


def get_corpus_store() -> CorpusStore:
    return _load_store(str(corpus_path().resolve()))
