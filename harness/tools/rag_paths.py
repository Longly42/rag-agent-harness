"""定位兄弟项目 rag-hybrid-retrieval-qa 的路径（可用环境变量覆盖）。"""

from __future__ import annotations

import os
from pathlib import Path

# 默认取同级目录：<workcode>/agent harness 与 <workcode>/rag-hybrid-retrieval-qa
_DEFAULT_RAG_ROOT = Path(__file__).resolve().parents[2].parent / "rag-hybrid-retrieval-qa"


def rag_root() -> Path:
    raw = os.getenv("RAG_PROJECT_ROOT", "").strip()
    return Path(raw) if raw else _DEFAULT_RAG_ROOT


def rag_python() -> Path:
    raw = os.getenv("RAG_PYTHON", "").strip()
    if raw:
        return Path(raw)
    root = rag_root()
    return root / "venv" / "Scripts" / "python.exe"


def corpus_path() -> Path:
    raw = os.getenv("RAG_CORPUS_PATH", "").strip()
    if raw:
        return Path(raw)
    return rag_root() / "data" / "corpus.jsonl"
