import json

import pytest

from harness.tools import build_default_tools

ROWS = [
    {"chunk_id": "docA/sec-000", "doc_id": "docA", "title_path": "A > 一", "url": "https://x/a1", "page_title": "页A", "text": "第一块内容" + "。" * 120},
    {"chunk_id": "docA/sec-001", "doc_id": "docA", "title_path": "A > 一", "url": "https://x/a1", "page_title": "页A", "text": "第二块内容" + "。" * 60},
    {"chunk_id": "docA/sec2-000", "doc_id": "docA", "title_path": "A > 二", "url": "https://x/a2", "page_title": "页A", "text": "另一节"},
]


@pytest.fixture
def toolbox(tmp_path, monkeypatch):
    path = tmp_path / "corpus.jsonl"
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in ROWS) + "\n", encoding="utf-8")
    monkeypatch.setenv("RAG_CORPUS_PATH", str(path))
    return build_default_tools(search_client=object())


def test_reads_whole_section_and_marks_current_block(toolbox):
    res = toolbox.execute("read_section", {"chunk_id": "docA/sec-001"})
    assert res.ok is True
    assert "第一块内容" in res.content and "第二块内容" in res.content
    assert "另一节" not in res.content
    assert "[1/2] chunk_id: docA/sec-000\n" in res.content
    assert "[2/2] chunk_id: docA/sec-001（当前块）" in res.content
    assert res.meta["section_chunks"] == ["docA/sec-000", "docA/sec-001"]
    assert res.meta["title_path"] == "A > 一"
    assert res.meta["truncated"] is False


def test_unknown_chunk(toolbox):
    res = toolbox.execute("read_section", {"chunk_id": "nope"})
    assert res.ok is False
    assert res.meta["error"] == "not_found"


def test_max_chars_truncates(toolbox):
    res = toolbox.execute("read_section", {"chunk_id": "docA/sec-000", "max_chars": 200})
    assert res.ok is True
    assert res.meta["truncated"] is True
    assert len(res.content) <= 200
    assert res.content.endswith("…（已截断）")


def test_max_chars_out_of_range(toolbox):
    res = toolbox.execute("read_section", {"chunk_id": "docA/sec-000", "max_chars": 50})
    assert res.ok is False
    assert res.meta["error"] == "invalid_arguments"
