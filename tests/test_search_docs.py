from harness.tools import build_default_tools
from harness.tools.rag_client import RagError

LONG_TEXT = "很长的正文" * 100

RESULTS = [
    {"rank": 1, "chunk_id": "doc/sec-000", "score": 0.91234567, "doc_id": "doc", "title_path": "X > 配置", "url": "https://x/1", "text": LONG_TEXT},
    {"rank": 2, "chunk_id": "doc/sec-001", "score": 0.5, "doc_id": "doc", "title_path": "X > 用法", "url": "https://x/2", "text": "短文本"},
    {"rank": 3, "chunk_id": "doc/sec-002", "score": 0.4, "doc_id": "doc", "title_path": "X > 其它", "url": "https://x/3", "text": "第三条"},
]


class FakeClient:
    def __init__(self, results=None, error=None):
        self.results = results if results is not None else []
        self.error = error
        self.calls = []

    def search(self, query, top_k=4):
        self.calls.append((query, top_k))
        if self.error is not None:
            raise self.error
        return self.results[:top_k]


def test_formats_results_with_snippet():
    client = FakeClient(results=RESULTS)
    toolbox = build_default_tools(search_client=client)
    res = toolbox.execute("search_docs", {"query": "  配置怎么改  ", "top_k": 2})
    assert res.ok is True
    assert client.calls == [("配置怎么改", 2)]
    assert "命中 2 条" in res.content
    assert "[1] chunk_id: doc/sec-000" in res.content
    assert "标题：X > 配置" in res.content
    assert "链接：https://x/1" in res.content
    assert "很长的正文" in res.content and "…" in res.content
    assert "[3]" not in res.content
    assert res.meta["count"] == 2
    assert res.meta["results"][0] == {
        "rank": 1,
        "chunk_id": "doc/sec-000",
        "score": 0.912346,
        "doc_id": "doc",
        "title_path": "X > 配置",
        "url": "https://x/1",
    }


def test_default_top_k_is_four():
    client = FakeClient(results=RESULTS)
    toolbox = build_default_tools(search_client=client)
    res = toolbox.execute("search_docs", {"query": "q"})
    assert res.ok is True
    assert client.calls == [("q", 4)]


def test_empty_result_is_ok_with_hint():
    client = FakeClient(results=[])
    res = build_default_tools(search_client=client).execute("search_docs", {"query": "q"})
    assert res.ok is True
    assert res.meta["count"] == 0
    assert "没有检索到" in res.content


def test_backend_error_becomes_tool_failure():
    client = FakeClient(error=RagError("worker 已退出"))
    res = build_default_tools(search_client=client).execute("search_docs", {"query": "q"})
    assert res.ok is False
    assert res.meta["error"] == "search_unavailable"
    assert "worker 已退出" in res.content


def test_argument_validation():
    client = FakeClient(results=RESULTS)
    toolbox = build_default_tools(search_client=client)

    res = toolbox.execute("search_docs", {"query": "q", "top_k": 99})
    assert res.ok is False and res.meta["error"] == "invalid_arguments"

    res2 = toolbox.execute("search_docs", {"query": ""})
    assert res2.ok is False and res2.meta["error"] == "invalid_arguments"
    assert client.calls == []
