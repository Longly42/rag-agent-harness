"""E3 固定 RAG 单次检索基线单测（全部离线）：一次检索 + 一次生成 + 轨迹可被 scorer 打分。"""

from __future__ import annotations

import copy
import json

import pytest

from harness import fixed_rag as fr
from harness.config import Settings
from harness.eval.scorers import score_run
from harness.llm import ChatResult, LLMError, ToolCall, Usage
from harness.loop import LoopConfig, run_task
from harness.prompt import (
    FIXED_RAG_PROMPT_VERSION,
    FIXED_RAG_SYSTEM_PROMPT,
    fixed_rag_prompt_sha256,
    system_prompt_sha256,
)
from harness.tools import build_default_tools
from harness.tools.corpus_store import CorpusStore
from harness.trace import read_trace

SETTINGS = Settings(api_key="sk-test", base_url="https://example.com/v1", model="demo")

CORPUS = CorpusStore(
    [
        {"chunk_id": "doc-1", "doc_id": "doc", "title_path": "X > 配置"},
        {"chunk_id": "doc-2", "doc_id": "doc", "title_path": "X > 其他"},
    ]
)


class FakeSearchClient:
    def __init__(self, fail: bool = False):
        self.calls: list[tuple[str, int]] = []
        self.fail = fail

    def search(self, query, top_k=4):
        self.calls.append((query, top_k))
        if self.fail:
            raise RuntimeError("检索挂了")
        return [
            {
                "rank": 1,
                "chunk_id": "doc-1",
                "score": 0.9,
                "doc_id": "doc",
                "title_path": "X > 配置",
                "url": "https://docs/x",
                "text": "SESSION_COOKIE_DOMAIN 用于解决登录 cookie 域不匹配的问题",
            }
        ]


def make_resp(tool_calls=None, content="", tokens=(10, 5, 15)):
    return ChatResult(
        content=content,
        tool_calls=tool_calls or [],
        usage=Usage(*tokens),
        finish_reason="tool_calls" if tool_calls else "stop",
    )


def finish_call(cid="call_f", answer="答案是 doc-1 [1]", citations=("doc-1",)):
    return ToolCall(
        cid,
        "finish",
        json.dumps({"answer": answer, "citations": list(citations)}, ensure_ascii=False),
    )


def install(monkeypatch, responses):
    state = {"calls": [], "messages": []}

    def fake_chat(messages, *, tools=None, temperature=0.0, max_tokens=None, settings=None):
        state["calls"].append(
            {"tools": tools, "temperature": temperature, "max_tokens": max_tokens, "settings": settings}
        )
        state["messages"].append(copy.deepcopy(messages))
        item = responses[min(len(state["calls"]) - 1, len(responses) - 1)]
        if isinstance(item, Exception):
            raise item
        return item

    monkeypatch.setattr(fr, "chat", fake_chat)
    return state


def test_fixed_rag_one_search_then_one_generation(monkeypatch, tmp_path):
    client = FakeSearchClient()
    toolbox = build_default_tools(search_client=client)
    state = install(monkeypatch, [make_resp([finish_call()])])
    trace_path = tmp_path / "fixed" / "trace.jsonl"

    # 通过 run_task 进入（pipeline=fixed_rag 走固定路径）
    result = run_task(
        "为什么登录后又跳回登录页",
        task_id="t1",
        toolbox=toolbox,
        settings=SETTINGS,
        config=LoopConfig(pipeline="fixed_rag"),
        trace_path=trace_path,
    )

    assert client.calls == [("为什么登录后又跳回登录页", 5)]
    assert result.finished is True and result.stop_reason == "finish"
    assert result.steps == 1 and result.llm_calls == 1
    assert result.answer == "答案是 doc-1 [1]" and result.citations == ["doc-1"]
    assert result.usage_total == {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}

    # 只调一次 LLM，只给 finish 工具；消息里带固定提示词和检索结果
    assert len(state["calls"]) == 1
    tools_sent = state["calls"][0]["tools"]
    assert [t["function"]["name"] for t in tools_sent] == ["finish"]
    sent = state["messages"][0]
    assert sent[0]["role"] == "system" and sent[0]["content"] == FIXED_RAG_SYSTEM_PROMPT
    assert sent[1]["role"] == "user"
    assert "为什么登录后又跳回登录页" in sent[1]["content"] and "doc-1" in sent[1]["content"]

    events = read_trace(trace_path)
    assert [e["type"] for e in events] == ["run_start", "step", "run_end"]
    start, step, end = events
    assert start["config"]["pipeline"] == "fixed_rag"
    assert start["config"]["prompt_version"] == FIXED_RAG_PROMPT_VERSION
    assert start["config"]["prompt_sha256"] == fixed_rag_prompt_sha256()
    assert start["config"]["prompt_sha256"] != system_prompt_sha256()
    assert [c["name"] for c in step["tool_calls"]] == ["search_docs", "finish"]
    assert step["tool_calls"][0]["arguments_parsed"] == {"query": "为什么登录后又跳回登录页", "top_k": 5}
    assert step["tool_calls"][0]["result"]["meta"]["results"][0]["chunk_id"] == "doc-1"
    assert step["llm"]["usage"]["total_tokens"] == 15 and step["stop"] == "finish"
    assert end["finished"] is True and end["stop_reason"] == "finish" and end["steps"] == 1
    assert end["answer"] == "答案是 doc-1 [1]" and end["citations"] == ["doc-1"]


def test_fixed_rag_trace_is_scorable(monkeypatch, tmp_path):
    toolbox = build_default_tools(search_client=FakeSearchClient())
    install(monkeypatch, [make_resp([finish_call()])])
    trace_path = tmp_path / "fixed" / "trace.jsonl"

    run_task("问题", task_id="t1-x", toolbox=toolbox, settings=SETTINGS,
             config=LoopConfig(pipeline="fixed_rag"), trace_path=trace_path)

    task = {
        "id": "t1-x", "kind": "multi_hop", "split": "dev", "question": "问题",
        "gold_chunks": ["doc-1"], "answer_keywords": ["doc-1"],
        "required_tools": ["search_docs"], "negative": False,
    }
    scored = score_run(task, read_trace(trace_path), corpus=CORPUS)
    assert scored["result"]["success"] is True
    assert scored["result"]["citation_hit"] is True
    assert scored["failures"] == [] and scored["primary_failure"] is None
    assert scored["process"]["steps"] == 1 and scored["process"]["tool_calls"] == 2


def test_fixed_rag_no_finish_marks_unfinished(monkeypatch, tmp_path):
    toolbox = build_default_tools(search_client=FakeSearchClient())
    install(monkeypatch, [make_resp(content="没有调用工具，直接说了结论")])
    trace_path = tmp_path / "fixed" / "trace.jsonl"

    result = run_task("问题", task_id="t1", toolbox=toolbox, settings=SETTINGS,
                      config=LoopConfig(pipeline="fixed_rag"), trace_path=trace_path)

    assert result.finished is False and result.stop_reason == "no_finish"
    assert result.answer == "没有调用工具，直接说了结论" and result.citations == []
    assert result.llm_calls == 1 and result.steps == 1
    end = read_trace(trace_path)[-1]
    assert end["finished"] is False and end["stop_reason"] == "no_finish"


def test_fixed_rag_llm_error_writes_complete_trace(monkeypatch, tmp_path):
    toolbox = build_default_tools(search_client=FakeSearchClient())
    install(monkeypatch, [LLMError("额度用尽")])
    trace_path = tmp_path / "fixed" / "trace.jsonl"

    result = run_task("问题", task_id="t1", toolbox=toolbox, settings=SETTINGS,
                      config=LoopConfig(pipeline="fixed_rag"), trace_path=trace_path)

    assert result.finished is False and result.stop_reason == "llm_error"
    events = read_trace(trace_path)
    assert [e["type"] for e in events] == ["run_start", "step", "run_end"]
    step, end = events[1], events[2]
    assert "额度用尽" in step["llm"]["error"] and step["stop"] == "llm_error"
    assert end["finished"] is False and end["stop_reason"] == "llm_error"
    assert end["usage_total"]["total_tokens"] == 0


def test_fixed_rag_search_failure_no_retry_no_llm(monkeypatch, tmp_path):
    client = FakeSearchClient(fail=True)
    toolbox = build_default_tools(search_client=client)
    state = install(monkeypatch, [make_resp([finish_call()])])
    trace_path = tmp_path / "fixed" / "trace.jsonl"

    result = run_task("问题", task_id="t1", toolbox=toolbox, settings=SETTINGS,
                      config=LoopConfig(pipeline="fixed_rag"), trace_path=trace_path)

    assert len(client.calls) == 1, "固定 RAG 只检索一次，失败也不重试"
    assert state["calls"] == [], "检索失败不调模型"
    assert result.finished is False and result.stop_reason == "search_failed"
    assert result.llm_calls == 0
    step = read_trace(trace_path)[1]
    assert step["tool_calls"][0]["result"]["ok"] is False
    assert step["stop"] == "search_failed"


def test_invalid_pipeline_rejected():
    with pytest.raises(ValueError):
        LoopConfig(pipeline="magic")
