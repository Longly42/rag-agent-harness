"""打分器单测：结果分各分支、过程分口径、五类归因与优先级、汇总。"""

from __future__ import annotations

import json

import pytest

from harness.eval.scorers import (
    FAILURE_KINDS,
    aggregate,
    attribute_failures,
    is_refusal,
    keyword_hits,
    score_run,
)
from harness.tools.corpus_store import CorpusStore

CORPUS = CorpusStore(
    [
        {"chunk_id": "doc/s-1", "doc_id": "doc", "title_path": "设置 > 会话"},
        {"chunk_id": "doc/s-2", "doc_id": "doc", "title_path": "设置 > 会话"},
        {"chunk_id": "doc/s-9", "doc_id": "doc", "title_path": "设置 > 其他"},
        {"chunk_id": "other/x-1", "doc_id": "other", "title_path": "其他 > 页"},
    ]
)

POS_TASK = {
    "id": "t1-x",
    "kind": "multi_hop",
    "split": "dev",
    "question": "q",
    "gold_chunks": ["doc/s-1"],
    "answer_keywords": ["1209600", "336小时"],
    "required_tools": ["search_docs"],
    "negative": False,
}
CALC_TASK = {
    "id": "t3-x",
    "kind": "calc",
    "split": "dev",
    "question": "q",
    "gold_chunks": ["doc/s-9"],
    "answer_keywords": ["99.7"],
    "required_tools": ["search_docs", "calc"],
    "negative": False,
}
NEG_TASK = {
    "id": "t4-x",
    "kind": "unanswerable",
    "split": "dev",
    "question": "q",
    "gold_chunks": [],
    "answer_keywords": [],
    "required_tools": ["search_docs"],
    "negative": True,
}


# ---------------- 事件构造（与 harness.trace 的真实字段对齐） ----------------
def run_start(task_id="t1-x"):
    return {"type": "run_start", "run_id": "r-test", "task_id": task_id, "question": "q"}


def tool_call(name, args=None, *, ok=True, error=None, meta=None, valid=True):
    meta = dict(meta or {})
    if error:
        meta["error"] = error
    return {
        "id": f"call-{name}",
        "name": name,
        "arguments_raw": json.dumps(args or {}, ensure_ascii=False),
        "arguments_parsed": args or {},
        "valid_arguments": valid,
        "tool_ms": 10.0,
        "result": {"ok": ok, "content": "", "meta": meta},
        "observation_chars": 0,
    }


def step_event(step, calls, tokens=100):
    return {
        "type": "step",
        "step": step,
        "llm": {
            "usage": {"prompt_tokens": tokens - 20, "completion_tokens": 20, "total_tokens": tokens},
        },
        "tool_calls": calls,
    }


def run_end(answer="", citations=None, *, finished=True, stop_reason="finish", steps=2, tokens=300, latency_ms=1000.0):
    return {
        "type": "run_end",
        "run_id": "r-test",
        "finished": finished,
        "stop_reason": stop_reason,
        "steps": steps,
        "answer": answer,
        "citations": list(citations or []),
        "usage_total": {"prompt_tokens": tokens - 20, "completion_tokens": 20, "total_tokens": tokens},
        "latency_ms": latency_ms,
    }


def search_ok(query, cids):
    return tool_call(
        "search_docs",
        {"query": query},
        meta={"query": query, "count": len(cids), "results": [{"rank": i, "chunk_id": c} for i, c in enumerate(cids, 1)]},
    )


def finish_call(answer, citations=()):
    return tool_call("finish", {"answer": answer, "citations": list(citations)}, meta={"finished": True})


def score(task, events):
    return score_run(task, events, corpus=CORPUS)


# ---------------- 结果分：正样本 ----------------
def test_positive_success_path():
    q = "SESSION_COOKIE_AGE 默认多少"
    ans = "SESSION_COOKIE_AGE 默认 1209600 秒，即 336 小时 [1]"
    events = [
        run_start(),
        step_event(1, [search_ok(q, ["doc/s-1", "doc/s-9"])]),
        step_event(2, [finish_call(ans, ["doc/s-1"])]),
        run_end(ans, ["doc/s-1"], steps=2),
    ]
    s = score(POS_TASK, events)
    r = s["result"]
    assert r["success"] is True
    assert r["finished"] is True and r["complete"] is True
    assert r["answer_ok"] is True and r["keyword_missing"] == []
    assert r["citation_hit"] is True and r["section_hit"] is True
    assert r["fabricated_citations"] == [] and r["missing_tools"] == []
    assert s["failures"] == [] and s["primary_failure"] is None
    assert s["process"]["tool_calls"] == 2
    assert s["process"]["illegal_calls"] == 0
    assert s["process"]["duplicate_calls"] == 0
    assert s["process"]["total_tokens"] == 300


def test_positive_missing_keyword_unclassified():
    q = "q"
    ans = "默认 1209600 秒"  # 缺「336小时」
    events = [
        run_start(),
        step_event(1, [search_ok(q, ["doc/s-1"])]),
        step_event(2, [finish_call(ans, ["doc/s-1"])]),
        run_end(ans, ["doc/s-1"]),
    ]
    s = score(POS_TASK, events)
    assert s["result"]["success"] is False
    assert s["result"]["keyword_missing"] == ["336小时"]
    assert s["failures"] == [] and s["primary_failure"] is None  # 五类都不沾 → 未归类


def test_keyword_matching_normalizes_space_and_case():
    hit, missing = keyword_hits("默认 336 小时，America/Chicago", ["336小时", "america/chicago", "en-us"])
    assert hit == ["336小时", "america/chicago"]
    assert missing == ["en-us"]


def test_positive_refusal_when_gold_never_retrieved_is_retrieval_miss():
    q = "q"
    ans = "文档中没有找到相关信息"
    events = [
        run_start(),
        step_event(1, [search_ok(q, ["other/x-1"])]),
        step_event(2, [finish_call(ans, [])]),
        run_end(ans, []),
    ]
    s = score(POS_TASK, events)
    assert s["result"]["success"] is False
    assert s["result"]["refused"] is True
    assert s["failures"] == ["retrieval_miss"]
    assert s["primary_failure"] == "retrieval_miss"


def test_fabricated_citation_beats_retrieval_miss_in_priority():
    q = "q"
    ans = "默认 1209600 秒，即 336 小时 [1]"
    events = [
        run_start(),
        step_event(1, [search_ok(q, ["doc/s-9"])]),  # 没返回 gold
        step_event(2, [finish_call(ans, ["doc/s-1"])]),  # 却引了 gold（没查到过）
        run_end(ans, ["doc/s-1"]),
    ]
    s = score(POS_TASK, events)
    assert s["result"]["success"] is False
    assert s["result"]["fabricated_citations"] == ["doc/s-1"]
    assert s["failures"] == ["fabricated_citation", "retrieval_miss"]
    assert s["primary_failure"] == "fabricated_citation"


def test_section_hit_without_chunk_hit():
    q = "q"
    ans = "默认 1209600 秒，即 336 小时 [1]"
    events = [
        run_start(),
        step_event(1, [search_ok(q, ["doc/s-1", "doc/s-2"])]),
        step_event(2, [finish_call(ans, ["doc/s-2"])]),  # 引了同小节另一块
        run_end(ans, ["doc/s-2"]),
    ]
    s = score(POS_TASK, events)
    r = s["result"]
    assert r["citation_hit"] is False
    assert r["section_hit"] is True
    assert r["success"] is False
    assert r["fabricated_citations"] == []
    # 证据查到了、引用也合法，只是块不同 —— 五类都不沾
    assert s["failures"] == [] and s["primary_failure"] is None


# ---------------- 结果分：负样本 ----------------
def test_negative_refusal_ok():
    q = "q"
    ans = "文档中没有找到相关信息，语料里没有 Kubernetes 的内容。"
    events = [
        run_start("t4-x"),
        step_event(1, [search_ok(q, ["other/x-1"])]),
        step_event(2, [finish_call(ans, [])]),
        run_end(ans, []),
    ]
    s = score(NEG_TASK, events)
    r = s["result"]
    assert r["success"] is True and r["refusal_ok"] is True and r["refused"] is True
    assert r["citation_hit"] is None and r["section_hit"] is None and r["answer_ok"] is None
    assert s["failures"] == []


def test_negative_refusal_with_citation_fails():
    q = "q"
    ans = "文档中没有找到相关信息 [1]"
    events = [
        run_start("t4-x"),
        step_event(1, [search_ok(q, ["other/x-1"])]),
        step_event(2, [finish_call(ans, ["other/x-1"])]),
        run_end(ans, ["other/x-1"]),
    ]
    s = score(NEG_TASK, events)
    assert s["result"]["success"] is False
    assert s["result"]["refusal_ok"] is False
    assert s["result"]["fabricated_citations"] == []
    assert s["failures"] == [] and s["primary_failure"] is None


def test_negative_hard_answer_with_unknown_citation_is_fabricated():
    ans = "可以设置 minAvailable: 1 来配置 PDB [1]"
    events = [
        run_start("t4-x"),
        step_event(1, [search_ok("q", ["other/x-1"])]),
        step_event(2, [finish_call(ans, ["k8s/pdb-1"])]),
        run_end(ans, ["k8s/pdb-1"]),
    ]
    s = score(NEG_TASK, events)
    assert s["result"]["success"] is False
    assert s["result"]["refusal_ok"] is False
    assert s["result"]["fabricated_citations"] == ["k8s/pdb-1"]
    assert s["failures"] == ["fabricated_citation"]
    assert s["primary_failure"] == "fabricated_citation"


# ---------------- 结果分：必需工具 / 非法调用 ----------------
def test_wrong_tool_when_required_tool_not_called():
    ans = "占 99.7%"
    events = [
        run_start("t3-x"),
        step_event(1, [search_ok("q", ["doc/s-9"])]),
        step_event(2, [finish_call(ans, ["doc/s-9"])]),
        run_end(ans, ["doc/s-9"]),
    ]
    s = score(CALC_TASK, events)
    assert s["result"]["success"] is False
    assert s["result"]["missing_tools"] == ["calc"]
    assert s["failures"] == ["wrong_tool"]
    assert s["primary_failure"] == "wrong_tool"


def test_bad_arguments_plus_wrong_tool_primary_is_bad_arguments():
    ans = "占 99.7%"
    events = [
        run_start("t3-x"),
        step_event(1, [search_ok("q", ["doc/s-9"])]),
        step_event(2, [tool_call("calc", {"expression": ""}, ok=False, error="invalid_arguments", valid=False)]),
        step_event(3, [finish_call(ans, ["doc/s-9"])]),
        run_end(ans, ["doc/s-9"]),
    ]
    s = score(CALC_TASK, events)
    assert s["result"]["success"] is False
    assert s["result"]["missing_tools"] == ["calc"]
    assert s["process"]["illegal_calls"] == 1
    assert s["failures"] == ["bad_arguments", "wrong_tool"]
    assert s["primary_failure"] == "bad_arguments"


def test_illegal_call_in_successful_run_is_ignored_by_attribution():
    ans = "占 99.7%"
    events = [
        run_start("t3-x"),
        step_event(1, [search_ok("q", ["doc/s-9"])]),
        step_event(2, [tool_call("calc", {"expression": "x"}, ok=False, error="invalid_arguments", valid=False)]),
        step_event(
            3,
            [tool_call("calc", {"expression": "99.7"}, ok=True, meta={"expression": "99.7", "value": 99.7})],
        ),
        step_event(4, [finish_call(ans, ["doc/s-9"])]),
        run_end(ans, ["doc/s-9"]),
    ]
    s = score(CALC_TASK, events)
    assert s["result"]["success"] is True
    assert s["process"]["illegal_calls"] == 1
    assert s["failures"] == [] and s["primary_failure"] is None


def test_empty_query_and_not_found_count_as_illegal():
    events = [
        run_start(),
        step_event(1, [tool_call("search_docs", {"query": ""}, ok=False, error="empty_query")]),
        step_event(2, [tool_call("read_section", {"chunk_id": "doc/ghost"}, ok=False, error="not_found")]),
        step_event(3, [search_ok("q", ["doc/s-1"]), finish_call("1209600 336小时", ["doc/s-1"])]),
        run_end("1209600 336小时", ["doc/s-1"]),
    ]
    s = score(POS_TASK, events)
    assert s["result"]["success"] is True
    assert s["process"]["illegal_calls"] == 2
    assert s["process"]["tool_errors"] == 2


# ---------------- 不收敛 ----------------
def test_missing_run_end_is_non_convergence():
    events = [run_start(), step_event(1, [search_ok("q", ["doc/s-1"])], tokens=120)]
    s = score(POS_TASK, events)
    assert s["result"]["success"] is False
    assert s["result"]["complete"] is False and s["result"]["finished"] is False
    assert s["failures"][0] == "non_convergence" and s["primary_failure"] == "non_convergence"
    assert s["process"]["steps"] == 1
    assert s["process"]["total_tokens"] == 120  # 没 run_end 时从 step 的 usage 累加
    assert s["process"]["latency_ms"] is None


def test_max_steps_without_finish_is_non_convergence():
    events = [
        run_start(),
        step_event(1, [search_ok("q", ["doc/s-1"])]),
        run_end("未完成", [], finished=False, stop_reason="max_steps", steps=8),
    ]
    s = score(POS_TASK, events)
    assert s["result"]["success"] is False
    assert s["result"]["complete"] is True
    assert s["failures"] == ["non_convergence"] and s["primary_failure"] == "non_convergence"


# ---------------- 过程分：重复 / 重试 / 故障 ----------------
def test_duplicate_call_only_when_previous_same_call_succeeded():
    events = [
        run_start(),
        step_event(1, [search_ok("q", ["doc/s-1"])]),
        step_event(2, [search_ok("q", ["doc/s-1"])]),  # 上一次成功 → 重复
        run_end("1209600 336小时", ["doc/s-1"]),
    ]
    s = score(POS_TASK, events)
    assert s["process"]["duplicate_calls"] == 1


def test_retry_after_injected_fault_is_not_duplicate():
    q = "q"
    ans = "1209600 336小时"
    failed = tool_call("search_docs", {"query": q}, ok=False, error="injected_fault", meta={"error": "injected_fault"})
    events = [
        run_start(),
        step_event(1, [failed]),
        step_event(2, [search_ok(q, ["doc/s-1"])]),
        step_event(3, [finish_call(ans, ["doc/s-1"])]),
        run_end(ans, ["doc/s-1"]),
    ]
    s = score(POS_TASK, events)
    assert s["result"]["success"] is True
    assert s["process"]["duplicate_calls"] == 0
    assert s["process"]["faults_injected"] == 1
    assert s["process"]["tool_errors"] == 1
    assert s["process"]["illegal_calls"] == 0  # 注入故障不是模型的错


# ---------------- 汇总 ----------------
def test_aggregate_metrics():
    pos_ok_events = [
        run_start(),
        step_event(1, [search_ok("q", ["doc/s-1"])]),
        step_event(2, [finish_call("1209600 336小时", ["doc/s-1"])]),
        run_end("1209600 336小时", ["doc/s-1"], steps=2, tokens=300, latency_ms=900.0),
    ]
    pos_fail_events = [
        run_start(),
        step_event(1, [search_ok("q", ["other/x-1"])]),
        step_event(2, [finish_call("文档中没有找到相关信息", [])]),
        run_end("文档中没有找到相关信息", [], steps=2, tokens=500, latency_ms=1100.0),
    ]
    neg_ok_events = [
        run_start("t4-x"),
        step_event(1, [search_ok("q", ["other/x-1"])]),
        step_event(2, [finish_call("文档中没有找到相关信息", [])]),
        run_end("文档中没有找到相关信息", [], steps=2, tokens=400, latency_ms=1000.0),
    ]
    scores = [
        score(POS_TASK, pos_ok_events),
        score(POS_TASK, pos_fail_events),
        score(NEG_TASK, neg_ok_events),
    ]
    agg = aggregate(scores)
    assert agg["n"] == 3
    assert agg["success_rate"] == round(2 / 3, 4)
    assert agg["finished_rate"] == 1.0
    assert agg["citation_hit_rate"] == 0.5       # 只在正样本上算：1/2
    assert agg["section_hit_rate"] == 0.5
    assert agg["refusal_accuracy"] == 1.0        # 只在负样本上算：1/1
    assert agg["illegal_call_rate"] == 0.0
    assert agg["duplicate_call_rate"] == 0.0
    assert agg["avg_steps"] == 2.0
    assert agg["avg_tokens"] == 400.0
    assert agg["latency_p50_ms"] == 1000.0
    assert set(agg["failure_counts"]) == set(FAILURE_KINDS) | {"unclassified"}
    assert agg["failure_counts"]["retrieval_miss"] == 1
    assert agg["failure_counts"]["unclassified"] == 0
    assert agg["by_kind"]["multi_hop"] == {"n": 2, "success_rate": 0.5}
    assert agg["by_kind"]["unanswerable"] == {"n": 1, "success_rate": 1.0}


def test_aggregate_empty():
    assert aggregate([]) == {"n": 0}


def test_aggregate_rates_without_denominator_are_none():
    events = [
        run_start(),
        step_event(1, [search_ok("q", ["doc/s-1"])]),
        step_event(2, [finish_call("1209600 336小时", ["doc/s-1"])]),
        run_end("1209600 336小时", ["doc/s-1"]),
    ]
    agg = aggregate([score(POS_TASK, events)])
    assert agg["refusal_accuracy"] is None       # 没有负样本，不拿 0.0 冒充「全错」
    assert agg["citation_hit_rate"] == 1.0
    assert agg["failure_counts"]["unclassified"] == 0
