"""报表单测：批次打分、aggregate 汇总、Markdown 渲染、缺轨迹/未知题处理（全部离线）。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from harness.eval.report import (
    generate_report,
    render_markdown,
    score_batch,
    write_report,
)
from harness.eval.runner import RunnerError
from harness.tools.corpus_store import CorpusStore

CORPUS = CorpusStore(
    [
        {"chunk_id": "doc/s-1", "doc_id": "doc", "title_path": "设置 > 会话"},
        {"chunk_id": "doc/s-2", "doc_id": "doc", "title_path": "设置 > 会话"},
        {"chunk_id": "doc/s-9", "doc_id": "doc", "title_path": "设置 > 其他"},
    ]
)

POS_TASK = {
    "id": "t1-a", "kind": "multi_hop", "split": "dev", "question": "q",
    "gold_chunks": ["doc/s-1"], "answer_keywords": ["1209600", "336小时"],
    "required_tools": ["search_docs"], "negative": False, "max_steps": 6,
}
FAIL_TASK = {
    "id": "t1-b", "kind": "multi_hop", "split": "dev", "question": "q",
    "gold_chunks": ["doc/s-1"], "answer_keywords": ["1209600", "336小时"],
    "required_tools": ["search_docs"], "negative": False, "max_steps": 6,
}
NEG_TASK = {
    "id": "t4-c", "kind": "unanswerable", "split": "dev", "question": "q",
    "gold_chunks": [], "answer_keywords": [], "required_tools": ["search_docs"],
    "negative": True, "max_steps": 6,
}
TASKS = [POS_TASK, FAIL_TASK, NEG_TASK]

SNAPSHOT = {
    "profile": "fake", "model": "fake-model", "prompt_version": "v2",
    "prompt_sha256": "a" * 64,
    "loop": {"max_steps": 8, "max_total_tokens": 40000, "temperature": 0.0, "max_tokens": None},
    "context": {"strategy": "full"},
    "tools": ["search_docs", "read_section", "calc", "finish"],
    "tasks_sha256": "b" * 64, "tasks_count": 3, "split": "dev",
}


# ---------------- 事件构造（与 harness.trace 字段对齐） ----------------
def _tool_call(name, args, *, meta=None):
    return {
        "id": f"call-{name}", "name": name,
        "arguments_raw": json.dumps(args, ensure_ascii=False),
        "arguments_parsed": args, "valid_arguments": True, "tool_ms": 10.0,
        "result": {"ok": True, "content": "", "meta": meta or {}}, "observation_chars": 0,
    }


def _search(query, cids):
    return _tool_call("search_docs", {"query": query}, meta={
        "query": query, "count": len(cids),
        "results": [{"rank": i, "chunk_id": c} for i, c in enumerate(cids, 1)],
    })


def _finish(answer, citations=()):
    return _tool_call("finish", {"answer": answer, "citations": list(citations)}, meta={"finished": True})


def _step(step, calls, tokens=100):
    return {
        "type": "step", "step": step,
        "llm": {"usage": {"prompt_tokens": tokens - 20, "completion_tokens": 20, "total_tokens": tokens}},
        "tool_calls": calls,
    }


def _end(answer, citations=(), *, finished=True, stop_reason="finish", steps=2, tokens=300, latency_ms=1000.0):
    return {
        "type": "run_end", "run_id": "r-test", "finished": finished, "stop_reason": stop_reason,
        "steps": steps, "answer": answer, "citations": list(citations),
        "usage_total": {"prompt_tokens": tokens - 20, "completion_tokens": 20, "total_tokens": tokens},
        "latency_ms": latency_ms,
    }


def _events_success(task_id):
    q = "q"
    ans = "SESSION_COOKIE_AGE 默认 1209600 秒，即 336 小时 [1]"
    return [
        {"type": "run_start", "run_id": "r-1", "task_id": task_id, "question": q},
        _step(1, [_search(q, ["doc/s-1"])]),
        _step(2, [_finish(ans, ["doc/s-1"])]),
        _end(ans, ["doc/s-1"]),
    ]


def _events_missing_keyword(task_id):
    q = "q"
    ans = "默认 1209600 秒 [1]"          # 缺「336小时」，五类归因都不沾 -> 未归类
    return [
        {"type": "run_start", "run_id": "r-2", "task_id": task_id, "question": q},
        _step(1, [_search(q, ["doc/s-1"])]),
        _step(2, [_finish(ans, ["doc/s-1"])]),
        _end(ans, ["doc/s-1"]),
    ]


def _events_negative_ok(task_id):
    q = "q"
    ans = "文档中没有找到相关信息"
    return [
        {"type": "run_start", "run_id": "r-3", "task_id": task_id, "question": q},
        _step(1, [_search(q, ["doc/s-9"])]),
        _step(2, [_finish(ans, [])]),
        _end(ans, []),
    ]


def make_batch(tmp_path: Path, entries: list[tuple[str, list[dict] | None]], batch_id="batch-x") -> Path:
    """entries: [(task_id, events 或 None=不写轨迹)]；同时写 meta.json / results.jsonl。"""
    batch_dir = tmp_path / batch_id
    (batch_dir / "traces").mkdir(parents=True, exist_ok=True)
    (batch_dir / "meta.json").write_text(json.dumps({
        "batch_id": batch_id, "created_at": "2026-12-28T00:00:00+08:00", "updated_at": "2026-12-28T00:00:00+08:00",
        "snapshot": SNAPSHOT, "snapshot_hash": "c" * 64, "completed": [tid for tid, _ in entries],
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = []
    for tid, events in entries:
        if events is not None:
            (batch_dir / "traces" / f"{tid}.jsonl").write_text(
                "\n".join(json.dumps(e, ensure_ascii=False) for e in events) + "\n", encoding="utf-8"
            )
        lines.append(json.dumps({
            "task_id": tid, "trace_file": f"traces/{tid}.jsonl", "finished": True,
        }, ensure_ascii=False))
    (batch_dir / "results.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return batch_dir


# ---------------- 打分与汇总 ----------------
def test_score_batch_aggregate_and_rows(tmp_path):
    batch_dir = make_batch(tmp_path, [
        ("t1-a", _events_success("t1-a")),
        ("t1-b", _events_missing_keyword("t1-b")),
        ("t4-c", _events_negative_ok("t4-c")),
    ])
    report = score_batch(batch_dir, TASKS, corpus=CORPUS)

    assert report["batch_id"] == "batch-x"
    assert report["n_results"] == 3 and report["n_scored"] == 3
    assert report["snapshot"] == SNAPSHOT and report["snapshot_hash"] == "c" * 64
    assert report["missing_traces"] == [] and report["unknown_tasks"] == [] and report["unfinished"] == []

    agg = report["aggregate"]
    assert agg["n"] == 3
    assert agg["success_rate"] == round(2 / 3, 4)
    assert agg["citation_hit_rate"] == 1.0          # 正样本 2 题都引到了 gold（t1-b 是缺关键词，不是引用问题）
    assert agg["section_hit_rate"] == 1.0
    assert agg["refusal_accuracy"] == 1.0           # 负样本 1 题拒答
    assert agg["failure_counts"]["unclassified"] == 1

    by_kind = report["by_kind"]
    assert set(by_kind) == {"multi_hop", "unanswerable"}
    assert by_kind["multi_hop"]["n"] == 2 and by_kind["multi_hop"]["success_rate"] == 0.5
    assert by_kind["multi_hop"]["citation_hit_rate"] == 1.0
    assert by_kind["unanswerable"]["n"] == 1 and by_kind["unanswerable"]["citation_hit_rate"] is None
    assert by_kind["unanswerable"]["avg_steps"] == 2

    rows = {r["task_id"]: r for r in report["tasks"]}
    assert rows["t1-a"]["success"] is True and rows["t1-a"]["primary_failure"] is None
    assert rows["t1-b"]["success"] is False and rows["t1-b"]["primary_failure"] is None
    assert rows["t1-b"]["result"]["keyword_missing"] == ["336小时"]
    assert rows["t4-c"]["negative"] is True and rows["t4-c"]["success"] is True
    assert rows["t1-a"]["process"]["total_tokens"] == 300
    assert rows["t1-a"]["trace_file"] == "traces/t1-a.jsonl"
    assert "failures" in rows["t1-b"] and "process" in rows["t1-b"] and "result" in rows["t1-b"]


def test_markdown_sections_and_content(tmp_path):
    batch_dir = make_batch(tmp_path, [
        ("t1-a", _events_success("t1-a")),
        ("t1-b", _events_missing_keyword("t1-b")),
        ("t4-c", _events_negative_ok("t4-c")),
    ])
    report = score_batch(batch_dir, TASKS, corpus=CORPUS)
    md = render_markdown(report)

    assert md.startswith("# 评测报告 · batch-x")
    assert "配置：profile `fake` · 模型 `fake-model` · prompt `v2`" in md
    assert "任务集：`3` 题 · split `dev`" in md
    assert "## 总览" in md and "| 任务成功率 | 66.7% |" in md
    assert "| 引用命中率（chunk 级） | 100.0% |" in md
    assert "| 负样本拒答正确率 | 100.0% |" in md
    assert "## 按任务类型" in md and "| multi_hop | 2 | 50.0% | 100.0% | 100.0% |" in md
    assert "## 失败归因（primary_failure）" in md and "失败 1 题。" in md
    assert "| 未归类 | 1 | 100.0% |" in md
    assert "| t1-b | multi_hop | dev | 失败 | 未归类 |" in md
    assert "| t1-a | multi_hop | dev | 成功 | — |" in md
    assert "## 失败题" in md
    assert "- `t1-b`（multi_hop）→ 未归类：" in md and "缺关键词=['336小时']" in md
    assert "不重新调用模型" in md
    assert "t4-c" in md and "| 成功 |" in md       # 负样本 t4-c 也是成功


def test_markdown_all_success_has_no_failure_section(tmp_path):
    batch_dir = make_batch(tmp_path, [("t1-a", _events_success("t1-a"))])
    report = score_batch(batch_dir, TASKS, corpus=CORPUS)
    md = render_markdown(report)
    assert "没有失败题。" in md
    assert "## 失败题" not in md
    assert "| 未归类 |" not in md


def test_missing_trace_and_unknown_task(tmp_path):
    batch_dir = make_batch(tmp_path, [
        ("t1-a", None),                 # 没写轨迹文件
        ("t9-zzz", None),               # 任务集里没有这道题
    ])
    report = score_batch(batch_dir, TASKS, corpus=CORPUS)

    assert report["n_results"] == 2 and report["n_scored"] == 1
    assert report["missing_traces"] == ["t1-a"]
    assert report["unknown_tasks"] == ["t9-zzz"]
    row = report["tasks"][0]
    assert row["task_id"] == "t1-a"
    assert row["success"] is False
    assert row["result"]["complete"] is False
    assert row["primary_failure"] == "non_convergence"
    assert report["unfinished"] == ["t1-a"]
    assert report["aggregate"]["finished_rate"] == 0.0

    md = render_markdown(report)
    assert "缺轨迹 1 题" in md and "任务集里找不到 1 题" in md


def test_generate_report_writes_json_and_md(tmp_path):
    batch_dir = make_batch(tmp_path, [
        ("t1-a", _events_success("t1-a")),
        ("t4-c", _events_negative_ok("t4-c")),
    ])
    tasks_path = tmp_path / "tasks.jsonl"
    tasks_path.write_text(
        "\n".join(json.dumps(t, ensure_ascii=False) for t in TASKS) + "\n", encoding="utf-8"
    )

    report, json_path, md_path = generate_report(batch_dir, tasks_path=tasks_path, corpus=CORPUS)
    assert json_path == batch_dir / "report.json" and md_path == batch_dir / "report.md"
    assert json_path.exists() and md_path.exists()

    loaded = json.loads(json_path.read_text(encoding="utf-8"))
    assert loaded["batch_id"] == "batch-x"
    assert loaded["aggregate"]["n"] == 2 and loaded["aggregate"]["success_rate"] == 1.0
    assert len(loaded["tasks"]) == 2
    assert md_path.read_text(encoding="utf-8") == render_markdown(loaded)

    # write_report 单独调用也一致
    p1, p2 = write_report(batch_dir, report)
    assert p1 == json_path and p2 == md_path


def test_score_batch_rejects_bad_batches(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(RunnerError, match="缺少 meta.json"):
        score_batch(empty, TASKS, corpus=CORPUS)

    no_results = tmp_path / "no-results"
    no_results.mkdir()
    (no_results / "meta.json").write_text(json.dumps({"batch_id": "x"}), encoding="utf-8")
    with pytest.raises(RunnerError, match="没有任何结果"):
        score_batch(no_results, TASKS, corpus=CORPUS)

    bad_meta = tmp_path / "bad-meta"
    bad_meta.mkdir()
    (bad_meta / "meta.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(RunnerError, match="不是合法 JSON"):
        score_batch(bad_meta, TASKS, corpus=CORPUS)
