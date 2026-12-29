"""人工抽检单测：分层抽样、抽检单渲染、判定校验、人机一致率（全部离线）。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from harness.eval import audit
from harness.eval.report import score_batch
from harness.tools.corpus_store import CorpusStore

CORPUS = CorpusStore(
    [
        {"chunk_id": "doc/s-1", "doc_id": "doc", "title_path": "设置 > 会话"},
        {"chunk_id": "doc/s-2", "doc_id": "doc", "title_path": "设置 > 会话"},
        {"chunk_id": "doc/s-9", "doc_id": "doc", "title_path": "设置 > 其他"},
    ]
)

TASKS = [
    {
        "id": "t1-a", "kind": "multi_hop", "split": "dev", "question": "多跳通过题",
        "gold_answer": "1209600 秒，即 336 小时", "gold_chunks": ["doc/s-1"],
        "answer_keywords": ["1209600", "336小时"], "required_tools": ["search_docs"],
        "negative": False, "max_steps": 6,
    },
    {
        "id": "t1-b", "kind": "multi_hop", "split": "dev", "question": "多跳缺关键词题",
        "gold_answer": "1209600 秒，即 336 小时", "gold_chunks": ["doc/s-1"],
        "answer_keywords": ["1209600", "336小时"], "required_tools": ["search_docs"],
        "negative": False, "max_steps": 6,
    },
    {
        "id": "t2-c", "kind": "compare", "split": "dev", "question": "对比通过题",
        "gold_answer": "A 与 B 的区别", "gold_chunks": ["doc/s-2"],
        "answer_keywords": ["区别"], "required_tools": ["search_docs"],
        "negative": False, "max_steps": 6,
    },
    {
        "id": "t2-d", "kind": "compare", "split": "dev", "question": "对比未完成题",
        "gold_answer": "A 与 B 的区别", "gold_chunks": ["doc/s-2"],
        "answer_keywords": ["区别"], "required_tools": ["search_docs"],
        "negative": False, "max_steps": 6,
    },
    {
        "id": "t4-e", "kind": "unanswerable", "split": "dev", "question": "拒答通过题",
        "gold_answer": "应明确拒答", "gold_chunks": [], "answer_keywords": [],
        "required_tools": ["search_docs"], "negative": True, "max_steps": 6,
    },
]
TASKS_BY_ID = {t["id"]: t for t in TASKS}

SNAPSHOT = {
    "profile": "fake", "model": "fake-model", "prompt_version": "v2",
    "prompt_sha256": "a" * 64,
    "loop": {"max_steps": 8, "max_total_tokens": 40000, "temperature": 0.0, "max_tokens": None},
    "context": {"strategy": "full"}, "tools": ["search_docs"],
    "tasks_sha256": "b" * 64, "tasks_count": 5, "split": "dev",
}


def _call(name, args, *, ok=True, meta=None):
    return {
        "id": f"call-{name}", "name": name, "arguments_raw": json.dumps(args),
        "arguments_parsed": args, "valid_arguments": True, "tool_ms": 5.0,
        "result": {"ok": ok, "content": "", "meta": meta or {}}, "observation_chars": 0,
    }


def _events_success(tid, answer="1209600 秒，即 336 小时 [1]", citations=("doc/s-1",), search="doc/s-1"):
    return [
        {"type": "run_start", "run_id": f"r-{tid}", "task_id": tid, "question": "q"},
        {"type": "step", "step": 1, "llm": {"usage": {"prompt_tokens": 60, "completion_tokens": 10, "total_tokens": 70}},
         "tool_calls": [_call("search_docs", {"query": "q"}, meta={
             "results": [{"rank": 1, "chunk_id": search}]})]},
        {"type": "step", "step": 2, "llm": {"usage": {"prompt_tokens": 60, "completion_tokens": 10, "total_tokens": 70}},
         "tool_calls": [_call("finish", {"answer": answer, "citations": list(citations)},
                              meta={"finished": True})]},
        {"type": "run_end", "run_id": f"r-{tid}", "finished": True, "stop_reason": "finish",
         "steps": 2, "answer": answer, "citations": list(citations),
         "usage_total": {"prompt_tokens": 120, "completion_tokens": 20, "total_tokens": 140},
         "latency_ms": 1000.0},
    ]


def _events_unfinished(tid):
    return [
        {"type": "run_start", "run_id": f"r-{tid}", "task_id": tid, "question": "q"},
        {"type": "step", "step": 1, "llm": {"usage": {"prompt_tokens": 50, "completion_tokens": 10, "total_tokens": 60}},
         "tool_calls": [_call("search_docs", {"query": "q"}, meta={"results": []})]},
        {"type": "run_end", "run_id": f"r-{tid}", "finished": False, "stop_reason": "max_steps",
         "steps": 1, "answer": "没收敛的答案", "citations": [],
         "usage_total": {"prompt_tokens": 50, "completion_tokens": 10, "total_tokens": 60},
         "latency_ms": 500.0},
    ]


def make_batch(tmp_path: Path, batch_id: str = "fake-dev") -> Path:
    b = tmp_path / batch_id
    (b / "traces").mkdir(parents=True)
    traces = {
        "t1-a": _events_success("t1-a"),
        "t1-b": _events_success("t1-b", answer="默认 1209600 秒 [1]", citations=("doc/s-1",)),
        "t2-c": _events_success("t2-c", answer="区别在于 [1]", citations=("doc/s-2",), search="doc/s-2"),
        "t2-d": _events_unfinished("t2-d"),
        "t4-e": _events_success("t4-e", answer="文档中未涉及。", citations=()),
    }
    results = []
    for tid, ev in traces.items():
        (b / "traces" / f"{tid}.jsonl").write_text(
            "\n".join(json.dumps(e, ensure_ascii=False) for e in ev) + "\n", encoding="utf-8")
        end = ev[-1]
        results.append(json.dumps({
            "task_id": tid, "trace_file": f"traces/{tid}.jsonl",
            "answer": end["answer"], "citations": end["citations"], "finished": end["finished"],
        }, ensure_ascii=False))
    (b / "results.jsonl").write_text("\n".join(results) + "\n", encoding="utf-8")
    (b / "meta.json").write_text(json.dumps({
        "batch_id": batch_id, "created_at": "2026-12-29T00:00:00+08:00",
        "updated_at": "2026-12-29T00:00:00+08:00", "snapshot": SNAPSHOT,
        "snapshot_hash": "c" * 64, "completed": list(traces),
    }, ensure_ascii=False), encoding="utf-8")
    return b


def test_select_sample_failed_first_and_stratified():
    report = {"tasks": [
        {"task_id": "a", "kind": "k1", "success": True},
        {"task_id": "b", "kind": "k1", "success": False},
        {"task_id": "c", "kind": "k2", "success": True},
        {"task_id": "d", "kind": "k2", "success": True},
        {"task_id": "e", "kind": "k3", "success": False},
    ]}
    picked = audit.select_sample(report, sample=3, seed=0)
    ids = [r["task_id"] for r in picked]
    assert len(ids) == 3 and {"b", "e"} <= set(ids)        # 两道失败题必入样
    assert set(ids) - {"b", "e"} <= {"a", "c", "d"}        # 余下 1 个名额来自通过题
    assert ids == sorted(ids)                              # 保报告顺序
    picked_all = audit.select_sample(report, sample=10, seed=0)
    assert [r["task_id"] for r in picked_all] == ["a", "b", "c", "d", "e"]
    # 同 seed 可复现
    assert audit.select_sample(report, sample=4, seed=7) == audit.select_sample(report, sample=4, seed=7)
    with pytest.raises(audit.AuditError):
        audit.select_sample(report, sample=0)


def test_build_sheet_carries_answer_and_auto_reason(tmp_path):
    batch = make_batch(tmp_path)
    report = score_batch(batch, TASKS, corpus=CORPUS)
    from harness.eval.runner import read_results
    entries = audit.build_sheet(report, TASKS, results=read_results(batch / "results.jsonl"), sample=2, seed=0)
    assert [e["task_id"] for e in entries] == ["t1-b", "t2-d"]      # 两道失败题优先
    e1 = entries[0]
    assert e1["auto_verdict"] == "fail" and e1["auto_success"] is False
    assert "缺关键词" in e1["auto_reason"]
    assert e1["answer"] == "默认 1209600 秒 [1]" and e1["citations"] == ["doc/s-1"]
    assert e1["question"] == "多跳缺关键词题" and e1["gold_answer"].startswith("1209600")
    assert e1["verdict"] == "" and e1["note"] == ""
    e2 = entries[1]
    assert e2["answer"] == "没收敛的答案" and "归因=non_convergence" in e2["auto_reason"]


def test_write_sheet_and_render(tmp_path):
    batch = make_batch(tmp_path)
    report = score_batch(batch, TASKS, corpus=CORPUS)
    from harness.eval.runner import read_results
    entries = audit.build_sheet(report, TASKS, results=read_results(batch / "results.jsonl"), sample=3, seed=0)
    md_path, jsonl_path = audit.write_sheet(batch, entries, batch_id="fake-dev")
    md = md_path.read_text(encoding="utf-8")
    assert md.startswith("# 人工抽检单 · fake-dev") and "共抽 3 题" in md
    assert "**模型答案**" in md and "**参考答案（gold_answer）**" in md
    assert "**自动判分**：自动判分：失败" in md
    lines = [json.loads(x) for x in jsonl_path.read_text(encoding="utf-8").splitlines() if x.strip()]
    assert len(lines) == 3 and all(x["verdict"] == "" for x in lines)


def test_summarize_judgments_and_validation():
    entries = [
        {"task_id": "t1", "kind": "k", "question": "q1", "auto_verdict": "pass",
         "primary_failure": None, "success": True},
        {"task_id": "t2", "kind": "k", "question": "q2", "auto_verdict": "pass",
         "primary_failure": None, "success": True},
        {"task_id": "t3", "kind": "k", "question": "q3", "auto_verdict": "fail",
         "primary_failure": "non_convergence", "success": False},
        {"task_id": "t4", "kind": "k", "question": "q4", "auto_verdict": "fail",
         "primary_failure": "retrieval_miss", "success": False},
    ]
    judgments = [
        {"task_id": "t1", "verdict": "pass"},
        {"task_id": "t2", "verdict": "fail", "note": "答案关键词对但结论错了"},
        {"task_id": "t3", "verdict": "fail"},
        {"task_id": "t4", "verdict": "pass", "note": "人工认为能接受"},
    ]
    s = audit.summarize_judgments(entries, judgments)
    assert s["n_sampled"] == 4 and s["n_judged"] == 4 and s["n_unjudged"] == 0
    assert s["agree"] == 2 and s["agreement_rate"] == 0.5
    assert (s["agree_pass"], s["agree_fail"], s["auto_missed"], s["auto_false_alarm"]) == (1, 1, 1, 1)
    assert [d["task_id"] for d in s["disagreements"]] == ["t2", "t4"]
    assert s["disagreements"][0]["note"] == "答案关键词对但结论错了"
    md = audit.render_audit_md(s, batch_id="fake-dev")
    assert "人机一致率：50.0%" in md and "自动漏判（自动 pass、人工 fail） | 1" in md
    assert "**自动判分**" not in md and "自动漏判" in md and "t2" in md

    # 部分判定：没判的不进分母
    s2 = audit.summarize_judgments(entries, judgments[:2])
    assert s2["n_judged"] == 2 and s2["n_unjudged"] == 2 and s2["agreement_rate"] == 0.5
    assert s2["unjudged"] == ["t3", "t4"]

    with pytest.raises(audit.AuditError):
        audit.summarize_judgments(entries, [{"task_id": "nope", "verdict": "pass"}])
    with pytest.raises(audit.AuditError):
        audit.summarize_judgments(entries, [{"task_id": "t1", "verdict": "maybe"}])


def test_cli_sheet_then_judgments(tmp_path, monkeypatch):
    batch = make_batch(tmp_path)
    # CLI 走真实语料打分；这里注入假语料，单测不依赖同级 rag 项目
    monkeypatch.setattr(audit, "score_batch",
                        lambda bdir, tasks: score_batch(bdir, tasks, corpus=CORPUS))
    tasks_path = _write_tasks(tmp_path)
    rc = audit.main(["--batch", str(batch), "--tasks", str(tasks_path), "--sample", "3"])
    assert rc == 0
    sheet_jsonl = batch / audit.SHEET_JSONL
    assert (batch / audit.SHEET_MD).exists() and sheet_jsonl.exists()
    entries = [json.loads(x) for x in sheet_jsonl.read_text(encoding="utf-8").splitlines() if x.strip()]
    assert len(entries) == 3
    # 模拟人工填写：全部跟随自动判分，应 100% 一致
    for e in entries:
        e["verdict"] = e["auto_verdict"]
        e["note"] = "抽检一致"
    sheet_jsonl.write_text("\n".join(json.dumps(e, ensure_ascii=False) for e in entries) + "\n", encoding="utf-8")

    rc = audit.main(["--batch", str(batch), "--tasks", str(tasks_path), "--sample", "3",
                     "--judgments", str(sheet_jsonl)])
    assert rc == 0
    md = (batch / audit.AUDIT_MD).read_text(encoding="utf-8")
    assert "人机一致率：100.0%" in md and "分歧明细" not in md

    # 未知批次 -> 报错返回 1
    assert audit.main(["--batch", str(tmp_path / "missing")]) == 1


def _write_tasks(tmp_path: Path) -> Path:
    p = tmp_path / "tasks.jsonl"
    p.write_text("\n".join(json.dumps(t, ensure_ascii=False) for t in TASKS) + "\n", encoding="utf-8")
    return p
