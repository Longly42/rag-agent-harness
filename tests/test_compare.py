"""批次对照单测：组解析、多轮均值/极差、相对基线变化、公平性校验与渲染（全部离线）。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from harness.eval import compare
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
        "id": "t1-a", "kind": "multi_hop", "split": "dev", "question": "q1",
        "gold_answer": "abc", "gold_chunks": ["doc/s-1"], "answer_keywords": ["abc"],
        "required_tools": ["search_docs"], "negative": False, "max_steps": 6,
    },
    {
        "id": "t4-b", "kind": "unanswerable", "split": "dev", "question": "q2",
        "gold_answer": "应拒答", "gold_chunks": [], "answer_keywords": [],
        "required_tools": ["search_docs"], "negative": True, "max_steps": 6,
    },
]


def _call(name, args, *, meta=None):
    return {
        "id": f"call-{name}", "name": name, "arguments_raw": json.dumps(args),
        "arguments_parsed": args, "valid_arguments": True, "tool_ms": 5.0,
        "result": {"ok": True, "content": "", "meta": meta or {}}, "observation_chars": 0,
    }


def _events(tid: str, tokens: int, *, latency_ms: float = 1000.0) -> list[dict]:
    if tid == "t1-a":
        answer, citations, search = "答案是 abc [1]", ["doc/s-1"], "doc/s-1"
    else:
        answer, citations, search = "文档中没有找到相关信息", [], "doc/s-9"
    step_tokens = tokens // 2
    steps = [
        {"type": "step", "step": 1,
         "llm": {"usage": {"prompt_tokens": step_tokens - 10, "completion_tokens": 10, "total_tokens": step_tokens}},
         "tool_calls": [_call("search_docs", {"query": "q"}, meta={"results": [{"rank": 1, "chunk_id": search}]})]},
        {"type": "step", "step": 2,
         "llm": {"usage": {"prompt_tokens": step_tokens - 10, "completion_tokens": 10, "total_tokens": step_tokens}},
         "tool_calls": [_call("finish", {"answer": answer, "citations": citations}, meta={"finished": True})]},
    ]
    return [
        {"type": "run_start", "run_id": f"r-{tid}", "task_id": tid, "question": "q"},
        *steps,
        {"type": "run_end", "run_id": f"r-{tid}", "finished": True, "stop_reason": "finish",
         "steps": 2, "answer": answer, "citations": citations,
         "usage_total": {"prompt_tokens": tokens - 20, "completion_tokens": 20, "total_tokens": tokens},
         "latency_ms": latency_ms},
    ]


def make_batch(
    tmp_path: Path,
    batch_id: str,
    *,
    profile: str,
    strategy: str,
    tokens: dict[str, int],
    model: str = "fake-model",
    tasks_sha: str = "b" * 64,
    latency_ms: float = 1000.0,
) -> Path:
    b = tmp_path / batch_id
    (b / "traces").mkdir(parents=True, exist_ok=True)
    snapshot = {
        "profile": profile, "model": model, "prompt_version": "v2", "prompt_sha256": "a" * 64,
        "loop": {"max_steps": 8, "max_total_tokens": 40000, "temperature": 0.0, "max_tokens": None},
        "context": {"strategy": strategy},
        "tools": ["search_docs", "read_section", "calc", "finish"],
        "tasks_sha256": tasks_sha, "tasks_count": len(TASKS), "split": "dev",
    }
    results = []
    for task in TASKS:
        tid = task["id"]
        ev = _events(tid, tokens[tid], latency_ms=latency_ms)
        (b / "traces" / f"{tid}.jsonl").write_text(
            "\n".join(json.dumps(x, ensure_ascii=False) for x in ev) + "\n", encoding="utf-8")
        results.append(json.dumps({
            "task_id": tid, "trace_file": f"traces/{tid}.jsonl", "finished": True,
            "answer": ev[-1]["answer"], "citations": ev[-1]["citations"],
        }, ensure_ascii=False))
    (b / "results.jsonl").write_text("\n".join(results) + "\n", encoding="utf-8")
    (b / "meta.json").write_text(json.dumps({
        "batch_id": batch_id, "created_at": "2026-12-29T00:00:00+08:00",
        "updated_at": "2026-12-29T00:00:00+08:00", "snapshot": snapshot,
        "snapshot_hash": "c" * 64, "completed": [t["id"] for t in TASKS],
    }, ensure_ascii=False), encoding="utf-8")
    return b


def _three_arms(tmp_path: Path, **kw):
    full_a = make_batch(tmp_path, "full-a", profile="baseline", strategy="full",
                        tokens={"t1-a": 300, "t4-b": 100}, **kw)
    full_b = make_batch(tmp_path, "full-b", profile="baseline", strategy="full",
                        tokens={"t1-a": 500, "t4-b": 300}, **kw)
    window = make_batch(tmp_path, "window-a", profile="window", strategy="window",
                        tokens={"t1-a": 150, "t4-b": 50}, **kw)
    summary = make_batch(tmp_path, "summary-a", profile="summary", strategy="summary",
                         tokens={"t1-a": 90, "t4-b": 30}, **kw)
    return full_a, full_b, window, summary


def test_parse_arm_spec():
    assert compare.parse_arm_spec("full=a,b") == ("full", ["a", "b"])
    assert compare.parse_arm_spec("window-a") == ("window-a", ["window-a"])
    with pytest.raises(compare.CompareError):
        compare.parse_arm_spec("=a,b")
    with pytest.raises(compare.CompareError):
        compare.parse_arm_spec("full=")


def test_compare_arms_mean_spread_and_deltas(tmp_path):
    full_a, full_b, window, summary = _three_arms(tmp_path)
    result = compare.compare_arms(
        {"full": [full_a, full_b], "window": [window], "summary": [summary]},
        base="full", tasks=TASKS, corpus=CORPUS,
    )
    assert result["base"] == "full" and result["warnings"] == []
    assert result["tasks"] == {"count": 2, "sha256": "b" * 64, "split": "dev"}

    full = result["arms"]["full"]
    assert full["n_runs"] == 2 and full["batches"] == ["full-a", "full-b"]
    assert full["context_strategy"] == "full"
    tok = full["metrics"]["avg_tokens"]
    assert tok["runs"] == [200.0, 400.0]
    assert tok["mean"] == 300.0 and tok["spread"] == 200.0
    assert full["metrics"]["success_rate"]["mean"] == 1.0
    assert full["metrics"]["success_rate"]["spread"] == 0.0

    win = result["arms"]["window"]
    assert win["context_strategy"] == "window"
    assert win["metrics"]["avg_tokens"]["mean"] == 100.0
    assert win["metrics"]["avg_tokens"]["spread"] is None          # 单批无波动
    assert win["metrics"]["refusal_accuracy"]["mean"] == 1.0

    d = result["deltas"]["window"]["avg_tokens"]
    assert d["abs"] == -200.0 and d["rel"] == round(-200 / 300, 4)
    ds = result["deltas"]["window"]["success_rate"]
    assert ds["abs"] == 0.0 and ds["rel"] == 0.0
    assert "full" not in result["deltas"]

    # summary 组：token 300 -> 60，降幅 -80%
    assert result["deltas"]["summary"]["avg_tokens"]["rel"] == -0.8


def test_rejects_unfair_or_incompatible_inputs(tmp_path):
    full_a, full_b, window, summary = _three_arms(tmp_path)

    with pytest.raises(compare.CompareError, match="base"):
        compare.compare_arms({"full": [full_a], "window": [window]}, base="nope", tasks=TASKS, corpus=CORPUS)
    with pytest.raises(compare.CompareError, match="至少需要两组"):
        compare.compare_arms({"full": [full_a]}, base="full", tasks=TASKS, corpus=CORPUS)
    with pytest.raises(compare.CompareError, match="不一致"):
        compare.compare_arms({"full": [full_a, window], "window": [window]},
                             base="full", tasks=TASKS, corpus=CORPUS)

    other_tasks = make_batch(tmp_path, "other-tasks", profile="baseline", strategy="full",
                             tokens={"t1-a": 100, "t4-b": 100}, tasks_sha="d" * 64)
    with pytest.raises(compare.CompareError, match="任务集"):
        compare.compare_arms({"full": [full_a], "other": [other_tasks]}, base="full", tasks=TASKS, corpus=CORPUS)

    with pytest.raises(compare.CompareError, match="批次不存在"):
        compare.compare_arms({"full": [full_a], "ghost": ["no-such-batch"]}, base="full", tasks=TASKS, corpus=CORPUS)

    # 模型不同：不拒绝，但必须出现在 warnings 里
    other_model = make_batch(tmp_path, "other-model", profile="window", strategy="window",
                             tokens={"t1-a": 100, "t4-b": 100}, model="another-model")
    res = compare.compare_arms({"full": [full_a], "window": [other_model]}, base="full", tasks=TASKS, corpus=CORPUS)
    assert res["warnings"] and "model" in res["warnings"][0]


def test_render_markdown_and_write(tmp_path):
    full_a, full_b, window, summary = _three_arms(tmp_path)
    other_model = make_batch(tmp_path, "window-m", profile="window", strategy="window",
                             tokens={"t1-a": 150, "t4-b": 50}, model="another-model")
    result = compare.compare_arms(
        {"full": [full_a, full_b], "window": [other_model], "summary": [summary]},
        base="full", tasks=TASKS, corpus=CORPUS,
    )
    md = compare.render_markdown(result)
    assert md.startswith("# 批次对照报告")
    assert "基线组：`full`" in md and "任务集：2 题" in md
    assert "⚠ 公平性提醒" in md and "model" in md
    assert "| 任务成功率 | 100.0%" in md
    assert "`full`（基线）" in md and "`window`" in md
    assert "## 相对基线变化（`full`）" in md
    assert "+66.7%" in md                        # window 平均 token 300→100，降幅 66.7%
    assert "E1 上下文策略重点" in md

    json_path, md_path = compare.write_compare(tmp_path / "cmp", result)
    assert json_path.exists() and md_path.exists()
    saved = json.loads(json_path.read_text(encoding="utf-8"))
    assert saved["arms"]["full"]["metrics"]["avg_tokens"]["spread"] == 200.0
    assert saved["deltas"]["window"]["avg_tokens"]["rel"] == round(-2 / 3, 4)


def test_cli_writes_outputs(tmp_path, monkeypatch):
    full_a, full_b, window, summary = _three_arms(tmp_path)
    monkeypatch.setattr(compare, "score_batch",
                        lambda bdir, tasks, corpus=None: score_batch(bdir, tasks, corpus=CORPUS))
    tasks_path = tmp_path / "tasks.jsonl"
    tasks_path.write_text("\n".join(json.dumps(t, ensure_ascii=False) for t in TASKS) + "\n", encoding="utf-8")
    out_dir = tmp_path / "out"

    rc = compare.main([
        "--arm", f"full={full_a},{full_b}",
        "--arm", f"window={window}",
        "--base", "full",
        "--tasks", str(tasks_path),
        "--out", str(out_dir),
    ])
    assert rc == 0
    assert (out_dir / "compare.json").exists() and (out_dir / "compare.md").exists()
    saved = json.loads((out_dir / "compare.json").read_text(encoding="utf-8"))
    assert saved["arms"]["full"]["n_runs"] == 2
    assert saved["arms"]["window"]["metrics"]["avg_tokens"]["mean"] == 100.0

    # 输入错误 -> 返回 1
    assert compare.main(["--arm", f"full={full_a}", "--arm", f"window={window}",
                         "--base", "nope", "--tasks", str(tasks_path)]) == 1


def test_cli_kind_filter_counts_only_that_kind(tmp_path, monkeypatch):
    full_a, full_b, window, summary = _three_arms(tmp_path)
    monkeypatch.setattr(compare, "score_batch",
                        lambda bdir, tasks, corpus=None: score_batch(bdir, tasks, corpus=CORPUS))
    tasks_path = tmp_path / "tasks.jsonl"
    tasks_path.write_text("\n".join(json.dumps(t, ensure_ascii=False) for t in TASKS) + "\n", encoding="utf-8")
    out_dir = tmp_path / "out-kind"

    rc = compare.main([
        "--arm", f"full={full_a}",
        "--arm", f"window={window}",
        "--base", "full",
        "--tasks", str(tasks_path),
        "--kind", "multi_hop",
        "--out", str(out_dir),
    ])
    assert rc == 0
    saved = json.loads((out_dir / "compare.json").read_text(encoding="utf-8"))
    assert saved["kinds"] == ["multi_hop"]
    assert saved["tasks"]["count"] == 1
    assert saved["arms"]["full"]["n_tasks"] == 1
    md = (out_dir / "compare.md").read_text(encoding="utf-8")
    assert "任务类型筛选" in md and "multi_hop" in md

    assert compare.main([
        "--arm", f"full={full_a}", "--arm", f"window={window}", "--base", "full",
        "--tasks", str(tasks_path), "--kind", "nope", "--out", str(out_dir),
    ]) == 1


def test_cli_kind_filter_counts_only_that_kind(tmp_path, monkeypatch):
    full_a, full_b, window, summary = _three_arms(tmp_path)
    monkeypatch.setattr(compare, "score_batch",
                        lambda bdir, tasks, corpus=None: score_batch(bdir, tasks, corpus=CORPUS))
    tasks_path = tmp_path / "tasks.jsonl"
    tasks_path.write_text("\n".join(json.dumps(t, ensure_ascii=False) for t in TASKS) + "\n", encoding="utf-8")
    out_dir = tmp_path / "out-kind"

    rc = compare.main([
        "--arm", f"full={full_a}",
        "--arm", f"window={window}",
        "--base", "full",
        "--tasks", str(tasks_path),
        "--kind", "multi_hop",
        "--out", str(out_dir),
    ])
    assert rc == 0
    saved = json.loads((out_dir / "compare.json").read_text(encoding="utf-8"))
    assert saved["kinds"] == ["multi_hop"]
    assert saved["tasks"]["count"] == 1
    assert saved["arms"]["full"]["n_tasks"] == 1
    md = (out_dir / "compare.md").read_text(encoding="utf-8")
    assert "任务类型筛选" in md and "multi_hop" in md

    assert compare.main([
        "--arm", f"full={full_a}", "--arm", f"window={window}", "--base", "full",
        "--tasks", str(tasks_path), "--kind", "nope", "--out", str(out_dir),
    ]) == 1
