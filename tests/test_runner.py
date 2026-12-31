"""跑批器单测：快照、续跑、冲突拒绝、故障注入、异常兜底（全部离线，不调模型）。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from harness.config import Settings
from harness.eval.runner import (
    FaultInjectingToolbox,
    RunnerError,
    build_snapshot,
    run_batch,
    select_tasks,
    tasks_sha256,
)
from harness.loop import LoopConfig, RunResult
from harness.profile import Profile
from harness.prompt import FIXED_RAG_PROMPT_VERSION, fixed_rag_prompt_sha256, system_prompt_sha256
from harness.tools import Toolbox
from harness.tools.base import Tool, ToolResult, success
from harness.trace import config_hash

SETTINGS = Settings(api_key="sk-test", base_url="http://localhost", model="fake-model")

TASKS = [
    {"id": "t1-a", "kind": "multi_hop", "split": "dev", "question": "dev 题 1", "max_steps": 4, "fault": None},
    {"id": "t3-b", "kind": "calc", "split": "dev", "question": "dev 题 2", "max_steps": 6, "fault": None},
    {"id": "t4-c", "kind": "unanswerable", "split": "test", "question": "test 题 1", "max_steps": 5, "fault": None},
    {
        "id": "t5-d", "kind": "fault_recovery", "split": "test", "question": "test 题 2", "max_steps": 7,
        "fault": {"kind": "tool_error_once", "tool": "search_docs", "times": 1, "message": "注入：检索超时"},
    },
]


def make_profile(name="fake", **loop_kw) -> Profile:
    return Profile(name=name, loop=LoopConfig(**loop_kw))


class FakeSearchTool(Tool):
    name = "search_docs"
    description = "假检索"
    parameters = {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}

    def __init__(self):
        self.calls: list[dict] = []

    def execute(self, arguments):
        self.calls.append(dict(arguments))
        return success("ok", echo=arguments.get("query"))


class FakeCalcTool(Tool):
    name = "calc"
    description = "假计算"
    parameters = {"type": "object", "properties": {}}

    def execute(self, arguments):
        return success("42")


class FakeRun:
    """替代 harness.loop.run_task：写一份最小合法轨迹并返回 RunResult。"""

    def __init__(self, fail_on: str | None = None):
        self.calls: list[dict] = []
        self.fail_on = fail_on

    def __call__(self, question, *, task_id=None, toolbox=None, settings=None, config=None,
                 trace_path=None, profile=None, **kwargs):
        self.calls.append({
            "task_id": task_id,
            "question": question,
            "toolbox": toolbox,
            "config": config,
            "settings": settings,
            "profile": profile,
        })
        if task_id == self.fail_on:
            raise RuntimeError("模拟崩溃")
        tp = Path(trace_path)
        tp.parent.mkdir(parents=True, exist_ok=True)
        run_id = f"run-{task_id}"
        events = [
            {"type": "run_start", "run_id": run_id, "task_id": task_id, "question": question},
            {"type": "step", "step": 1, "llm": {"usage": {"prompt_tokens": 4, "completion_tokens": 2, "total_tokens": 6}}, "tool_calls": []},
            {
                "type": "run_end", "run_id": run_id, "task_id": task_id,
                "finished": True, "stop_reason": "finish", "steps": 1,
                "answer": "答案", "citations": [],
                "usage_total": {"prompt_tokens": 4, "completion_tokens": 2, "total_tokens": 6},
                "latency_ms": 5.0,
            },
        ]
        tp.write_text("\n".join(json.dumps(e, ensure_ascii=False) for e in events) + "\n", encoding="utf-8")
        return RunResult(
            run_id=run_id, task_id=task_id, finished=True, stop_reason="finish",
            answer="答案", citations=[], steps=1,
            usage_total={"prompt_tokens": 4, "completion_tokens": 2, "total_tokens": 6},
            latency_ms=5.0, trace_path=str(tp),
        )


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def read_meta(batch_dir: Path) -> dict:
    return json.loads((batch_dir / "meta.json").read_text(encoding="utf-8"))


# ---------------- 快照 ----------------
def test_snapshot_contains_config_prompt_and_tasks_hash():
    profile = make_profile(max_steps=8, temperature=0.0)
    tasks = [t for t in TASKS if t["split"] == "dev"]
    snap = build_snapshot(profile, tasks, model="fake-model", split="dev", tools=["search_docs", "finish"])
    assert snap["profile"] == "fake"
    assert snap["model"] == "fake-model"
    assert snap["prompt_sha256"] == system_prompt_sha256()
    assert snap["loop"] == {
        "max_steps": 8, "max_total_tokens": 40000, "temperature": 0.0, "max_tokens": None,
        "control": "react", "max_llm_calls": 0, "pipeline": "agent",
    }
    assert snap["context"]["strategy"] == "full"
    assert snap["tools"] == ["search_docs", "finish"]
    assert snap["tasks_sha256"] == tasks_sha256(tasks)
    assert snap["tasks_count"] == 2 and snap["split"] == "dev"


def test_snapshot_for_fixed_rag_uses_its_own_prompt():
    profile = Profile(name="e3-fixed-rag", loop=LoopConfig(pipeline="fixed_rag"))
    snap = build_snapshot(profile, TASKS, model="fake-model", split="dev", tools=["search_docs", "finish"])
    assert snap["loop"]["pipeline"] == "fixed_rag"
    assert snap["prompt_version"] == FIXED_RAG_PROMPT_VERSION
    assert snap["prompt_sha256"] == fixed_rag_prompt_sha256()
    assert snap["prompt_sha256"] != system_prompt_sha256()


def test_tasks_sha256_is_stable_and_sensitive():
    assert tasks_sha256(TASKS) == tasks_sha256([dict(reversed(list(t.items()))) for t in TASKS])
    changed = [dict(TASKS[0], question="改过的题"), *TASKS[1:]]
    assert tasks_sha256(changed) != tasks_sha256(TASKS)


def test_select_tasks_split_done_limit():
    assert [t["id"] for t in select_tasks(TASKS, split="dev")] == ["t1-a", "t3-b"]
    assert [t["id"] for t in select_tasks(TASKS, split="test")] == ["t4-c", "t5-d"]
    assert [t["id"] for t in select_tasks(TASKS, split="test", done={"t4-c"})] == ["t5-d"]
    assert [t["id"] for t in select_tasks(TASKS, done={"t1-a"}, limit=2)] == ["t3-b", "t4-c"]
    with pytest.raises(RunnerError):
        select_tasks(TASKS, split="nope")


# ---------------- 跑批落盘 ----------------
def test_run_batch_writes_meta_results_traces(tmp_path):
    batch_dir = tmp_path / "batch-dev"
    fake = FakeRun()
    box = Toolbox([FakeSearchTool()])
    progress_log: list[tuple[int, int, str]] = []

    summary = run_batch(
        batch_dir, TASKS, profile=make_profile(), split="dev",
        run_fn=fake, settings=SETTINGS, toolbox=box,
        progress=lambda i, n, t, r: progress_log.append((i, n, t["id"])),
    )

    assert summary["n_selected"] == 2 and summary["n_run"] == 2 and summary["n_completed"] == 2
    assert progress_log == [(1, 2, "t1-a"), (2, 2, "t3-b")]

    meta = read_meta(batch_dir)
    assert meta["batch_id"] == "batch-dev"
    assert meta["completed"] == ["t1-a", "t3-b"]
    assert meta["snapshot_hash"] == config_hash(meta["snapshot"]) == summary["snapshot_hash"]
    assert meta["snapshot"]["model"] == "fake-model"
    assert meta["snapshot"]["tasks_count"] == 2 and meta["snapshot"]["split"] == "dev"
    assert meta["snapshot"]["tasks_sha256"] == tasks_sha256([t for t in TASKS if t["split"] == "dev"])

    rows = read_jsonl(batch_dir / "results.jsonl")
    assert [r["task_id"] for r in rows] == ["t1-a", "t3-b"]
    assert all(r["trace_file"] == f"traces/{r['task_id']}.jsonl" for r in rows)
    assert all("trace_path" not in r for r in rows)
    assert rows[0]["kind"] == "multi_hop" and rows[0]["split"] == "dev"
    assert (batch_dir / "traces" / "t1-a.jsonl").exists()
    assert (batch_dir / "traces" / "t3-b.jsonl").exists()

    # 题级 max_steps 覆盖 profile 默认值（8），settings / profile 名传给了 run_fn
    assert [c["config"].max_steps for c in fake.calls] == [4, 6]
    assert all(c["settings"] is SETTINGS and c["profile"] == "fake" for c in fake.calls)
    assert all(c["toolbox"] is box for c in fake.calls)   # 无故障题不包故障层


def test_resume_skips_done_tasks(tmp_path):
    batch_dir = tmp_path / "batch-resume"
    fake = FakeRun()
    box = Toolbox([FakeSearchTool()])
    profile = make_profile()

    s1 = run_batch(batch_dir, TASKS, profile=profile, split="dev", run_fn=fake,
                   settings=SETTINGS, toolbox=box, limit=1)
    assert s1["n_run"] == 1 and [c["task_id"] for c in fake.calls] == ["t1-a"]

    s2 = run_batch(batch_dir, TASKS, profile=profile, split="dev", run_fn=fake,
                   settings=SETTINGS, toolbox=box, resume=True)
    assert s2["n_done_before"] == 1 and s2["n_run"] == 1 and s2["n_completed"] == 2
    assert [c["task_id"] for c in fake.calls] == ["t1-a", "t3-b"]
    rows = read_jsonl(batch_dir / "results.jsonl")
    assert [r["task_id"] for r in rows] == ["t1-a", "t3-b"]
    assert read_meta(batch_dir)["completed"] == ["t1-a", "t3-b"]

    # 全部完成后再续跑：一题都不跑，结果不重复
    s3 = run_batch(batch_dir, TASKS, profile=profile, split="dev", run_fn=fake,
                   settings=SETTINGS, toolbox=box, resume=True)
    assert s3["n_run"] == 0 and len(fake.calls) == 2
    assert len(read_jsonl(batch_dir / "results.jsonl")) == 2


def test_existing_batch_requires_resume_or_force(tmp_path):
    batch_dir = tmp_path / "batch-conflict"
    box = Toolbox([FakeSearchTool()])
    profile = make_profile()
    run_batch(batch_dir, TASKS, profile=profile, split="dev", run_fn=FakeRun(),
              settings=SETTINGS, toolbox=box)

    with pytest.raises(RunnerError, match="批次已存在"):
        run_batch(batch_dir, TASKS, profile=profile, split="dev", run_fn=FakeRun(),
                  settings=SETTINGS, toolbox=box)

    # --force：清空旧结果重跑
    fake = FakeRun()
    s = run_batch(batch_dir, TASKS, profile=profile, split="dev", run_fn=fake,
                  settings=SETTINGS, toolbox=box, force=True)
    assert s["n_run"] == 2 and len(fake.calls) == 2
    rows = read_jsonl(batch_dir / "results.jsonl")
    assert [r["task_id"] for r in rows] == ["t1-a", "t3-b"]

    with pytest.raises(RunnerError, match="不能同时使用"):
        run_batch(batch_dir, TASKS, profile=profile, split="dev", resume=True, force=True,
                  settings=SETTINGS, toolbox=box)


def test_resume_rejected_when_snapshot_differs(tmp_path):
    batch_dir = tmp_path / "batch-snap"
    box = Toolbox([FakeSearchTool()])
    run_batch(batch_dir, TASKS, profile=make_profile(temperature=0.0), split="dev",
              run_fn=FakeRun( ), settings=SETTINGS, toolbox=box, limit=1)

    # 1) 配置变了（temperature）→ 拒绝续跑
    with pytest.raises(RunnerError, match="快照不一致"):
        run_batch(batch_dir, TASKS, profile=make_profile(temperature=0.5), split="dev",
                  run_fn=FakeRun(), settings=SETTINGS, toolbox=box, resume=True)

    # 2) model 变了 → 拒绝
    other_model = Settings(api_key="sk-test", base_url="http://localhost", model="other-model")
    with pytest.raises(RunnerError, match="快照不一致"):
        run_batch(batch_dir, TASKS, profile=make_profile(temperature=0.0), split="dev",
                  run_fn=FakeRun(), settings=other_model, toolbox=box, resume=True)

    # 3) 任务集变了 → 拒绝
    changed = [dict(TASKS[0], question="改过的题"), *TASKS[1:]]
    with pytest.raises(RunnerError, match="快照不一致"):
        run_batch(batch_dir, changed, profile=make_profile(temperature=0.0), split="dev",
                  run_fn=FakeRun(), settings=SETTINGS, toolbox=box, resume=True)

    # 原配置 + 原任务集仍然可以正常续跑
    s = run_batch(batch_dir, TASKS, profile=make_profile(temperature=0.0), split="dev",
                  run_fn=FakeRun(), settings=SETTINGS, toolbox=box, resume=True)
    assert s["n_run"] == 1 and s["n_completed"] == 2


def test_runner_exception_recorded_and_batch_continues(tmp_path):
    batch_dir = tmp_path / "batch-exc"
    fake = FakeRun(fail_on="t1-a")
    s = run_batch(batch_dir, TASKS, profile=make_profile(), split="dev", run_fn=fake,
                  settings=SETTINGS, toolbox=Toolbox([FakeSearchTool()]))
    assert s["n_run"] == 2

    rows = read_jsonl(batch_dir / "results.jsonl")
    assert [r["task_id"] for r in rows] == ["t1-a", "t3-b"]
    bad, good = rows
    assert bad["finished"] is False and bad["stop_reason"] == "runner_exception"
    assert bad["error"] == "RuntimeError: 模拟崩溃"
    assert bad["trace_file"] == "traces/t1-a.jsonl"
    assert bad["usage_total"] == {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    assert good["finished"] is True and "trace_file" in good
    assert read_meta(batch_dir)["completed"] == ["t1-a", "t3-b"]


# ---------------- 故障注入 ----------------
def test_fault_injecting_toolbox_fails_once_then_recovers():
    search = FakeSearchTool()
    box = FaultInjectingToolbox(Toolbox([search, FakeCalcTool()]), TASKS[3]["fault"])

    first = box.execute("search_docs", '{"query": "q"}')
    assert first.ok is False and first.meta["error"] == "injected_fault"
    assert first.content == "注入：检索超时" and box.injected == 1
    assert search.calls == []                    # 被拦下的调用没有真正执行

    second = box.execute("search_docs", '{"query": "q"}')
    assert second.ok is True and second.meta["echo"] == "q"
    assert search.calls == [{"query": "q"}]
    third = box.execute("search_docs", '{"query": "q2"}')
    assert third.ok is True and len(search.calls) == 2     # 只拦 times=1 次

    other = FaultInjectingToolbox(Toolbox([FakeSearchTool(), FakeCalcTool()]), TASKS[3]["fault"])
    assert other.execute("calc", "{}").ok is True          # 别的工具不受影响
    assert other.injected == 0
    assert other.execute("no_such_tool", "{}").meta["error"] == "unknown_tool"


def test_run_batch_wraps_fault_toolbox_per_task(tmp_path):
    batch_dir = tmp_path / "batch-fault"
    fake = FakeRun()
    box = Toolbox([FakeSearchTool()])
    run_batch(batch_dir, TASKS, profile=make_profile(), split="test", run_fn=fake,
              settings=SETTINGS, toolbox=box)
    by_id = {c["task_id"]: c["toolbox"] for c in fake.calls}
    assert by_id["t4-c"] is box                             # 无 fault 不包装
    wrapper = by_id["t5-d"]
    assert isinstance(wrapper, FaultInjectingToolbox)
    assert wrapper.names() == ["search_docs"]               # specs/get/names 仍然可用

    # 故障按题重置：再跑一次同一个故障题，拿到的是新的包装（注入计数从 0 开始）
    batch2 = tmp_path / "batch-fault-2"
    fake2 = FakeRun()
    run_batch(batch2, TASKS, profile=make_profile(), split="test", run_fn=fake2,
              settings=SETTINGS, toolbox=box)
    w2 = {c["task_id"]: c["toolbox"] for c in fake2.calls}["t5-d"]
    assert isinstance(w2, FaultInjectingToolbox) and w2 is not wrapper and w2.injected == 0



# ---------------- 风控：批次熔断（step13） ----------------
def test_circuit_breaker_stops_batch_and_resume_finishes(tmp_path):
    profile = make_profile()
    fixed = FakeRun()
    calls: list[str] = []

    def flaky_run(question, **kw):
        tid = kw.get("task_id")
        calls.append(tid)
        if tid == "t1-a":
            raise RuntimeError("额度用尽 / 模拟连续故障")
        return fixed(question, **kw)

    batch_dir = tmp_path / "batch-breaker"
    summary = run_batch(
        batch_dir, TASKS, profile=profile, split="dev", run_fn=flaky_run,
        settings=SETTINGS, toolbox=Toolbox([]), max_consecutive_errors=1,
    )

    assert summary["stopped_early"] is True
    assert summary["n_run"] == 1 and calls == ["t1-a"]      # 第二题（t3-b）没跑
    assert summary["abort"]["reason"] == "circuit_open"
    assert summary["abort"]["consecutive_errors"] == 1 and summary["abort"]["remaining"] == 1
    meta = read_meta(batch_dir)
    assert meta["completed"] == ["t1-a"]
    assert meta["aborted"]["reason"] == "circuit_open"

    # 续跑：补上剩下的 t3-b，aborted 标记清掉
    summary2 = run_batch(
        batch_dir, TASKS, profile=profile, split="dev",
        run_fn=lambda q, **kw: fixed(q, **kw),
        settings=SETTINGS, toolbox=Toolbox([]), resume=True, max_consecutive_errors=1,
    )
    assert summary2["stopped_early"] is False and summary2["n_run"] == 1
    assert summary2["n_completed"] == 2
    assert "aborted" not in read_meta(batch_dir)


def test_circuit_breaker_resets_on_success(tmp_path):
    profile = make_profile()
    fixed = FakeRun()
    failing = {"t1-a", "t4-c"}

    def run_fn(question, **kw):
        if kw.get("task_id") in failing:
            raise RuntimeError("间歇故障")
        return fixed(question, **kw)

    summary = run_batch(
        tmp_path / "batch-reset", TASKS, profile=profile, split="all", run_fn=run_fn,
        settings=SETTINGS, toolbox=Toolbox([]), max_consecutive_errors=2,
    )
    # t1-a 失败 -> t3-b 成功（计数清零）-> t4-c 失败 -> t5-d 成功：从未连续 2 次
    assert summary["stopped_early"] is False
    assert summary["n_run"] == 4 and summary["n_completed"] == 4


def test_circuit_breaker_ignores_model_behavior_stops(tmp_path):
    """no_finish / max_steps 属于模型行为，不触发熔断。"""
    profile = make_profile()
    calls: list[str] = []

    def bad_model(question, **kw):
        calls.append(kw.get("task_id"))
        tp = Path(kw["trace_path"])
        tp.parent.mkdir(parents=True, exist_ok=True)
        tp.write_text("", encoding="utf-8")
        return RunResult(
            run_id="r-" + kw["task_id"], task_id=kw["task_id"], finished=False,
            stop_reason="no_finish", answer="", citations=[], steps=1,
            usage_total={"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            latency_ms=1.0, trace_path=str(tp),
        )

    summary = run_batch(
        tmp_path / "batch-model-stop", TASKS, profile=profile, split="dev", run_fn=bad_model,
        settings=SETTINGS, toolbox=Toolbox([]), max_consecutive_errors=1,
    )
    assert summary["stopped_early"] is False and summary["n_run"] == 2 and len(calls) == 2
