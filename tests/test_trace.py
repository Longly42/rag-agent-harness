import json

import pytest

from harness.trace import (
    TraceError,
    TraceWriter,
    config_hash,
    format_replay,
    read_trace,
    resolve_trace_path,
    summarize_trace,
)


def sample_events():
    return [
        {"type": "run_start", "run_id": "r1", "task_id": "t1", "question": "问题是啥", "config_hash": "abcdef123456", "config": {"model": "demo", "prompt_sha256": "00112233"}},
        {
            "type": "step",
            "step": 1,
            "llm": {"latency_ms": 1200.0, "usage": {"prompt_tokens": 60, "completion_tokens": 15, "total_tokens": 75}, "finish_reason": "tool_calls", "content": "", "reasoning_content": "先检索一下", "error": None},
            "tool_calls": [
                {
                    "id": "c1",
                    "name": "search_docs",
                    "arguments_raw": '{"query": "Django"}',
                    "arguments_parsed": {"query": "Django"},
                    "valid_arguments": True,
                    "tool_ms": 12.5,
                    "result": {"ok": True, "content": "[1] chunk_id: doc-1\n摘要：内容", "meta": {"count": 1}},
                    "observation_chars": 30,
                }
            ],
        },
        {
            "type": "step",
            "step": 2,
            "llm": {"latency_ms": 900.0, "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120}, "finish_reason": "tool_calls", "content": "", "reasoning_content": None, "error": None},
            "tool_calls": [
                {"id": "c2", "name": "finish", "arguments_raw": '{"answer": "答案", "citations": ["doc-1"]}', "arguments_parsed": {"answer": "答案", "citations": ["doc-1"]}, "valid_arguments": True, "tool_ms": 0.1, "result": {"ok": True, "content": "已提交最终答案。", "meta": {"finished": True, "answer": "答案", "citations": ["doc-1"]}}, "observation_chars": 8},
            ],
            "stop": "finish",
        },
        {"type": "run_end", "run_id": "r1", "task_id": "t1", "finished": True, "stop_reason": "finish", "steps": 2, "answer": "答案", "citations": ["doc-1"], "usage_total": {"prompt_tokens": 160, "completion_tokens": 35, "total_tokens": 195}, "latency_ms": 2500.0},
    ]


def test_config_hash_order_independent():
    assert config_hash({"a": 1, "b": [1, 2]}) == config_hash({"b": [1, 2], "a": 1})
    assert config_hash({"a": 1}) != config_hash({"a": 2})


def test_writer_and_read_roundtrip(tmp_path):
    events = sample_events()
    run_dir = tmp_path / "run1"
    with TraceWriter(run_dir) as writer:
        for event in events:
            writer.write(event)
    trace_file = run_dir / "trace.jsonl"
    assert resolve_trace_path(run_dir) == trace_file
    assert read_trace(trace_file) == events
    assert read_trace(run_dir) == events  # 传目录也行


def test_read_missing_and_bad_json(tmp_path):
    with pytest.raises(TraceError):
        read_trace(tmp_path / "nope.jsonl")

    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"type": "run_start"}\nnot-json\n', encoding="utf-8")
    with pytest.raises(TraceError) as exc_info:
        read_trace(bad)
    assert "第 2 行" in str(exc_info.value)


def test_summarize_complete_and_incomplete():
    summary = summarize_trace(sample_events())
    assert summary["run_id"] == "r1"
    assert summary["steps"] == 2
    assert summary["complete"] is True
    assert summary["finished"] is True
    assert summary["stop_reason"] == "finish"
    assert summary["citations"] == ["doc-1"]
    assert summary["usage_total"]["total_tokens"] == 195

    partial = summarize_trace(sample_events()[:2])
    assert partial["complete"] is False
    assert partial["finished"] is False
    assert partial["steps"] == 1


def test_format_replay_compact_and_full():
    text = format_replay(sample_events())
    assert "[run_start] run=r1 task=t1" in text
    assert "[step 1]" in text and "[step 2]" in text
    assert "thinking: 先检索一下" in text
    assert "-> search_docs" in text
    assert "ok=True" in text
    assert "chunk_id: doc-1" in text
    assert "[run_end] finished=True stop_reason=finish steps=2" in text
    assert "citations: doc-1" in text

    long_answer = "长" * 500
    events = sample_events()
    events[1]["tool_calls"][0]["result"]["content"] = "[1] " + long_answer
    compact = format_replay(events, preview_chars=80)
    full = format_replay(events, full=True)
    assert "(+420 chars)" in compact or "…(+4" in compact
    assert long_answer in full
    assert long_answer not in compact


def test_format_replay_without_run_end_or_start():
    events = [e for e in sample_events() if e["type"] == "step"]
    text = format_replay(events)
    assert "缺少 run_start" in text
    assert "缺失：轨迹不完整" in text


def test_cli_summary_and_replay(tmp_path, capsys):
    from harness import trace

    run_dir = tmp_path / "runX"
    run_dir.mkdir()
    (run_dir / "trace.jsonl").write_text(
        "\n".join(json.dumps(e, ensure_ascii=False) for e in sample_events()) + "\n",
        encoding="utf-8",
    )

    assert trace.main(["summary", str(run_dir)]) == 0
    out = capsys.readouterr().out
    assert json.loads(out)["run_id"] == "r1"

    assert trace.main(["replay", str(run_dir)]) == 0
    out2 = capsys.readouterr().out
    assert "[replay]" not in out2
    assert "[step 1]" in out2

    assert trace.main(["replay", str(tmp_path / "missing")]) == 1
