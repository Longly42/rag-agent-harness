import pytest

from harness.context import ContextConfig, build_context, context_stats


def make_transcript():
    long_obs = "[1] chunk_id: doc-a\n" + "很长的正文" * 120 + "\nchunk_id: doc-b"
    return [
        {"role": "system", "content": "SYS"},
        {"role": "user", "content": "问题"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "search_docs", "arguments": '{"query": "q1"}'}}],
        },
        {"role": "tool", "tool_call_id": "c1", "name": "search_docs", "content": long_obs},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "calc", "arguments": '{"expression": "1+1"}'}}],
        },
        {"role": "tool", "tool_call_id": "c2", "name": "calc", "content": "2"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "c3", "type": "function", "function": {"name": "calc", "arguments": '{"expression": "2+2"}'}}],
        },
        {"role": "tool", "tool_call_id": "c3", "name": "calc", "content": "4"},
    ]


def test_config_validation():
    with pytest.raises(ValueError):
        ContextConfig(strategy="nope")
    with pytest.raises(ValueError):
        ContextConfig(keep_steps=0)
    with pytest.raises(ValueError):
        ContextConfig(old_obs_chars=-1)
    with pytest.raises(ValueError):
        ContextConfig(summary_max_chars=50)
    assert ContextConfig().to_dict()["strategy"] == "full"


def test_full_returns_copy():
    messages = make_transcript()
    sent = build_context(messages, ContextConfig(strategy="full"))
    assert sent == messages
    assert sent is not messages


def test_window_truncates_only_old_observations():
    messages = make_transcript()
    snapshot = [dict(m) for m in messages]
    cfg = ContextConfig(strategy="window", keep_steps=2, old_obs_chars=30)
    sent = build_context(messages, cfg)

    assert len(sent) == len(messages)
    assert [m["role"] for m in sent] == [m["role"] for m in messages]

    old_obs = sent[3]["content"]
    assert "…[截断，原文" in old_obs
    assert len(old_obs) < 120
    assert sent[3]["tool_call_id"] == "c1" and sent[3]["name"] == "search_docs"
    # 最近两步完整保留
    assert sent[5]["content"] == "2"
    assert sent[7]["content"] == "4"
    # 入参不被修改
    assert messages == snapshot
    assert len(messages[3]["content"]) > 500


def test_window_no_truncation_within_window():
    messages = make_transcript()
    cfg = ContextConfig(strategy="window", keep_steps=10, old_obs_chars=30)
    assert build_context(messages, cfg) == messages


def test_window_drops_old_notes_keeps_recent_notes():
    messages = make_transcript()
    note_old = {"role": "user", "content": "[harness 提醒] 旧提醒-1"}
    note_recent = {"role": "user", "content": "[harness 提醒] 新提醒-3"}
    messages.insert(4, note_old)  # 跟 c1 同一段（旧）
    messages.append(note_recent)  # 跟 c3 同一段（新）
    sent = build_context(messages, ContextConfig(strategy="window", keep_steps=2, old_obs_chars=30))
    contents = [m.get("content", "") for m in sent]
    assert note_old["content"] not in contents
    assert note_recent["content"] in contents


def test_summary_compresses_old_steps_and_keeps_chunk_ids():
    messages = make_transcript()
    snapshot = [dict(m) for m in messages]
    cfg = ContextConfig(strategy="summary", keep_steps=2, summary_obs_chars=40, summary_max_chars=600)
    sent = build_context(messages, cfg)

    # head(2) + 摘要 user(1) + 最近两步(assistant+tool)*2 = 7
    assert [m["role"] for m in sent] == ["system", "user", "user", "assistant", "tool", "assistant", "tool"]
    summary = sent[2]["content"]
    assert summary.startswith("【历史摘要】")
    assert "第 1 步 search_docs" in summary
    assert "已出现的 chunk_id：" in summary and "doc-a" in summary
    # 旧长文不再出现
    assert "很长的正文" * 10 not in summary
    assert all("很长的正文" * 10 not in str(m.get("content", "")) for m in sent)
    # 最近两步完整
    assert sent[4]["content"] == "2"
    assert sent[6]["content"] == "4"
    assert messages == snapshot


def test_summary_truncates_to_max_chars():
    messages = make_transcript()
    cfg = ContextConfig(strategy="summary", keep_steps=1, summary_obs_chars=60, summary_max_chars=100)
    sent = build_context(messages, cfg)
    summary = sent[2]["content"]
    assert len(summary) <= 100
    assert summary.endswith("…（略）")


def test_summary_skips_when_within_window():
    messages = make_transcript()
    cfg = ContextConfig(strategy="summary", keep_steps=3)
    assert build_context(messages, cfg) == messages


def test_context_stats_shows_saving():
    messages = make_transcript()
    for strategy in ("window", "summary"):
        cfg = ContextConfig(strategy=strategy, keep_steps=1)
        sent = build_context(messages, cfg)
        stats = context_stats(messages, sent, strategy)
        assert stats["strategy"] == strategy
        assert stats["chars_sent"] < stats["chars_full"]
        assert stats["messages_full"] == len(messages)
        assert stats["messages_sent"] == len(sent)


def test_no_segments_returns_copy():
    messages = [{"role": "system", "content": "S"}, {"role": "user", "content": "Q"}]
    for strategy in ("window", "summary"):
        assert build_context(messages, ContextConfig(strategy=strategy)) == messages
