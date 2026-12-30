import copy
import json

import pytest

from harness import loop as loop_mod
from harness.config import Settings
from harness.llm import ChatResult, LLMError, ToolCall, Usage
from harness.loop import LoopConfig, RunResult, run_task
from harness.tools import build_default_tools
from harness.trace import read_trace, summarize_trace

SETTINGS = Settings(api_key="sk-test", base_url="https://example.com/v1", model="demo")


class FakeSearchClient:
    def __init__(self):
        self.calls = []

    def search(self, query, top_k=4):
        self.calls.append((query, top_k))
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


def finish_call(cid="call_f", answer="答案", citations=("doc-1",)):
    return ToolCall(cid, "finish", json.dumps({"answer": answer, "citations": list(citations)}, ensure_ascii=False))


def calc_call(cid="call_c", expression="1+1"):
    return ToolCall(cid, "calc", json.dumps({"expression": expression}))


@pytest.fixture
def toolbox():
    return build_default_tools(search_client=FakeSearchClient())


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

    monkeypatch.setattr(loop_mod, "chat", fake_chat)
    return state


def test_finish_on_first_step(monkeypatch, toolbox):
    state = install(monkeypatch, [make_resp([finish_call()])])
    result = run_task("测试问题", task_id="t1", toolbox=toolbox, settings=SETTINGS, write_trace=False)

    assert result.finished is True
    assert result.stop_reason == "finish"
    assert result.answer == "答案"
    assert result.citations == ["doc-1"]
    assert result.steps == 1
    assert result.usage_total == {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
    assert result.trace_path is None

    first_call = state["calls"][0]
    assert [t["function"]["name"] for t in first_call["tools"]] == ["search_docs", "read_section", "calc", "finish"]
    assert first_call["temperature"] == 0.0
    sent = state["messages"][0]
    assert sent[0]["role"] == "system" and sent[1] == {"role": "user", "content": "测试问题"}

    data = result.to_dict()
    assert data["finished"] is True and data["task_id"] == "t1"


def test_search_then_finish_with_trace(monkeypatch, toolbox, tmp_path):
    responses = [
        make_resp([ToolCall("c1", "search_docs", '{"query": "django cookie", "top_k": 2}')]),
        make_resp([finish_call("c2", "原因是 cookie 域不匹配", ("doc-1",))]),
    ]
    state = install(monkeypatch, responses)
    trace_path = tmp_path / "run1" / "trace.jsonl"

    result = run_task(
        "为什么登录后又跳回登录页",
        task_id="t-search",
        toolbox=toolbox,
        settings=SETTINGS,
        trace_path=trace_path,
    )

    assert result.finished is True and result.steps == 2
    assert result.usage_total == {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30}
    assert result.trace_path == str(trace_path)

    # 第二次调用时，messages 里应包含 assistant(tool_calls) 和 role=tool 的 observation
    second_messages = state["messages"][1]
    roles = [m["role"] for m in second_messages]
    assert roles == ["system", "user", "assistant", "tool"]
    assert second_messages[2]["tool_calls"][0]["function"]["name"] == "search_docs"
    assert second_messages[3]["tool_call_id"] == "c1"
    assert "doc-1" in second_messages[3]["content"]

    events = read_trace(trace_path)
    assert [e["type"] for e in events] == ["run_start", "step", "step", "run_end"]
    start, step1, step2, end = events
    assert start["task_id"] == "t-search" and start["config"]["model"] == "demo"
    assert start["config_hash"] and len(start["config"]["prompt_sha256"]) == 64
    assert start["tools"] == ["search_docs", "read_section", "calc", "finish"]

    call_record = step1["tool_calls"][0]
    assert call_record["arguments_parsed"] == {"query": "django cookie", "top_k": 2}
    assert call_record["valid_arguments"] is True
    assert call_record["result"]["ok"] is True
    assert call_record["result"]["meta"]["count"] == 1
    assert call_record["observation_chars"] > 0

    assert step2["stop"] == "finish"
    assert end["finished"] is True and end["stop_reason"] == "finish" and end["steps"] == 2
    assert end["answer"] == "原因是 cookie 域不匹配"
    assert end["citations"] == ["doc-1"]
    assert summarize_trace(events)["complete"] is True


def test_invalid_tool_args_get_fed_back_and_recovered(monkeypatch, toolbox, tmp_path):
    responses = [
        make_resp([ToolCall("c1", "calc", '{"expression": "1/0"}')]),
        make_resp([finish_call("c2", "算不出来", ())]),
    ]
    state = install(monkeypatch, responses)
    trace_path = tmp_path / "trace.jsonl"

    result = run_task("除零", toolbox=toolbox, settings=SETTINGS, trace_path=trace_path)
    assert result.finished is True and result.steps == 2
    assert result.citations == []

    events = read_trace(trace_path)
    bad_record = events[1]["tool_calls"][0]
    assert bad_record["result"]["ok"] is False
    assert bad_record["result"]["meta"]["error"] == "calc_error"
    train = state["messages"][1]
    assert train[-1]["role"] == "tool" and "计算失败" in train[-1]["content"]


def test_bad_json_arguments_recorded_as_invalid(monkeypatch, toolbox):
    responses = [
        make_resp([ToolCall("c1", "calc", "{oops")]),
        make_resp([finish_call()]),
    ]
    install(monkeypatch, responses)
    result = run_task("坏参数", toolbox=toolbox, settings=SETTINGS, write_trace=False)
    assert result.finished is True
    assert result.steps == 2


def test_max_steps(monkeypatch, toolbox, tmp_path):
    responses = [make_resp([calc_call("c1", "1+1")]), make_resp([calc_call("c2", "2+2")])]
    install(monkeypatch, responses)
    trace_path = tmp_path / "trace.jsonl"

    result = run_task(
        "一直算",
        toolbox=toolbox,
        settings=SETTINGS,
        config=LoopConfig(max_steps=2),
        trace_path=trace_path,
    )
    assert result.finished is False
    assert result.stop_reason == "max_steps"
    assert result.steps == 2
    end = read_trace(trace_path)[-1]
    assert end["stop_reason"] == "max_steps" and end["finished"] is False


def test_loop_detected(monkeypatch, toolbox, tmp_path):
    install(monkeypatch, [make_resp([calc_call("c1", "1+1")])])
    trace_path = tmp_path / "trace.jsonl"

    result = run_task("死循环", toolbox=toolbox, settings=SETTINGS, trace_path=trace_path)
    assert result.finished is False
    assert result.stop_reason == "loop_detected"
    assert result.steps == 3
    events = read_trace(trace_path)
    step_events = [e for e in events if e["type"] == "step"]
    assert len(step_events) == 3
    assert step_events[-1]["stop"] == "loop_detected"


def test_token_budget_stops_before_next_call(monkeypatch, toolbox, tmp_path):
    install(monkeypatch, [make_resp([calc_call("c1", "1+1")], tokens=(100, 100, 200))])
    trace_path = tmp_path / "trace.jsonl"
    result = run_task(
        "预算",
        toolbox=toolbox,
        settings=SETTINGS,
        config=LoopConfig(max_steps=5, max_total_tokens=100),
        trace_path=trace_path,
    )
    assert result.finished is False
    assert result.stop_reason == "token_budget"
    assert result.steps == 1
    state_calls = read_trace(trace_path)
    assert sum(1 for e in state_calls if e["type"] == "step") == 1


def test_no_finish_when_model_returns_text(monkeypatch, toolbox):
    install(monkeypatch, [make_resp(content="我直接回答")])
    result = run_task("直接答", toolbox=toolbox, settings=SETTINGS, write_trace=False)
    assert result.finished is False
    assert result.stop_reason == "no_finish"
    assert result.answer == "我直接回答"
    assert result.steps == 1


def test_llm_error_recorded(monkeypatch, toolbox, tmp_path):
    install(monkeypatch, [LLMError("LLM 调用失败（AuthenticationError）：401")])
    trace_path = tmp_path / "trace.jsonl"
    result = run_task("报错", toolbox=toolbox, settings=SETTINGS, trace_path=trace_path)
    assert result.finished is False
    assert result.stop_reason == "llm_error"
    assert result.steps == 1
    events = read_trace(trace_path)
    assert events[1]["llm"]["error"].startswith("LLM 调用失败")
    assert events[1]["stop"] == "llm_error"
    assert events[-1]["stop_reason"] == "llm_error"


def test_result_dataclass_defaults():
    r = RunResult(run_id="x", task_id=None, finished=False, stop_reason="max_steps")
    d = r.to_dict()
    assert d["citations"] == [] and d["usage_total"]["total_tokens"] == 0


def test_step_reminder_injected_near_limit(monkeypatch, toolbox, tmp_path):
    responses = [
        make_resp([calc_call("c1", "1+1")]),
        make_resp([calc_call("c2", "2+2")]),
        make_resp([finish_call()]),
    ]
    state = install(monkeypatch, responses)
    trace_path = tmp_path / "trace.jsonl"
    result = run_task(
        "快没步数了",
        toolbox=toolbox,
        settings=SETTINGS,
        config=LoopConfig(max_steps=3),
        trace_path=trace_path,
    )
    assert result.finished is True and result.steps == 3
    third_messages = state["messages"][2]
    reminders = [m for m in third_messages if m["role"] == "user" and "[harness 提醒]" in m.get("content", "")]
    assert reminders and "剩余 1 步" in reminders[-1]["content"]
    event = [e for e in read_trace(trace_path) if e["type"] == "step"][-1]
    assert event["reminder"] and "剩余 1 步" in event["reminder"]


def test_token_budget_reminder(monkeypatch, toolbox):
    responses = [
        make_resp([calc_call("c1", "1+1")], tokens=(50, 35, 85)),
        make_resp([finish_call()], tokens=(10, 5, 15)),
    ]
    state = install(monkeypatch, responses)
    result = run_task(
        "快超预算",
        toolbox=toolbox,
        settings=SETTINGS,
        config=LoopConfig(max_steps=8, max_total_tokens=100),
        write_trace=False,
    )
    assert result.finished is True
    second_messages = state["messages"][1]
    assert any(
        m["role"] == "user" and "[harness 提醒]" in m.get("content", "") and "预算" in m.get("content", "")
        for m in second_messages
    )


def test_window_context_truncates_old_observations_in_prompt(monkeypatch, tmp_path):
    from harness.context import ContextConfig

    class BigSearch:
        def search(self, query, top_k=4):
            return [
                {
                    "rank": 1,
                    "chunk_id": "doc-1",
                    "score": 0.9,
                    "doc_id": "doc",
                    "title_path": "X > 配置",
                    "url": "https://docs/x",
                    "text": "很长的正文" * 100,
                }
            ]

    tb = build_default_tools(search_client=BigSearch())
    responses = [
        make_resp([ToolCall("c1", "search_docs", '{"query": "q"}')]),
        make_resp([calc_call("c2", "1+1")]),
        make_resp([calc_call("c3", "2+2")]),
        make_resp([finish_call("c4", "答", ("doc-1",))]),
    ]
    state = install(monkeypatch, responses)
    cfg = LoopConfig(max_steps=8, context=ContextConfig(strategy="window", keep_steps=2, old_obs_chars=40))
    trace_path = tmp_path / "trace.jsonl"

    result = run_task("窗口策略", toolbox=tb, settings=SETTINGS, config=cfg, trace_path=trace_path)
    assert result.finished is True and result.steps == 4

    fourth_messages = state["messages"][3]
    tool_msgs = [m for m in fourth_messages if m["role"] == "tool"]
    assert "截断" in tool_msgs[0]["content"] and len(tool_msgs[0]["content"]) < 200
    assert tool_msgs[-1]["content"] == "4"  # 最近一步完整保留

    events = read_trace(trace_path)
    start = events[0]
    assert start["config"]["context"]["strategy"] == "window"
    last_step = [e for e in events if e["type"] == "step"][-1]
    assert last_step["context"]["strategy"] == "window"
    assert last_step["context"]["chars_sent"] < last_step["context"]["chars_full"]


# ---------------- E2 控制策略（step12） ----------------
def test_invalid_control_rejected():
    with pytest.raises(ValueError):
        LoopConfig(control="smart")


def test_plan_execute_plan_call_then_react(monkeypatch, toolbox, tmp_path):
    responses = [
        make_resp(content="1. 先检索 cookie 配置\n2. 用 finish 提交 [doc-1]"),
        make_resp([finish_call("c1", "答案", ("doc-1",))]),
    ]
    state = install(monkeypatch, responses)
    trace_path = tmp_path / "plan" / "trace.jsonl"

    result = run_task(
        "Django cookie 配置在哪",
        config=LoopConfig(control="plan_execute"),
        toolbox=toolbox,
        settings=SETTINGS,
        trace_path=trace_path,
    )

    assert result.finished is True and result.steps == 1
    assert result.llm_calls == 2
    assert result.usage_total["total_tokens"] == 30       # 计划一次 + ReAct 一次，都要计费
    plan_call = state["calls"][0]
    assert plan_call["tools"] is None, "计划调用必须不带工具"
    sent_plan = state["messages"][0]
    assert sent_plan[-1]["role"] == "user" and "执行计划" in sent_plan[-1]["content"]

    sent_step = state["messages"][1]
    assert sent_step[-2]["role"] == "assistant" and "先检索" in sent_step[-2]["content"]
    assert sent_step[-1]["role"] == "user" and "[harness 计划]" in sent_step[-1]["content"]

    events = read_trace(trace_path)
    assert [e["type"] for e in events] == ["run_start", "plan", "step", "run_end"]
    plan_ev = events[1]
    assert plan_ev["injected"] is True and "先检索" in plan_ev["content"]
    assert plan_ev["llm"]["error"] is None and plan_ev["llm"]["usage"]["total_tokens"] == 15
    assert events[-1]["llm_calls"] == 2


def test_plan_execute_degrades_when_plan_call_fails(monkeypatch, toolbox, tmp_path):
    responses = [LLMError("plan boom"), make_resp([finish_call()])]
    state = install(monkeypatch, responses)
    trace_path = tmp_path / "plan_fail" / "trace.jsonl"

    result = run_task(
        "测试问题",
        config=LoopConfig(control="plan_execute"),
        toolbox=toolbox,
        settings=SETTINGS,
        trace_path=trace_path,
    )

    assert result.finished is True and result.steps == 1
    assert result.llm_calls == 2
    # 计划失败不注入计划，ReAct 第一步仍只有 system + user
    assert [m["role"] for m in state["messages"][1]] == ["system", "user"]
    events = read_trace(trace_path)
    plan_ev = [e for e in events if e["type"] == "plan"][0]
    assert plan_ev["injected"] is False and "plan boom" in plan_ev["llm"]["error"]
    assert plan_ev["llm"]["usage"] is None


def test_reflect_injects_after_tool_failure(monkeypatch, toolbox, tmp_path):
    responses = [
        make_resp([ToolCall("c1", "ghost_tool", "{}")]),
        make_resp([finish_call("c2", "答案", ("doc-1",))]),
    ]
    state = install(monkeypatch, responses)
    trace_path = tmp_path / "reflect" / "trace.jsonl"

    result = run_task(
        "测试问题",
        config=LoopConfig(control="reflect"),
        toolbox=toolbox,
        settings=SETTINGS,
        trace_path=trace_path,
    )

    assert result.finished is True and result.steps == 2
    sent2 = state["messages"][1]
    assert [m["role"] for m in sent2] == ["system", "user", "assistant", "tool", "user"]
    assert "[harness 反思]" in sent2[-1]["content"] and "ghost_tool" in sent2[-1]["content"]

    events = read_trace(trace_path)
    step1 = [e for e in events if e["type"] == "step"][0]
    assert step1["tool_calls"][0]["result"]["ok"] is False
    assert step1["reflection"].startswith("[harness 反思]") and "ghost_tool" in step1["reflection"]


def test_react_does_not_inject_reflection(monkeypatch, toolbox, tmp_path):
    responses = [
        make_resp([ToolCall("c1", "ghost_tool", "{}")]),
        make_resp([finish_call("c2", "答案", ("doc-1",))]),
    ]
    state = install(monkeypatch, responses)
    trace_path = tmp_path / "react" / "trace.jsonl"

    result = run_task("测试问题", toolbox=toolbox, settings=SETTINGS, trace_path=trace_path)

    assert result.finished is True and result.steps == 2
    sent2 = state["messages"][1]
    assert [m["role"] for m in sent2] == ["system", "user", "assistant", "tool"]
    step1 = [e for e in read_trace(trace_path) if e["type"] == "step"][0]
    assert "reflection" not in step1



# ---------------- 风控：单题调用预算（step13） ----------------
def test_max_llm_calls_stops_with_call_budget(monkeypatch, toolbox, tmp_path):
    responses = [
        make_resp([ToolCall("c1", "search_docs", '{"query": "django cookie"}')]),
        make_resp([finish_call("c2")]),
    ]
    state = install(monkeypatch, responses)
    trace_path = tmp_path / "budget" / "trace.jsonl"

    result = run_task(
        "测试问题",
        config=LoopConfig(max_llm_calls=1),
        toolbox=toolbox,
        settings=SETTINGS,
        trace_path=trace_path,
    )

    assert result.finished is False
    assert result.stop_reason == "call_budget"
    assert result.steps == 1 and result.llm_calls == 1
    assert len(state["calls"]) == 1, "第二次 LLM 调用根本不应发起"
    events = read_trace(trace_path)
    assert events[-1]["stop_reason"] == "call_budget" and events[-1]["finished"] is False


def test_max_llm_calls_counts_plan_call(monkeypatch, toolbox, tmp_path):
    responses = [make_resp(content="1. 先检索"), make_resp([finish_call("c1")])]
    state = install(monkeypatch, responses)
    trace_path = tmp_path / "budget_plan" / "trace.jsonl"

    result = run_task(
        "测试问题",
        config=LoopConfig(control="plan_execute", max_llm_calls=1),
        toolbox=toolbox,
        settings=SETTINGS,
        trace_path=trace_path,
    )

    assert result.stop_reason == "call_budget"
    assert result.steps == 0 and result.llm_calls == 1
    assert len(state["calls"]) == 1, "计划调用用完了预算，ReAct 一步都没跑"
    events = read_trace(trace_path)
    assert [e["type"] for e in events] == ["run_start", "plan", "run_end"]


def test_negative_max_llm_calls_rejected():
    with pytest.raises(ValueError):
        LoopConfig(max_llm_calls=-1)
