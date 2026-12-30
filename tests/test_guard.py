"""风控三件套单测（step13）：CallBudget / CircuitBreaker / PermissionPolicy + Toolbox 接入。"""
from __future__ import annotations

from harness.guard import CallBudget, CircuitBreaker, PermissionPolicy
from harness.tools import Tool, Toolbox, build_default_tools
from harness.tools.base import success


class DummyTool(Tool):
    name = "write_doc"
    description = "假危险工具"
    parameters = {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}

    def __init__(self):
        self.calls: list[dict] = []

    def execute(self, arguments):
        self.calls.append(dict(arguments))
        return success("written")


def test_call_budget_limits_calls_and_tokens():
    unlimited = CallBudget()
    assert unlimited.can_call() and unlimited.exhausted_by() is None
    unlimited.record({"total_tokens": 999})
    assert unlimited.can_call(), "0 = 不限"

    b = CallBudget(max_calls=2, max_tokens=100)
    assert b.can_call() and b.exhausted_by() is None
    b.record({"total_tokens": 60})
    assert b.can_call() and b.calls == 1 and b.tokens == 60
    b.record({"total_tokens": 10})
    assert not b.can_call() and b.exhausted_by() == "call_budget"

    t = CallBudget(max_calls=5, max_tokens=50)
    t.record({"total_tokens": 50})
    assert not t.can_call() and t.exhausted_by() == "token_budget"
    t.record()   # 失败尝试没有 usage，也要占一次调用预算
    assert t.calls == 2 and t.tokens == 50
    assert t.snapshot() == {"calls": 2, "tokens": 50, "max_calls": 5, "max_tokens": 50}


def test_circuit_breaker_opens_and_half_opens():
    now = [100.0]
    cb = CircuitBreaker(failure_threshold=2, cooldown_s=30, clock=lambda: now[0])
    assert cb.state == "closed" and cb.allow()
    cb.record_failure()
    assert cb.state == "closed" and cb.allow()
    cb.record_failure()
    assert cb.state == "open" and not cb.allow()

    now[0] += 29
    assert not cb.allow()
    now[0] += 1
    assert cb.state == "half_open" and cb.allow()       # 冷却到点，放行一次探测
    assert cb.state == "open" and not cb.allow()        # 探测还没回来，不放第二个
    cb.record_success()
    assert cb.state == "closed" and cb.consecutive_failures == 0 and cb.allow()

    # 半开探测再失败 -> 立刻重新打开并重新计时
    cb.record_failure()
    cb.record_failure()
    now[0] += 30
    assert cb.allow()
    cb.record_failure()
    assert cb.state == "open" and not cb.allow()


def test_circuit_breaker_disabled_when_threshold_zero():
    cb = CircuitBreaker(failure_threshold=0)
    for _ in range(10):
        cb.record_failure()
    assert cb.allow() and cb.state == "closed"


def test_permission_policy_allowlist_and_confirm():
    pol = PermissionPolicy(allow={"write_doc"})
    assert pol.check("write_doc", {}) is None
    reason = pol.check("calc", {})
    assert reason is not None and "白名单" in reason
    assert PermissionPolicy().check("anything", {}) is None

    pol2 = PermissionPolicy(requires_confirm={"write_doc"})
    assert "没有确认回调" in pol2.check("write_doc", {"path": "a"})

    seen = []
    pol3 = PermissionPolicy(requires_confirm={"write_doc"},
                            confirm=lambda n, a: seen.append((n, a)) or False)
    reason = pol3.check("write_doc", {"path": "a"})
    assert "未通过人工确认" in reason and seen == [("write_doc", {"path": "a"})]

    pol4 = PermissionPolicy(requires_confirm={"write_doc"}, confirm=lambda n, a: True)
    assert pol4.check("write_doc", {"path": "a"}) is None

    def boom(n, a):
        raise RuntimeError("确认界面崩了")

    reason = PermissionPolicy(requires_confirm={"write_doc"}, confirm=boom).check("write_doc", {})
    assert "确认过程异常" in reason and "已拒绝" in reason


def test_toolbox_denies_by_permission_without_executing():
    tool = DummyTool()
    blocked = Toolbox([tool], permission=PermissionPolicy(requires_confirm={"write_doc"}))
    res = blocked.execute("write_doc", {"path": "x"})
    assert res.ok is False and res.meta["error"] == "permission_denied"
    assert "权限拒绝" in res.content and tool.calls == []

    approved_args = []
    ok_box = Toolbox([tool], permission=PermissionPolicy(
        requires_confirm={"write_doc"},
        confirm=lambda n, a: approved_args.append((n, a)) or True,
    ))
    res2 = ok_box.execute("write_doc", '{"path": "y"}')
    assert res2.ok is True and tool.calls == [{"path": "y"}]
    assert approved_args == [("write_doc", {"path": "y"})], "确认回调应看到结构化参数"

    deny_box = Toolbox([tool], permission=PermissionPolicy(allow={"other"}))
    assert deny_box.execute("write_doc", {"path": "z"}).meta["error"] == "permission_denied"
    assert tool.calls == [{"path": "y"}], "被拒绝的调用不能真的执行工具"


def test_build_default_tools_accepts_permission():
    tb = build_default_tools(search_client=object(),
                             permission=PermissionPolicy(allow={"finish"}))
    res = tb.execute("calc", {"expression": "1+1"})
    assert res.ok is False and res.meta["error"] == "permission_denied"
    default = build_default_tools(search_client=object())
    assert default.execute("calc", {"expression": "1+1"}).ok is True
