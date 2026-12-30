"""风控三件套（step13）：调用预算 / 熔断 / 工具权限确认。

为什么单独成模块，而不散进 loop / runner / tools：
    三件事服务的是同一个问题——「让 Agent 跑批的时候，出错能自己停、越权能拦住、
    花钱有上限」。规则本身很短，但要能被三处分别引用、又能脱离模型单独单测；
    放进各自的调用点，测试就得带着整个 loop 或 runner 跑。

三件套各管一段：
    CallBudget       单题预算：LLM 调用次数上限 + token 上限（0 表示不限）。
                     loop 每次调模型前问 can_call()，调完 record(usage)；超了以
                     stop_reason=call_budget / token_budget 收尾，不冒充答案。
    CircuitBreaker   调用熔断：连续失败达到阈值就打开，冷却期内拒绝新调用；
                     冷却后放行一次半开探测，成功复位、失败立刻再打开。
                     runner 用它在连续 N 题异常时提前停批（剩下的留着 --resume）。
    PermissionPolicy 工具权限：白名单 + 需人工确认的工具集合；没有确认回调或
                     回调返回 False 一律拒绝（error=permission_denied）。
                     Toolbox.execute 在参数校验前过这一层，拒绝结果照常回填给模型。
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable


# ---------------- 调用预算 ----------------
@dataclass
class CallBudget:
    """单题 LLM 调用预算。max_calls=0 / max_tokens=0 表示该项不限。"""

    max_calls: int = 0
    max_tokens: int = 0
    calls: int = 0
    tokens: int = 0

    def can_call(self) -> bool:
        if self.max_calls and self.calls >= self.max_calls:
            return False
        if self.max_tokens and self.tokens >= self.max_tokens:
            return False
        return True

    def exhausted_by(self) -> str | None:
        """超了哪一项：'call_budget' / 'token_budget'；没超返回 None。"""
        if self.max_calls and self.calls >= self.max_calls:
            return "call_budget"
        if self.max_tokens and self.tokens >= self.max_tokens:
            return "token_budget"
        return None

    def record(self, usage: dict[str, int] | None = None) -> None:
        """记一次调用（失败的尝试也要记：它同样算一次调用预算）。"""
        self.calls += 1
        if usage:
            self.tokens += int(usage.get("total_tokens", 0) or 0)

    def snapshot(self) -> dict[str, Any]:
        return {
            "calls": self.calls,
            "tokens": self.tokens,
            "max_calls": self.max_calls,
            "max_tokens": self.max_tokens,
        }


# ---------------- 熔断 ----------------
class CircuitBreaker:
    """连续失败计数熔断器。

    failure_threshold <= 0 表示不熔断（一直放行）。
    状态：closed（正常）→ open（冷却中，拒绝）→ half_open（冷却到点，放行一次探测）。
    """

    def __init__(
        self,
        failure_threshold: int = 0,
        cooldown_s: float = 60.0,
        *,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.failure_threshold = max(0, int(failure_threshold))
        self.cooldown_s = float(cooldown_s)
        self._clock = clock
        self.consecutive_failures = 0
        self.opened_at: float | None = None
        self._state = "closed"

    @property
    def state(self) -> str:
        if self._state == "open" and self.opened_at is not None:
            if self._clock() - self.opened_at >= self.cooldown_s:
                return "half_open"
        return self._state

    def allow(self) -> bool:
        """现在能不能放行一次调用。"""
        if self.failure_threshold <= 0:
            return True
        st = self.state
        if st == "open":
            return False
        if st == "half_open":
            # 半开：放行探测，先切回 open 计时；探测成功 record_success 复位，失败立刻重开
            self._state = "open"
            self.opened_at = self._clock()
            return True
        return True

    def record_success(self) -> None:
        self.consecutive_failures = 0
        self.opened_at = None
        self._state = "closed"

    def record_failure(self) -> None:
        self.consecutive_failures += 1
        if self.failure_threshold and self.consecutive_failures >= self.failure_threshold:
            self._state = "open"
            self.opened_at = self._clock()

    def snapshot(self) -> dict[str, Any]:
        return {
            "state": self.state,
            "consecutive_failures": self.consecutive_failures,
            "failure_threshold": self.failure_threshold,
            "opened_at": self.opened_at,
        }


# ---------------- 工具权限 ----------------
@dataclass
class PermissionPolicy:
    """工具权限策略。

    allow: 允许的工具名集合；None 表示不设白名单（全部已知工具放行）。
    requires_confirm: 执行前必须人工确认的工具名集合。
    confirm: 确认回调 (tool_name, arguments) -> bool；缺省时需确认的工具一律拒绝
             （非交互跑批里没人点确认，默认拒绝比默认放行安全）。
    """

    allow: set[str] | None = None
    requires_confirm: set[str] = field(default_factory=set)
    confirm: Callable[[str, dict[str, Any]], bool] | None = None

    def check(self, name: str, arguments: dict[str, Any]) -> str | None:
        """返回 None = 放行；返回字符串 = 拒绝原因（写进 ToolResult.content）。"""
        if self.allow is not None and name not in self.allow:
            return f"工具 {name!r} 不在白名单 {sorted(self.allow)} 内"
        if name in self.requires_confirm:
            if self.confirm is None:
                return f"工具 {name!r} 需要人工确认，但当前没有确认回调，已拒绝"
            try:
                approved = bool(self.confirm(name, dict(arguments)))
            except Exception as exc:  # 确认回调自己炸了也不能当成同意
                return f"工具 {name!r} 的确认过程异常（{type(exc).__name__}: {exc}），已拒绝"
            if not approved:
                return f"工具 {name!r} 未通过人工确认，已拒绝"
        return None
