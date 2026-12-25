"""calc 工具：安全算数（AST 白名单 + Decimal，不用 eval）。"""

from __future__ import annotations

import ast
import operator
from decimal import Decimal, InvalidOperation
from typing import Any

from harness.tools.base import Tool, ToolResult, failure, success

_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_ALLOWED_FUNCS = {"abs": abs, "round": round, "min": min, "max": max}


class CalcError(ValueError):
    pass


def _to_decimal(value: Any) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        raise CalcError(f"只支持数字，得到 {type(value).__name__}")
    return value if isinstance(value, Decimal) else Decimal(str(value))


def _eval_node(node: ast.AST) -> Any:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)

    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise CalcError("只支持数字常量")
        return Decimal(str(node.value))

    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_to_decimal(_eval_node(node.operand)))

    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left = _to_decimal(_eval_node(node.left))
        right = _to_decimal(_eval_node(node.right))
        if isinstance(node.op, ast.Pow):
            if abs(right) > 100:
                raise CalcError("指数绝对值不能超过 100")
            if right != right.to_integral_value():
                raise CalcError("指数必须是整数")
        if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0:
            raise CalcError("除数不能为 0")
        if isinstance(node.op, ast.Pow) and right < 0 and left == 0:
            raise CalcError("0 不能取负指数")
        return _BIN_OPS[type(node.op)](left, right)

    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        name = node.func.id
        if name not in _ALLOWED_FUNCS or node.keywords:
            raise CalcError(f"不支持的函数调用：{name}")
        values = [_eval_node(arg) for arg in node.args]
        if name in ("abs", "round"):
            if len(values) not in (1, 2):
                raise CalcError(f"{name} 参数个数不对")
            if name == "round" and len(values) == 2:
                digits = _to_decimal(values[1])
                if digits != digits.to_integral_value() or abs(digits) > 12:
                    raise CalcError("round 的位数必须是 ≤12 的整数")
                return round(_to_decimal(values[0]), int(digits))
            if name == "round":
                return round(_to_decimal(values[0]))
            return abs(_to_decimal(values[0]))
        if not values:
            raise CalcError(f"{name} 至少需要一个参数")
        return _ALLOWED_FUNCS[name](*(_to_decimal(v) for v in values))

    raise CalcError(f"不允许的语法：{type(node).__name__}")


def evaluate(expression: str) -> Decimal:
    text = expression.strip()
    if not text:
        raise CalcError("表达式为空")
    if len(text) > 200:
        raise CalcError("表达式过长")
    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError as exc:
        raise CalcError(f"表达式语法错误：{exc.msg}") from exc
    if sum(1 for _ in ast.walk(tree)) > 80:
        raise CalcError("表达式过于复杂")
    try:
        result = _eval_node(tree)
    except InvalidOperation as exc:
        raise CalcError("数值运算非法") from exc
    if not isinstance(result, Decimal) or not result.is_finite():
        raise CalcError("结果不是有限数")
    return result


def format_number(value: Decimal) -> str:
    """最多 12 位有效数字，去掉多余的 0。"""
    text = format(value, ".12g")
    if "e" in text or "E" in text:
        return text
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text or "0"


class CalcTool(Tool):
    name = "calc"
    description = (
        "计算四则运算、乘方与百分比的算术工具。"
        "支持 + - * / // % **、括号，以及 abs / round / min / max。"
        "涉及数字计算时用它，不要心算。"
    )
    parameters = {
        "type": "object",
        "properties": {
            "expression": {
                "type": "string",
                "minLength": 1,
                "maxLength": 200,
                "description": "纯算术表达式，例如 (1200*0.8)+35 或 round(7/3, 2)",
            }
        },
        "required": ["expression"],
        "additionalProperties": False,
    }

    def execute(self, arguments: dict[str, Any]) -> ToolResult:
        expression = str(arguments["expression"])
        try:
            value = evaluate(expression)
        except CalcError as exc:
            return failure(f"计算失败：{exc}", error="calc_error", expression=expression)
        text = format_number(value)
        number: int | float
        number = int(value) if value == value.to_integral_value() else float(value)
        return success(text, expression=expression, value=number)
