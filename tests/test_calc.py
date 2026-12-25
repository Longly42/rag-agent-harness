import pytest

from harness.tools import build_default_tools
from harness.tools.calc import CalcError, evaluate, format_number


@pytest.fixture
def toolbox():
    return build_default_tools(search_client=object())


@pytest.mark.parametrize(
    "expr,expected",
    [
        ("12*7", "84"),
        ("(1+2)*3", "9"),
        ("0.1+0.2", "0.3"),
        ("2**10", "1024"),
        ("-5 + 2", "-3"),
        ("7 // 2", "3"),
        ("7 % 2", "1"),
        ("abs(-3.5)", "3.5"),
        ("round(7/3, 2)", "2.33"),
        ("max(1, 5, 3)", "5"),
        ("min(2.5, 1)", "1"),
    ],
)
def test_arithmetic(expr, expected):
    assert format_number(evaluate(expr)) == expected


@pytest.mark.parametrize(
    "expr",
    [
        "",
        "1/0",
        "__import__('os').system('echo hi')",
        "open('x')",
        "(1).real",
        "x + 1",
        "2**101",
        "True + 1",
        "abs()",
        "round(1.23, 2.5)",
    ],
)
def test_rejects_unsafe_or_invalid(expr):
    with pytest.raises(CalcError):
        evaluate(expr)


def test_tool_success_and_failure(toolbox):
    ok = toolbox.execute("calc", {"expression": "1200*0.8+35"})
    assert ok.ok is True
    assert ok.content == "995"
    assert ok.meta["value"] == 995

    bad = toolbox.execute("calc", {"expression": "1/0"})
    assert bad.ok is False
    assert bad.meta["error"] == "calc_error"
