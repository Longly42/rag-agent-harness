import json

import pytest

from harness.tools import Tool, build_default_tools
from harness.tools.base import ToolResult, failure, success


def test_default_specs_and_flags():
    toolbox = build_default_tools(search_client=object())
    assert toolbox.names() == ["search_docs", "read_section", "calc", "finish"]
    specs = toolbox.specs()
    assert [s["function"]["name"] for s in specs] == toolbox.names()
    for spec in specs:
        assert spec["type"] == "function"
        assert spec["function"]["parameters"]["type"] == "object"
    assert toolbox.get("finish").is_terminal is True
    assert all(toolbox.get(n).is_terminal is False for n in ("search_docs", "read_section", "calc"))


def test_unknown_tool():
    toolbox = build_default_tools(search_client=object())
    res = toolbox.execute("no_such_tool", {})
    assert res.ok is False
    assert res.meta["error"] == "unknown_tool"


def test_invalid_json_string():
    toolbox = build_default_tools(search_client=object())
    res = toolbox.execute("calc", "{not json")
    assert res.ok is False
    assert res.meta["error"] == "invalid_json"


def test_schema_validation_reports_errors():
    toolbox = build_default_tools(search_client=object())
    res = toolbox.execute("calc", {"expression": "1+1", "extra": 1})
    assert res.ok is False
    assert res.meta["error"] == "invalid_arguments"
    assert any("extra" in e for e in res.meta["errors"])

    res2 = toolbox.execute("calc", {})
    assert res2.ok is False
    assert any("expression" in e for e in res2.meta["errors"])


def test_accepts_json_string_arguments():
    toolbox = build_default_tools(search_client=object())
    res = toolbox.execute("calc", json.dumps({"expression": "3*3"}))
    assert res.ok is True
    assert res.content == "9"


def test_tool_exception_is_caught():
    class Boom(Tool):
        name = "boom"
        description = "boom"
        parameters = {"type": "object", "properties": {}, "additionalProperties": False}

        def execute(self, arguments):
            raise RuntimeError("炸了")

    from harness.tools import Toolbox

    toolbox = Toolbox([Boom()])
    res = toolbox.execute("boom", {})
    assert res.ok is False
    assert res.meta["error"] == "tool_exception"
    assert "RuntimeError" in res.content


def test_output_is_truncated():
    class Loud(Tool):
        name = "loud"
        description = "loud"
        parameters = {"type": "object", "properties": {}, "additionalProperties": False}
        max_output_chars = 20

        def execute(self, arguments):
            return success("x" * 100)

    from harness.tools import Toolbox

    res = Toolbox([Loud()]).execute("loud", {})
    assert res.ok is True
    assert len(res.content) <= 20
    assert res.meta["truncated"] is True
    assert res.meta["original_chars"] == 100


def test_finish_tool():
    toolbox = build_default_tools(search_client=object())
    res = toolbox.execute("finish", {"answer": " 答案 ", "citations": ["c1", "c1", "c2"]})
    assert res.ok is True
    assert res.meta["finished"] is True
    assert res.meta["answer"] == "答案"
    assert res.meta["citations"] == ["c1", "c2"]

    bad = toolbox.execute("finish", {"answer": "缺引用"})
    assert bad.ok is False
    assert bad.meta["error"] == "invalid_arguments"

    # 拒答场景：citations 允许空数组
    refused = toolbox.execute("finish", {"answer": "语料里没有相关信息", "citations": []})
    assert refused.ok is True
    assert refused.meta["citations"] == []


def test_tool_result_to_dict():
    assert success("ok", a=1).to_dict() == {"ok": True, "content": "ok", "meta": {"a": 1}}
    assert failure("no", error="x").to_dict() == {"ok": False, "content": "no", "meta": {"error": "x"}}
