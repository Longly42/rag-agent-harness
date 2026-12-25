import pytest

from harness.sandbox import truncate_text, validate_arguments

SCHEMA = {
    "type": "object",
    "properties": {
        "query": {"type": "string", "minLength": 1, "maxLength": 10},
        "top_k": {"type": "integer", "minimum": 1, "maximum": 8},
        "tags": {"type": "array", "items": {"type": "string"}, "maxItems": 2},
    },
    "required": ["query"],
    "additionalProperties": False,
}


def test_valid_payload():
    assert validate_arguments(SCHEMA, {"query": "abc", "top_k": 3, "tags": ["x"]}) == []


def test_missing_required_and_extra_key():
    errors = validate_arguments(SCHEMA, {"oops": 1})
    assert any("缺少必填字段 query" in e for e in errors)
    assert any("不允许的字段 oops" in e for e in errors)


def test_type_and_range_errors():
    errors = validate_arguments(SCHEMA, {"query": "", "top_k": 9, "tags": ["a", "b", "c"]})
    assert any("长度不能小于 1" in e for e in errors)
    assert any("不能大于 8" in e for e in errors)
    assert any("元素个数不能多于 2" in e for e in errors)


def test_bool_is_not_integer():
    errors = validate_arguments(SCHEMA, {"query": "a", "top_k": True})
    assert any("需要类型 integer" in e for e in errors)


def test_array_item_type():
    errors = validate_arguments(SCHEMA, {"query": "a", "tags": [1]})
    assert any("$ .tags[0]".replace(" ", "") in e.replace(" ", "") for e in errors)


@pytest.mark.parametrize("text,limit,truncated", [("hello", 10, False), ("hello world", 8, True), ("abc", 0, False)])
def test_truncate(text, limit, truncated):
    out, flag = truncate_text(text, limit)
    assert flag is truncated
    if truncated:
        assert out.endswith("（输出已截断）")
        assert len(out) <= limit
