from types import SimpleNamespace

import pytest

from harness import llm
from harness.config import Settings

FAKE_SETTINGS = Settings(
    api_key="sk-test-secret-key", base_url="https://example.com/v1", model="demo"
)


class FakeCompletions:
    def __init__(self, response=None, error=None):
        self.response = response
        self.error = error
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        return self.response


class FakeOpenAI:
    completions = None

    def __init__(self, api_key=None, base_url=None, timeout=None):
        self.api_key = api_key
        self.base_url = base_url
        self.chat = SimpleNamespace(completions=FakeOpenAI.completions)


def make_response(content="hi", tool_calls=None, usage=(10, 5, 15)):
    message = SimpleNamespace(content=content, tool_calls=tool_calls)
    return SimpleNamespace(
        choices=[SimpleNamespace(message=message, finish_reason="stop")],
        usage=SimpleNamespace(prompt_tokens=usage[0], completion_tokens=usage[1], total_tokens=usage[2]),
    )


@pytest.fixture
def fake_llm(monkeypatch):
    def install(response=None, error=None):
        completions = FakeCompletions(response=response, error=error)
        FakeOpenAI.completions = completions
        monkeypatch.setattr(llm, "OpenAI", FakeOpenAI)
        return completions

    return install


def test_parses_content_and_usage(fake_llm):
    fake_llm(response=make_response(content="hello"))
    result = llm.chat([{"role": "user", "content": "hi"}], settings=FAKE_SETTINGS)
    assert result.content == "hello"
    assert result.usage.prompt_tokens == 10
    assert result.usage.completion_tokens == 5
    assert result.usage.total_tokens == 15
    assert result.tool_calls == []


def test_parses_tool_calls(fake_llm):
    tc = SimpleNamespace(
        id="call_1",
        function=SimpleNamespace(name="search_docs", arguments='{"query": "django"}'),
    )
    fake_llm(response=make_response(content=None, tool_calls=[tc]))
    result = llm.chat([{"role": "user", "content": "hi"}], settings=FAKE_SETTINGS)
    assert len(result.tool_calls) == 1
    assert result.tool_calls[0].name == "search_docs"
    assert result.tool_calls[0].arguments == '{"query": "django"}'


def test_tools_passed_through_only_when_given(fake_llm):
    completions = fake_llm(response=make_response())
    tools = [{"type": "function", "function": {"name": "calc", "parameters": {}}}]
    llm.chat([{"role": "user", "content": "hi"}], tools=tools, settings=FAKE_SETTINGS)
    assert completions.calls[0]["tools"] == tools
    assert completions.calls[0]["model"] == "demo"

    completions2 = fake_llm(response=make_response())
    llm.chat([{"role": "user", "content": "hi"}], settings=FAKE_SETTINGS)
    assert "tools" not in completions2.calls[0]


def test_error_is_wrapped_and_key_is_redacted(fake_llm):
    fake_llm(error=RuntimeError("auth failed for sk-test-secret-key"))
    with pytest.raises(llm.LLMError) as exc_info:
        llm.chat([{"role": "user", "content": "hi"}], settings=FAKE_SETTINGS)
    message = str(exc_info.value)
    assert "sk-test-secret-key" not in message
    assert "***" in message
