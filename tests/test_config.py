import pytest

from harness import config


def test_missing_key_raises(monkeypatch):
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    with pytest.raises(config.ConfigError):
        config.get_settings()


def test_defaults_when_only_key(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    monkeypatch.delenv("LLM_MODEL", raising=False)
    settings = config.get_settings()
    assert settings.api_key == "sk-test"
    assert settings.base_url == config.DEFAULT_BASE_URL
    assert settings.model == config.DEFAULT_MODEL


def test_reads_env_overrides(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    monkeypatch.setenv("LLM_BASE_URL", "https://example.com/v1")
    monkeypatch.setenv("LLM_MODEL", "demo-model")
    settings = config.get_settings()
    assert settings.base_url == "https://example.com/v1"
    assert settings.model == "demo-model"
