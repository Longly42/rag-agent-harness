"""从 .env / 环境变量读取模型配置。

变量名与 rag-hybrid-retrieval-qa 保持一致（LLM_API_KEY / LLM_BASE_URL / LLM_MODEL），
可以直接复用那份 .env。
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()

DEFAULT_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
DEFAULT_MODEL = "qwen4-max"


class ConfigError(RuntimeError):
    """配置缺失或非法。"""


@dataclass(frozen=True)
class Settings:
    api_key: str
    base_url: str = DEFAULT_BASE_URL
    model: str = DEFAULT_MODEL


def get_settings() -> Settings:
    """读取并校验配置；缺 key 时抛 ConfigError，提示里不包含任何密钥内容。"""
    api_key = os.getenv("LLM_API_KEY", "").strip()
    if not api_key:
        raise ConfigError(
            "缺少环境变量 LLM_API_KEY：请把 .env.example 复制为 .env 并填入 DashScope key"
        )
    base_url = os.getenv("LLM_BASE_URL", "").strip() or DEFAULT_BASE_URL
    model = os.getenv("LLM_MODEL", "").strip() or DEFAULT_MODEL
    return Settings(api_key=api_key, base_url=base_url, model=model)
