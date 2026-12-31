"""实验配置档案（profile）：一个 yaml 决定 loop 参数与上下文策略。

    python -m harness.loop "问题" --profile configs/window.yaml
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import yaml

from harness.context import ContextConfig
from harness.loop import LoopConfig

_LOOP_KEYS = {"max_steps", "max_total_tokens", "temperature", "max_tokens", "control", "pipeline"}
_CONTEXT_KEYS = {"strategy", "keep_steps", "old_obs_chars", "summary_obs_chars", "summary_max_chars"}


class ProfileError(ValueError):
    """profile 文件缺失或内容非法。"""


@dataclass(frozen=True)
class Profile:
    name: str
    loop: LoopConfig
    source: str = ""


def _check_keys(raw: dict[str, Any], allowed: set[str], section: str, path: Path) -> None:
    extra = set(raw) - allowed
    if extra:
        raise ProfileError(f"{path} 的 {section} 含未知字段：{sorted(extra)}")


def load_profile(path: str | Path) -> Profile:
    p = Path(path)
    if not p.exists():
        raise ProfileError(f"配置文件不存在：{p}")
    try:
        data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        raise ProfileError(f"{p} 不是合法 YAML：{exc}") from exc
    if not isinstance(data, dict):
        raise ProfileError(f"{p} 顶层必须是映射")

    _check_keys(data, {"name", "loop", "context"}, "顶层", p)
    loop_raw = data.get("loop") or {}
    context_raw = data.get("context") or {}
    if not isinstance(loop_raw, dict) or not isinstance(context_raw, dict):
        raise ProfileError(f"{p} 的 loop / context 必须是映射")
    _check_keys(loop_raw, _LOOP_KEYS, "loop", p)
    _check_keys(context_raw, _CONTEXT_KEYS, "context", p)

    try:
        context_cfg = ContextConfig(**context_raw)
        loop_cfg = replace(LoopConfig(**loop_raw), context=context_cfg)
    except (TypeError, ValueError) as exc:
        raise ProfileError(f"{p} 配置非法：{exc}") from exc

    name = str(data.get("name") or p.stem)
    return Profile(name=name, loop=loop_cfg, source=str(p))
