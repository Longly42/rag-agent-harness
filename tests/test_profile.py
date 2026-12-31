from pathlib import Path

import pytest

from harness.profile import ProfileError, load_profile

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def test_load_baseline():
    profile = load_profile(CONFIGS / "baseline.yaml")
    assert profile.name == "baseline"
    assert profile.loop.max_steps == 8
    assert profile.loop.max_total_tokens == 40000
    assert profile.loop.temperature == 0.0
    assert profile.loop.context.strategy == "full"
    assert profile.source.endswith("baseline.yaml")


def test_load_window_and_summary():
    window = load_profile(CONFIGS / "window.yaml")
    assert window.name == "window"
    assert window.loop.context.strategy == "window"
    assert window.loop.context.keep_steps == 2
    assert window.loop.context.old_obs_chars == 160

    summary = load_profile(CONFIGS / "summary.yaml")
    assert summary.loop.context.strategy == "summary"
    assert summary.loop.context.summary_obs_chars == 120
    assert summary.loop.context.summary_max_chars == 1200

    # 三个 profile 的 context 快照互不相同
    assert len({window.loop.context.to_dict().__str__(), summary.loop.context.to_dict().__str__()}) == 2


def test_e2_control_profiles():
    plan = load_profile(CONFIGS / "e2-plan.yaml")
    assert plan.name == "e2-plan" and plan.loop.control == "plan_execute"
    assert plan.loop.context.strategy == "full"
    reflect = load_profile(CONFIGS / "e2-reflect.yaml")
    assert reflect.name == "e2-reflect" and reflect.loop.control == "reflect"
    base = load_profile(CONFIGS / "baseline.yaml")
    assert base.loop.control == "react"
    assert base.loop.pipeline == "agent"


def test_e3_fixed_rag_profile():
    fixed = load_profile(CONFIGS / "e3-fixed-rag.yaml")
    assert fixed.name == "e3-fixed-rag"
    assert fixed.loop.pipeline == "fixed_rag"
    assert fixed.loop.context.strategy == "full"


def test_name_defaults_to_stem(tmp_path):
    path = tmp_path / "my_profile.yaml"
    path.write_text("loop:\n  max_steps: 5\n", encoding="utf-8")
    profile = load_profile(path)
    assert profile.name == "my_profile"
    assert profile.loop.max_steps == 5
    assert profile.loop.context.strategy == "full"


def test_empty_yaml_uses_defaults(tmp_path):
    path = tmp_path / "empty.yaml"
    path.write_text("", encoding="utf-8")
    profile = load_profile(path)
    assert profile.loop.max_steps == 8 and profile.loop.context.strategy == "full"


@pytest.mark.parametrize(
    "content",
    [
        "- a\n- b\n",
        "nope: 1\n",
        "loop:\n  nope: 1\n",
        "context:\n  strategy: unknown\n",
        "context:\n  keep_steps: 0\n",
        "loop: [1, 2]\n",
        "context: not-a-map\n",
        "loop:\n  control: smart\n",
        "loop:\n  pipeline: magic\n",
    ],
)
def test_invalid_profiles(tmp_path, content):
    path = tmp_path / "bad.yaml"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ProfileError):
        load_profile(path)


def test_missing_file(tmp_path):
    with pytest.raises(ProfileError):
        load_profile(tmp_path / "missing.yaml")
