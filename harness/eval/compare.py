"""批次对照：把多组跑批结果并排比，输出 compare.json / compare.md（step11 起，E1–E3 共用）。

为什么不在 report 里顺带做对比：
    report 是「一个批次 vs 它自己的配置快照」；对照实验是「多个批次 vs 同一个基线」，
    还可能一个实验组跑 3 轮取均值（temperature=0 + 固定 seed 也可能有抖动，
    计划里要求「主指标跑 3 次取均值并报波动」）。把这层放在独立模块，
    report 的口径和产物完全不动，对照只是消费 report 层的 aggregate。

公平性校验（宁可比不了，也不要比错）：
    - 所有批次必须同一任务集（snapshot.tasks_sha256 相同、split 相同）—— 题不一样就没法比；
    - 同一实验组内的多个批次 profile / context 必须一致（否则不是「重复」而是另一组条件）；
    - 跨组只允许 context 不同（E1）或工具策略等实验变量不同；model / prompt_sha256 /
      temperature 不一致时不会拒绝，但写进 warnings 并在报告顶部显眼标出 ——
      这种对比数字不具可比性，报告里必须看得见。

重复批次的汇总：
    每个批次先按 report 层算 aggregate，再对同一组的多个批次逐指标取均值；
    同时给出极差 max-min 作为「波动」列。单批次时波动为「—」。

用法（项目根目录，PowerShell）：
    # E1：full vs window vs summary（各 1 批）
    .\\.venv\\Scripts\\python.exe -m harness.eval.compare --arm full=baseline-dev ^
        --arm window=window-dev --arm summary=summary-dev --base full --out runs\\compare\\e1

    # 每组 3 轮取均值：批次 id 用逗号分隔
    .\\.venv\\Scripts\\python.exe -m harness.eval.compare --arm full=full-r1,full-r2,full-r3 ^
        --arm window=window-r1,window-r2,window-r3 --base full
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from harness.eval.report import score_batch
from harness.eval.runner import BATCHES_DIR, TASKS_PATH, RunnerError, load_tasks
from harness.trace import now_iso

COMPARE_DIR = BATCHES_DIR.parent / "compare"
COMPARE_JSON = "compare.json"
COMPARE_MD = "compare.md"

# (key, 展示名, 格式)。顺序即报告表格顺序。
METRICS: list[tuple[str, str, str]] = [
    ("success_rate", "任务成功率", "pct"),
    ("finished_rate", "完成率", "pct"),
    ("citation_hit_rate", "引用命中率（chunk）", "pct"),
    ("section_hit_rate", "引用命中率（节级）", "pct"),
    ("refusal_accuracy", "负样本拒答正确率", "pct"),
    ("illegal_call_rate", "非法调用率", "pct"),
    ("duplicate_call_rate", "重复调用率", "pct"),
    ("avg_steps", "平均步数", "num2"),
    ("avg_tokens", "平均 token", "num1"),
    ("latency_p50_ms", "时延 P50（ms）", "num1"),
]
RATE_KEYS = {k for k, _, fmt in METRICS if fmt == "pct"}


class CompareError(RuntimeError):
    """对照输入不合法（组名 / 批次 / 任务集 / 快照冲突）。"""


# ---------------- 输入解析 ----------------
def parse_arm_spec(spec: str) -> tuple[str, list[str]]:
    """'full=a,b' -> ('full', ['a','b'])；不带 '=' 则 label 就是批次 id 本身。"""
    if "=" in spec:
        label, rest = spec.split("=", 1)
        label = label.strip()
        batches = [x.strip() for x in rest.split(",") if x.strip()]
    else:
        label = spec.strip()
        batches = [spec.strip()] if spec.strip() else []
    if not label or not batches:
        raise CompareError(f"无法解析 --arm：{spec!r}（格式：组名=批次id[,批次id...]）")
    return label, batches


def resolve_batch_dir(batch: str | Path) -> Path:
    p = Path(batch)
    if p.exists():
        return p
    return BATCHES_DIR / str(batch)


# ---------------- 单个批次的指标 ----------------
_METRIC_KEYS = [k for k, _, _ in METRICS] + ["tool_success_rate"]


def _batch_summary(batch_dir: Path, tasks: list[dict[str, Any]], corpus: Any) -> dict[str, Any]:
    report = score_batch(batch_dir, tasks, corpus=corpus)
    agg = report.get("aggregate") or {}
    snapshot = report.get("snapshot") or {}
    metrics = {k: agg.get(k) for k in _METRIC_KEYS}
    return {
        "batch": batch_dir.name,
        "batch_dir": str(batch_dir),
        "profile": snapshot.get("profile"),
        "context": snapshot.get("context"),
        "model": snapshot.get("model"),
        "prompt_sha256": snapshot.get("prompt_sha256"),
        "tasks_sha256": snapshot.get("tasks_sha256"),
        "split": snapshot.get("split"),
        "n_tasks": report.get("n_scored"),
        "metrics": metrics,
    }


def _mean(values: list[float | None]) -> float | None:
    vals = [float(v) for v in values if v is not None]
    return round(statistics.fmean(vals), 4) if vals else None


def _spread(values: list[float | None]) -> float | None:
    vals = [float(v) for v in values if v is not None]
    return round(max(vals) - min(vals), 4) if len(vals) >= 2 else None


def _check_compatible(arm: str, runs: list[dict[str, Any]], warnings: list[str]) -> None:
    """同一组内的批次必须同任务集 / 同 profile / 同 context / 同模型，否则不是重复实验。"""
    first = runs[0]
    for r in runs[1:]:
        if r["tasks_sha256"] != first["tasks_sha256"] or r["profile"] != first["profile"] \
                or r["context"] != first["context"]:
            raise CompareError(
                f"组 {arm!r} 内批次不一致：{first['batch']} vs {r['batch']}"
                "（profile / context / 任务集必须相同才是重复实验）"
            )
        if r["model"] != first["model"]:
            raise CompareError(f"组 {arm!r} 内批次模型不同：{first['batch']} vs {r['batch']}")

    diff_splits = {r["split"] for r in runs}
    if len(diff_splits) > 1:
        raise CompareError(f"组 {arm!r} 内 split 不一致：{sorted(map(str, diff_splits))}")


# ---------------- 主计算 ----------------
def compare_arms(
    arm_batches: dict[str, list[str | Path]],
    *,
    base: str,
    tasks: list[dict[str, Any]],
    corpus: Any = None,
    kinds: list[str] | None = None,
) -> dict[str, Any]:
    """对多组批次打分并汇总对照。返回可直接落盘为 compare.json 的字典。

    kinds 非空时只把这些 kind 写进说明（筛题由调用方完成，这里只记录口径）。
    """
    if base not in arm_batches:
        raise CompareError(f"--base {base!r} 不在 --arm 组里：{list(arm_batches)}")
    if len(arm_batches) < 2:
        raise CompareError("至少需要两组 --arm 才能对照")

    warnings: list[str] = []
    arms_out: dict[str, dict[str, Any]] = {}
    ref_tasks_sha: str | None = None
    ref_split: str | None = None
    ref_fair: dict[str, Any] | None = None

    for label, batches in arm_batches.items():
        runs = []
        for b in batches:
            bdir = resolve_batch_dir(b)
            if not bdir.exists():
                raise CompareError(f"批次不存在：{b}（{bdir}）")
            try:
                runs.append(_batch_summary(bdir, tasks, corpus))
            except RunnerError as exc:
                raise CompareError(f"{label} / {b}：{exc}") from exc
        _check_compatible(label, runs, warnings)

        first = runs[0]
        if ref_tasks_sha is None:
            ref_tasks_sha = first["tasks_sha256"]
            ref_split = first["split"]
            ref_fair = {k: first[k] for k in ("model", "prompt_sha256")}
        else:
            if first["tasks_sha256"] != ref_tasks_sha or first["split"] != ref_split:
                raise CompareError(
                    f"组 {label!r} 的任务集 / split 与 {base!r} 不一致，不同题集不能对照："
                    f"{first['batch']} vs base"
                )
            for key in ("model", "prompt_sha256"):
                if first[key] != ref_fair[key]:
                    warnings.append(
                        f"组 {label!r} 的 {key} 与基线不同：{ref_fair[key]!r} vs {first[key]!r}"
                        "（跨配置对照，数字谨慎解读）"
                    )

        # 组内重复批次的模型 / prompt 若不一致也提示（_check_compatible 已拦 profile/context）
        for r in runs[1:]:
            for key in ("model", "prompt_sha256"):
                if r[key] != first[key]:
                    warnings.append(f"组 {label!r} 内 {r['batch']} 的 {key} 与 {first['batch']} 不同")

        metrics: dict[str, dict[str, Any]] = {}
        for key in _METRIC_KEYS:
            vals = [r["metrics"].get(key) for r in runs]
            metrics[key] = {"mean": _mean(vals), "spread": _spread(vals),
                            "runs": [round(float(v), 4) if v is not None else None for v in vals]}
        ctx = first["context"] or {}
        arms_out[label] = {
            "profile": first["profile"],
            "context_strategy": ctx.get("strategy"),
            "context": ctx,
            "n_runs": len(runs),
            "n_tasks": first["n_tasks"],
            "batches": [r["batch"] for r in runs],
            "metrics": metrics,
            "runs": [{k: r[k] for k in ("batch", "metrics", "profile", "context")} for r in runs],
        }

    # 相对基准的变化：比率指标给百分点（pp），数值指标给相对百分比（%）
    base_metrics = arms_out[base]["metrics"]
    deltas: dict[str, dict[str, Any]] = {}
    for label, arm in arms_out.items():
        if label == base:
            continue
        d: dict[str, Any] = {}
        for key in _METRIC_KEYS:
            b = base_metrics[key]["mean"]
            m = arm["metrics"][key]["mean"]
            if b is None or m is None:
                d[key] = {"abs": None, "rel": None}
                continue
            abs_d = round(m - b, 4)
            rel_d = round((m - b) / b, 4) if b != 0 else None
            d[key] = {"abs": abs_d, "rel": rel_d}
        deltas[label] = d

    first_arm = arms_out[base]
    out = {
        "generated_at": now_iso(),
        "base": base,
        "arms": arms_out,
        "deltas": deltas,
        "warnings": warnings,
        "tasks": {"count": len(tasks), "sha256": ref_tasks_sha, "split": ref_split},
        "notes": [
            "指标来自 harness.eval.report 的 aggregate（只读轨迹复算，不重新调模型）",
            "重复批次逐指标取均值，spread = max - min；单批次 spread 为空",
            "比率类 delta.abs 单位是百分点（pp）；数值类 rel 是相对基线的百分比变化",
            f"基线组上下文策略：{first_arm['context_strategy']}",
        ],
    }
    if kinds:
        out["kinds"] = sorted(kinds)
        out["notes"].append(
            f"只统计 kind={'/'.join(sorted(kinds))} 的 {len(tasks)} 题；sha256 仍是整批快照的"
        )
    return out


# ---------------- 渲染 ----------------
def _fmt(value: float | None, fmt: str) -> str:
    if value is None:
        return "—"
    if fmt == "pct":
        return f"{value:.1%}"
    if fmt == "num2":
        return f"{value:.2f}"
    return f"{value:.1f}"


def _fmt_cell(entry: dict[str, Any], fmt: str, *, show_spread: bool = True) -> str:
    mean = entry.get("mean")
    text = _fmt(mean, fmt)
    if show_spread and mean is not None and entry.get("spread"):
        text += f"（±{_fmt(entry['spread'], fmt)}）"
    return text


def _fmt_delta(key: str, fmt: str, delta: dict[str, Any] | None) -> str:
    if not delta or delta.get("abs") is None:
        return "—"
    if fmt == "pct":
        return f"{delta['abs'] * 100:+.1f} pp"
    rel = delta.get("rel")
    if rel is None:
        return f"{delta['abs']:+.2f}"
    return f"{delta['abs']:+.2f}（{rel:+.1%}）"


def render_markdown(result: dict[str, Any]) -> str:
    base = result["base"]
    arms = result["arms"]
    labels = list(arms)
    lines: list[str] = ["# 批次对照报告", ""]
    lines.append(f"- 生成时间：{result['generated_at']}")
    lines.append(f"- 基线组：`{base}`")
    lines.append(f"- 任务集：{result['tasks']['count']} 题 · split `{result['tasks']['split']}` · "
                 f"sha256 `{str(result['tasks']['sha256'])[:12]}`")
    if result.get("kinds"):
        lines.append(f"- 任务类型筛选：`{','.join(result['kinds'])}`（只统计该类题）")
    for label in labels:
        a = arms[label]
        lines.append(f"- `{label}`：profile `{a['profile']}` · context `{a['context_strategy']}` · "
                     f"{a['n_runs']} 批 · 批次 `{', '.join(a['batches'])}`")
    if result["warnings"]:
        lines.append("")
        lines.append("> **⚠ 公平性提醒**")
        for w in result["warnings"]:
            lines.append(f"> - {w}")
    lines.append("")

    lines.append("## 指标对照")
    lines.append("")
    header = "| 指标 | " + " | ".join(
        f"`{b}`（基线）" if b == base else f"`{b}`" for b in labels) + " |"
    lines.append(header)
    lines.append("| --- |" + " --- |" * len(labels))
    for key, name, fmt in METRICS:
        cells = [_fmt_cell(arms[b]["metrics"][key], fmt) for b in labels]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines.append("")
    lines.append("括号内为跨轮极差（max-min），仅当该组跑了多批时显示。")
    lines.append("")

    others = [b for b in labels if b != base]
    if others:
        lines.append(f"## 相对基线变化（`{base}`）")
        lines.append("")
        lines.append("| 指标 | " + " | ".join(f"`{b}`" for b in others) + " |")
        lines.append("| --- |" + " --- |" * len(others))
        for key, name, fmt in METRICS:
            cells = [_fmt_delta(key, fmt, result["deltas"][b].get(key)) for b in others]
            lines.append(f"| {name} | " + " | ".join(cells) + " |")
        lines.append("")
        lines.append("比率类变化单位是百分点（pp）；数值类变化括号外是绝对差、括号内是相对基线的百分比。")
        if "avg_tokens" in [k for k, _, _ in METRICS]:
            lines.append("")
            lines.append("**E1 上下文策略重点**（token 降幅 = 相对基线的平均 token 降幅；负号表示省 token）：")
            lines.append("")
            lines.append("| 组 | context | 平均 token | token 降幅（正=省 token） | 成功率变化 | 引用命中变化 | 时延 P50 变化 |")
            lines.append("| --- | --- | --- | --- | --- | --- | --- |")
            for b in others:
                tok = result["deltas"][b].get("avg_tokens") or {}
                tok_rel = tok.get("rel")
                p50 = result["deltas"][b].get("latency_p50_ms") or {}
                p50_rel = p50.get("rel")
                lines.append(
                    f"| `{b}` | {arms[b]['context_strategy']} | "
                    f"{_fmt_cell(arms[b]['metrics']['avg_tokens'], 'num1')} | "
                    f"{'—' if tok_rel is None else f'{-tok_rel:+.1%}'} | "
                    f"{_fmt_delta('success_rate', 'pct', result['deltas'][b].get('success_rate'))} | "
                    f"{_fmt_delta('citation_hit_rate', 'pct', result['deltas'][b].get('citation_hit_rate'))} | "
                    f"{'—' if p50_rel is None else f'{p50_rel:+.1%}'} |"
                )
            lines.append("")

    lines.append("## 说明")
    lines.append("")
    for note in result.get("notes") or []:
        lines.append(f"- {note}")
    lines.append("")
    return "\n".join(lines)


def write_compare(out_dir: str | Path, result: dict[str, Any]) -> tuple[Path, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / COMPARE_JSON
    md_path = out_dir / COMPARE_MD
    json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2, default=str) + "\n",
                         encoding="utf-8")
    md_path.write_text(render_markdown(result), encoding="utf-8")
    return json_path, md_path


# ---------------- CLI ----------------
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m harness.eval.compare",
        description="多组批次对照（E1–E3）：输出指标对照表与相对基线变化",
    )
    ap.add_argument("--arm", action="append", required=True,
                    help="实验组，格式 组名=批次id[,批次id...]；可重复；至少两组")
    ap.add_argument("--base", required=True, help="基线组名（必须是某个 --arm 的组名）")
    ap.add_argument("--tasks", default=str(TASKS_PATH))
    ap.add_argument("--kind", default="", help="只统计指定任务类型（如 multi_hop），多个用逗号分隔")
    ap.add_argument("--out", default="", help="输出目录（默认 runs/compare/<时间戳>）")
    args = ap.parse_args(argv)

    try:
        arm_batches: dict[str, list[str]] = {}
        for spec in args.arm:
            label, batches = parse_arm_spec(spec)
            if label in arm_batches:
                raise CompareError(f"组名重复：{label!r}")
            arm_batches[label] = batches
        tasks = load_tasks(Path(args.tasks))
        kinds = [k.strip() for k in args.kind.split(",") if k.strip()]
        if kinds:
            tasks = [t for t in tasks if t.get("kind") in kinds]
            if not tasks:
                raise CompareError(f"--kind {args.kind!r} 没有匹配的任务")
        result = compare_arms(arm_batches, base=args.base, tasks=tasks, kinds=kinds or None)
    except (CompareError, RunnerError, FileNotFoundError) as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return 1

    out_dir = Path(args.out) if args.out else COMPARE_DIR / datetime.now().strftime("%Y%m%d-%H%M%S")
    json_path, md_path = write_compare(out_dir, result)

    print(f"对照完成：基线 {args.base} · 组 {', '.join(result['arms'])}")
    for label, arm in result["arms"].items():
        m = arm["metrics"]
        print(f"  {label:12s} context={arm['context_strategy']} "
              f"成功率 {_fmt(m['success_rate']['mean'], 'pct')}  "
              f"平均token {_fmt(m['avg_tokens']['mean'], 'num1')}  "
              f"P50 {_fmt(m['latency_p50_ms']['mean'], 'num1')}ms")
    for w in result["warnings"]:
        print(f"[warn] {w}")
    print(f"compare.json -> {json_path}")
    print(f"compare.md   -> {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
