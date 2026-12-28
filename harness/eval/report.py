"""报表：读跑批目录 -> 逐题打分 -> report.json + report.md（step9）。

为什么报表只读批次目录、不碰模型：
    一次跑批要花几十分钟和真金白银；报表如果顺手重跑，改个展示口径就得重付一遍。
    所以 report 只做三件事：读 meta.json / results.jsonl / traces、调 score_run
    逐题打分、把 score_run 的 aggregate 渲染成 JSON 和 Markdown。
    同一批轨迹可以反复出报告，换判分口径也不用重跑。

为什么不直接复用 results.jsonl 里的答案/引用，而要重读轨迹：
    results 只有终稿（answer / citations / steps / token），过程分（工具调用、
    非法参数、重复调用、注入故障、失败归因）全在轨迹里。打分器的事实来源是
    完整轨迹（run_start → step* → run_end），results 只用来对题号和拿 trace 路径。

report.json 放什么：
    batch_id / generated_at / snapshot + snapshot_hash（从 meta 原样带过来，
    保证报告和跑批配置对得上）、n_results / n_scored、aggregate（scorers 的汇总）、
    by_kind（按任务类型细分）、tasks（逐题：结果分 + 过程分 + 归因 + trace 路径）、
    missing_traces / unknown_tasks / unfinished（数据完整性问题，单独列）。

口径提醒（与 scorers.py 一致）：
    节级引用命中只是参考指标，不参与 success；负样本看拒答 + 零引用；
    失败归因的 primary 按 non_convergence > fabricated_citation > retrieval_miss
    > bad_arguments > wrong_tool 取第一个，都不沾的记「未归类」。

用法（项目根目录，PowerShell）：
    .\\.venv\\Scripts\\python.exe -m harness.eval.report --batch baseline-dev
    .\\.venv\\Scripts\\python.exe -m harness.eval.report --batch runs\\batches\\baseline-dev
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Any

from harness.eval.runner import (
    BATCHES_DIR,
    META_FILENAME,
    RESULTS_FILENAME,
    TASKS_PATH,
    RunnerError,
    load_tasks,
    read_results,
)
from harness.eval.scorers import FAILURE_KINDS, aggregate, score_run
from harness.trace import TraceError, now_iso, read_trace
from harness.tools.corpus_store import CorpusStore

REPORT_JSON = "report.json"
REPORT_MD = "report.md"


def _rate(num: int, den: int) -> float | None:
    """分母为 0 返回 None（报告里显示「—」），不拿 0.0 冒充「全错」。"""
    return round(num / den, 4) if den else None


def _bool_text(value: bool | None) -> str:
    if value is None:
        return "—"
    return "是" if value else "否"


def _rate_text(value: float | None) -> str:
    return "—" if value is None else f"{value:.1%}"


def _num_text(value: float | None, digits: int = 1) -> str:
    if value is None:
        return "—"
    return f"{value:.{digits}f}"


def _ms_text(value: float | None) -> str:
    return "—" if value is None else f"{value:.0f}"


def score_batch(
    batch_dir: str | Path,
    tasks: list[dict[str, Any]],
    *,
    corpus: CorpusStore | None = None,
) -> dict[str, Any]:
    """读批次目录 -> 逐题打分（不写文件）。返回 report 字典。"""
    batch_dir = Path(batch_dir)
    meta_path = batch_dir / META_FILENAME
    if not meta_path.exists():
        raise RunnerError(f"批次缺少 meta.json：{batch_dir}（先跑 harness.eval.runner）")
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise RunnerError(f"{meta_path} 不是合法 JSON：{exc}") from exc

    results = read_results(batch_dir / RESULTS_FILENAME)
    if not results:
        raise RunnerError(f"批次还没有任何结果：{batch_dir / RESULTS_FILENAME}")

    tasks_by_id = {str(t["id"]): t for t in tasks}
    rows: list[dict[str, Any]] = []
    missing_traces: list[str] = []
    unknown_tasks: list[str] = []

    for rec in results:
        tid = str(rec.get("task_id") or "")
        task = tasks_by_id.get(tid)
        if task is None:
            unknown_tasks.append(tid)
            continue
        trace_rel = str(rec.get("trace_file") or f"traces/{tid}.jsonl")
        trace_path = batch_dir / trace_rel
        events: list[dict[str, Any]] = []
        if trace_path.exists():
            try:
                events = read_trace(trace_path)
            except TraceError:
                events = []
                missing_traces.append(tid)
        else:
            missing_traces.append(tid)

        s = score_run(task, events, corpus=corpus)
        rows.append(
            {
                "task_id": tid,
                "kind": task.get("kind"),
                "split": task.get("split"),
                "negative": bool(task.get("negative")),
                "success": s["result"]["success"],
                "primary_failure": s["primary_failure"],
                "failures": s["failures"],
                "result": s["result"],
                "process": s["process"],
                "trace_file": trace_rel,
            }
        )

    agg = aggregate([{**row, "negative": row["negative"]} for row in rows])

    by_kind: dict[str, dict[str, Any]] = {}
    for kind in sorted({str(r["kind"]) for r in rows if r.get("kind")}):
        group = [r for r in rows if r.get("kind") == kind]
        pos = [r for r in group if not r["negative"]]
        by_kind[kind] = {
            "n": len(group),
            "success_rate": _rate(sum(1 for r in group if r["success"]), len(group)),
            "citation_hit_rate": _rate(sum(1 for r in pos if r["result"]["citation_hit"]), len(pos)),
            "section_hit_rate": _rate(sum(1 for r in pos if r["result"]["section_hit"]), len(pos)),
            "avg_steps": round(statistics.fmean(r["process"]["steps"] for r in group), 2),
            "avg_tokens": round(statistics.fmean(r["process"]["total_tokens"] for r in group), 1),
        }

    return {
        "batch_id": meta.get("batch_id") or batch_dir.name,
        "generated_at": now_iso(),
        "snapshot": meta.get("snapshot"),
        "snapshot_hash": meta.get("snapshot_hash"),
        "n_results": len(results),
        "n_scored": len(rows),
        "aggregate": agg,
        "by_kind": by_kind,
        "tasks": rows,
        "missing_traces": missing_traces,
        "unknown_tasks": unknown_tasks,
        "unfinished": [r["task_id"] for r in rows if not r["result"]["finished"]],
    }


def render_markdown(report: dict[str, Any]) -> str:
    """把 report 字典渲染成 Markdown。纯函数：同输入同输出（不写时间戳）。"""
    snap = report.get("snapshot") or {}
    agg = report.get("aggregate") or {}
    loop = snap.get("loop") or {}
    ctx = snap.get("context") or {}
    lines: list[str] = []

    lines.append(f"# 评测报告 · {report.get('batch_id', '?')}")
    lines.append("")
    lines.append(f"- 生成时间：{report.get('generated_at', '—')}")
    if snap:
        lines.append(
            f"- 配置：profile `{snap.get('profile')}` · 模型 `{snap.get('model')}` · "
            f"prompt `{snap.get('prompt_version')}` / `{str(snap.get('prompt_sha256', ''))[:12]}`"
        )
        lines.append(
            f"- 任务集：`{snap.get('tasks_count')}` 题 · split `{snap.get('split')}` · "
            f"sha256 `{str(snap.get('tasks_sha256', ''))[:12]}`"
        )
        lines.append(
            f"- loop：max_steps={loop.get('max_steps')} · max_total_tokens={loop.get('max_total_tokens')} · "
            f"temperature={loop.get('temperature')} · max_tokens={loop.get('max_tokens')} · "
            f"context={ctx.get('strategy', '?')}"
        )
    lines.append(f"- 快照指纹：`{str(report.get('snapshot_hash', ''))[:16]}`")
    lines.append(
        f"- 已评分：{report.get('n_scored')} / 结果行 {report.get('n_results')} 题"
        + (f" · 缺轨迹 {len(report['missing_traces'])} 题" if report.get("missing_traces") else "")
        + (f" · 任务集里找不到 {len(report['unknown_tasks'])} 题" if report.get("unknown_tasks") else "")
    )
    lines.append("")

    # ---- 总览 ----
    lines.append("## 总览")
    lines.append("")
    lines.append("| 指标 | 值 |")
    lines.append("| --- | --- |")
    lines.append(f"| 题数 | {agg.get('n', 0)} |")
    lines.append(f"| 完成率（正常 finish） | {_rate_text(agg.get('finished_rate'))} |")
    lines.append(f"| 任务成功率 | {_rate_text(agg.get('success_rate'))} |")
    lines.append(f"| 引用命中率（chunk 级） | {_rate_text(agg.get('citation_hit_rate'))} |")
    lines.append(f"| 引用命中率（节级） | {_rate_text(agg.get('section_hit_rate'))} |")
    lines.append(f"| 负样本拒答正确率 | {_rate_text(agg.get('refusal_accuracy'))} |")
    lines.append(f"| 工具调用成功率 | {_rate_text(agg.get('tool_success_rate'))} |")
    lines.append(f"| 非法调用率 | {_rate_text(agg.get('illegal_call_rate'))} |")
    lines.append(f"| 重复调用率 | {_rate_text(agg.get('duplicate_call_rate'))} |")
    lines.append(f"| 平均步数 | {_num_text(agg.get('avg_steps'), 2)} |")
    lines.append(f"| 平均 token | {_num_text(agg.get('avg_tokens'), 0)} |")
    lines.append(f"| 时延 P50 | {_ms_text(agg.get('latency_p50_ms'))} ms |")
    lines.append("")

    # ---- 按任务类型 ----
    lines.append("## 按任务类型")
    lines.append("")
    lines.append("| kind | 题数 | 成功率 | 引用命中(chunk) | 引用命中(节级) | 平均步数 | 平均 token |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- |")
    for kind, row in (report.get("by_kind") or {}).items():
        lines.append(
            f"| {kind} | {row['n']} | {_rate_text(row['success_rate'])} | "
            f"{_rate_text(row['citation_hit_rate'])} | {_rate_text(row['section_hit_rate'])} | "
            f"{_num_text(row['avg_steps'], 2)} | {_num_text(row['avg_tokens'], 0)} |"
        )
    lines.append("")

    # ---- 失败归因 ----
    failed = sum(1 for r in report.get("tasks", []) if not r["success"])
    counts = agg.get("failure_counts") or {}
    lines.append("## 失败归因（primary_failure）")
    lines.append("")
    lines.append(f"失败 {failed} 题。" if failed else "没有失败题。")
    if failed:
        lines.append("")
        lines.append("| 类别 | 题数 | 占失败比 |")
        lines.append("| --- | --- | --- |")
        for kind in (*FAILURE_KINDS, "unclassified"):
            c = int(counts.get(kind, 0))
            label = "未归类" if kind == "unclassified" else kind
            lines.append(f"| {label} | {c} | {_rate_text(_rate(c, failed))} |")
    lines.append("")

    # ---- 逐题明细 ----
    lines.append("## 逐题明细")
    lines.append("")
    lines.append("| task_id | kind | split | 结果 | 主归因 | 步数 | token | 时延ms | 引用chunk | 引用节级 | 编造引用 | 非法调用 | 重复调用 |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for r in report.get("tasks", []):
        res = r["result"]
        proc = r["process"]
        primary = "—" if r["success"] else (r["primary_failure"] or "未归类")
        fabricated = len(res.get("fabricated_citations") or [])
        lines.append(
            f"| {r['task_id']} | {r['kind']} | {r['split']} | {'成功' if r['success'] else '失败'} | "
            f"{primary} | {proc['steps']} | {proc['total_tokens']} | {_ms_text(proc.get('latency_ms'))} | "
            f"{_bool_text(res.get('citation_hit'))} | {_bool_text(res.get('section_hit'))} | "
            f"{fabricated} | {proc['illegal_calls']} | {proc['duplicate_calls']} |"
        )
    lines.append("")

    # ---- 失败题清单 ----
    failed_rows = [r for r in report.get("tasks", []) if not r["success"]]
    if failed_rows:
        lines.append("## 失败题")
        lines.append("")
        for r in failed_rows:
            res, proc = r["result"], r["process"]
            parts = [
                f"stop={res.get('stop_reason')}",
                f"failures={','.join(r['failures']) or '未归类'}",
            ]
            if res.get("keyword_missing"):
                parts.append(f"缺关键词={res['keyword_missing']}")
            if res.get("missing_tools"):
                parts.append(f"缺工具={res['missing_tools']}")
            if res.get("fabricated_citations"):
                parts.append(f"编造引用={res['fabricated_citations']}")
            if res.get("refused"):
                parts.append("模型拒答")
            if proc.get("illegal_calls"):
                parts.append(f"非法调用={proc['illegal_calls']}")
            lines.append(
                f"- `{r['task_id']}`（{r['kind']}）→ {r['primary_failure'] or '未归类'}：" + "；".join(parts)
            )
        lines.append("")

    lines.append("## 说明")
    lines.append("")
    lines.append("- 打分口径见 `harness/eval/scorers.py`；本报告只读轨迹复算，不重新调用模型。")
    lines.append("- 节级引用命中只是参考指标，不参与 success；负样本看拒答 + 零引用。")
    lines.append("- 缺失轨迹的题按不完整轨迹打分（通常归入 non_convergence），并在表头单独计数。")
    lines.append("")
    return "\n".join(lines)


def write_report(batch_dir: str | Path, report: dict[str, Any]) -> tuple[Path, Path]:
    """把报告写到批次目录下的 report.json / report.md，返回两个路径。"""
    batch_dir = Path(batch_dir)
    json_path = batch_dir / REPORT_JSON
    md_path = batch_dir / REPORT_MD
    json_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8"
    )
    md_path.write_text(render_markdown(report), encoding="utf-8")
    return json_path, md_path


def generate_report(
    batch_dir: str | Path,
    *,
    tasks: list[dict[str, Any]] | None = None,
    tasks_path: str | Path = TASKS_PATH,
    corpus: CorpusStore | None = None,
) -> tuple[dict[str, Any], Path, Path]:
    """一条命令的完整路径：打分 -> 落 report.json / report.md。"""
    if tasks is None:
        tasks = load_tasks(Path(tasks_path))
    report = score_batch(batch_dir, tasks, corpus=corpus)
    json_path, md_path = write_report(batch_dir, report)
    return report, json_path, md_path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m harness.eval.report",
        description="读跑批批次目录，逐题打分并产出 report.json / report.md",
    )
    ap.add_argument("--batch", required=True, help="批次 id（runs/batches/<id>）或批次目录路径")
    ap.add_argument("--tasks", default=str(TASKS_PATH), help="任务集路径（提供 kind / gold / 关键词）")
    args = ap.parse_args(argv)

    batch_dir = Path(args.batch)
    if not batch_dir.exists():
        batch_dir = BATCHES_DIR / args.batch
    try:
        report, json_path, md_path = generate_report(batch_dir, tasks_path=Path(args.tasks))
    except (RunnerError, FileNotFoundError) as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return 1

    agg = report["aggregate"]
    print(
        f"批次 {report['batch_id']}：已评分 {report['n_scored']} 题 · "
        f"成功率 {_rate_text(agg.get('success_rate'))} · "
        f"引用命中 {_rate_text(agg.get('citation_hit_rate'))} · "
        f"拒答正确率 {_rate_text(agg.get('refusal_accuracy'))}"
    )
    if report["missing_traces"]:
        print(f"[warn] 缺轨迹 {len(report['missing_traces'])} 题：{', '.join(report['missing_traces'])}")
    if report["unknown_tasks"]:
        print(f"[warn] 任务集里找不到的题（已跳过）：{', '.join(report['unknown_tasks'])}")
    print(f"report.json -> {json_path}")
    print(f"report.md   -> {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
