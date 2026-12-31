"""跑批器：按 profile 把 eval/tasks.jsonl 跑一遍，逐题落结果与轨迹（W2 第二步）。

为什么跑批要单独成一个模块，而不是在脚本里 for 循环：
    40 题 × 每题几轮到十几步 LLM 调用，中途断网 / 额度用尽 / 关机都是常态。
    没有断点续跑，就要从头重付一遍 token；没有配置快照，续跑时改了配置
    也看不出来，前后两次的轨迹混在一个批次里，指标就没法解释了。

批次目录（runs/batches/<batch_id>/）：
    meta.json        配置快照 + 快照指纹 + 完成进度（created_at / updated_at / completed）
    results.jsonl    逐题一行：RunResult.to_dict() + kind / split / trace_file（异常也有记录）
    traces/<id>.jsonl 每题一条完整轨迹（run_start → step* → run_end）
    report.json / report.md  由 harness.eval.report 生成（见 report.py）

快照里放什么（任何一个变了，续跑就必须拒绝）：
    profile 名、model、prompt_version / prompt_sha256、loop 参数（步数 / token 预算 /
    temperature / max_tokens）、context 策略、工具列表、所选任务子集的 sha256 与条数。
    指纹用 harness.trace.config_hash（键排序后 sha256），和轨迹里 run_start 的
    config_hash 是同一套算法，对得上。

续跑/重跑策略（宁可不跑，也不要把两套配置的结果混在一起）：
    - 批次不存在           -> 新建
    - 批次存在 + --resume  -> 快照一致才续跑；已完成的 task_id 跳过
    - 批次存在 + 没参数    -> 报错（提示 --resume 或 --force）
    - 批次存在 + --force   -> 清空本批次的 results.jsonl 和 traces/*.jsonl 后重跑
    - 快照不一致（无论是否 --resume）-> 报错，要求换 --batch-id 或 --force

故障注入（eval/README.md 的约定）：
    fault.kind == "tool_error_once"：在 Toolbox.execute 之前拦下指定工具的前 times 次
    调用，直接返回 ok=False / meta.error="injected_fault" 的失败，不真正执行工具。
    每个任务新建一个 FaultInjectingToolbox 包装，计数器天然按题重置；底层工具实例
    共享（检索子进程不用每题重启）。

用法（项目根目录，PowerShell）：
    .\\.venv\\Scripts\\python.exe -m harness.eval.runner --profile configs/baseline.yaml --split dev
    .\\.venv\\Scripts\\python.exe -m harness.eval.runner --profile configs/baseline.yaml --split dev --resume
    .\\.venv\\Scripts\\python.exe -m harness.eval.runner --profile configs/baseline.yaml --split test --batch-id baseline-test
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable

from harness.config import ConfigError, Settings, get_settings
from harness.loop import LoopConfig, RunResult, run_task
from harness.profile import Profile, ProfileError, load_profile
from harness.prompt import prompt_meta
from harness.tools import Toolbox, build_default_tools
from harness.tools.base import ToolResult
from harness.trace import config_hash, now_iso

ROOT = Path(__file__).resolve().parents[2]
TASKS_PATH = ROOT / "eval" / "tasks.jsonl"
BATCHES_DIR = ROOT / "runs" / "batches"

META_FILENAME = "meta.json"
RESULTS_FILENAME = "results.jsonl"
TRACES_DIRNAME = "traces"

_EMPTY_USAGE = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}


class RunnerError(RuntimeError):
    """跑批前置条件不满足（批次冲突 / 快照不一致 / 任务文件有问题）。"""


# ---------------- 任务集 ----------------
def load_tasks(path: str | Path = TASKS_PATH) -> list[dict[str, Any]]:
    """读 tasks.jsonl，拦下重复 id / 缺 question 这类开跑后才会炸的问题。"""
    p = Path(path)
    if not p.exists():
        raise RunnerError(f"任务文件不存在：{p}")
    tasks: list[dict[str, Any]] = []
    seen: set[str] = set()
    with p.open(encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                task = json.loads(line)
            except json.JSONDecodeError as exc:
                raise RunnerError(f"{p} 第 {lineno} 行不是合法 JSON：{exc}") from exc
            if not isinstance(task, dict):
                raise RunnerError(f"{p} 第 {lineno} 行不是 JSON 对象")
            tid = str(task.get("id") or "").strip()
            if not tid or not str(task.get("question") or "").strip():
                raise RunnerError(f"{p} 第 {lineno} 行缺少 id 或 question")
            if tid in seen:
                raise RunnerError(f"{p} 第 {lineno} 行 task id 重复：{tid}")
            seen.add(tid)
            tasks.append(task)
    if not tasks:
        raise RunnerError(f"任务文件为空：{p}")
    return tasks


def tasks_sha256(tasks: list[dict[str, Any]]) -> str:
    """任务子集的指纹：键排序后做 canonical JSON 再 sha256，字段顺序变化不算改动。"""
    raw = json.dumps(tasks, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def select_tasks(
    tasks: list[dict[str, Any]],
    *,
    split: str = "all",
    done: set[str] | None = None,
    limit: int = 0,
) -> list[dict[str, Any]]:
    """按 split 过滤、跳过已完成的、再按 limit 截断（续跑时 limit 取的是「还没做的前 N 题」）。"""
    if split not in ("all", "dev", "test"):
        raise RunnerError(f"未知 split：{split}")
    done = done or set()
    out = [
        t for t in tasks
        if (split == "all" or t.get("split") == split) and str(t["id"]) not in done
    ]
    if limit and limit > 0:
        out = out[:limit]
    return out


# ---------------- 快照 ----------------
def build_snapshot(
    profile: Profile,
    tasks: list[dict[str, Any]],
    *,
    model: str,
    split: str = "all",
    tools: list[str] | None = None,
) -> dict[str, Any]:
    """批次配置快照。tasks 传的是 split 过滤后的全量任务（不含 done/limit 裁剪）。"""
    cfg: LoopConfig = profile.loop
    prompt_version, prompt_sha = prompt_meta(cfg.pipeline)
    snap: dict[str, Any] = {
        "profile": profile.name,
        "model": model,
        "prompt_version": prompt_version,
        "prompt_sha256": prompt_sha,
        "loop": {
            "max_steps": cfg.max_steps,
            "max_total_tokens": cfg.max_total_tokens,
            "temperature": cfg.temperature,
            "max_tokens": cfg.max_tokens,
            "control": cfg.control,
            "max_llm_calls": cfg.max_llm_calls,
            "pipeline": cfg.pipeline,
        },
        "context": cfg.context.to_dict(),
        "tasks_sha256": tasks_sha256(tasks),
        "tasks_count": len(tasks),
        "split": split,
    }
    if tools is not None:
        snap["tools"] = list(tools)
    return snap


# ---------------- 故障注入 ----------------
class FaultInjectingToolbox(Toolbox):
    """包装一个 Toolbox：在真正执行前拦下指定工具的前 times 次调用。

    工具实例与底层共享（list(inner._tools.values()) 传进来的是同一批对象），
    只有 execute 的入口逻辑被这一层截住 —— 检索子进程不会因为每题包一层就重启。
    """

    def __init__(self, inner: Toolbox, fault: dict[str, Any] | None = None):
        super().__init__(list(inner._tools.values()))
        self.fault: dict[str, Any] = dict(fault or {})
        self.injected = 0

    def execute(self, name: str, arguments: str | dict[str, Any]) -> ToolResult:
        f = self.fault
        times = int(f.get("times", 1) or 0)
        if (
            f.get("kind") == "tool_error_once"
            and name == f.get("tool")
            and self.injected < times
        ):
            self.injected += 1
            return ToolResult(
                ok=False,
                content=str(f.get("message") or "注入故障：工具暂时不可用"),
                meta={"error": "injected_fault"},
            )
        return super().execute(name, arguments)


# ---------------- 批次读写 ----------------
def read_result_ids(results_path: Path) -> set[str]:
    """已完成的 task_id 集合。半截坏行（进程被杀时写了一半）跳过而不是报错。"""
    done: set[str] = set()
    if not results_path.exists():
        return done
    with results_path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict) and row.get("task_id"):
                done.add(str(row["task_id"]))
    return done


def read_results(results_path: Path) -> list[dict[str, Any]]:
    """按落盘顺序读逐题结果；坏行跳过。"""
    rows: list[dict[str, Any]] = []
    if not results_path.exists():
        return rows
    with results_path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict):
                rows.append(row)
    return rows


def _append_result(results_path: Path, record: dict[str, Any]) -> None:
    """追加一行并 flush：进程随时被杀，已完成题目的结果也不丢。"""
    with results_path.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
        fh.flush()


def _write_meta(meta_path: Path, meta: dict[str, Any]) -> None:
    meta_path.write_text(
        json.dumps(meta, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8"
    )


def _is_error_record(record: dict[str, Any]) -> bool:
    """这条结果算不算「系统级失败」——熔断只看这类，不把模型答错当故障。

    单题异常（runner_exception）、LLM 调用失败（llm_error）、循环内部错误（internal_error）
    说明环境/额度/网络出了问题；no_finish / max_steps / token_budget 是模型或预算行为，不算。
    """
    if record.get("error"):
        return True
    return record.get("stop_reason") in ("llm_error", "internal_error", "runner_exception")


# ---------------- 主流程 ----------------
def run_batch(
    batch_dir: str | Path,
    tasks: list[dict[str, Any]],
    *,
    profile: Profile,
    split: str = "all",
    run_fn: Callable[..., RunResult] = run_task,
    settings: Settings | None = None,
    toolbox: Toolbox | None = None,
    resume: bool = False,
    force: bool = False,
    limit: int = 0,
    max_consecutive_errors: int = 0,
    progress: Callable[[int, int, dict[str, Any], dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """跑一个批次。返回摘要（批次目录 / 快照指纹 / 本次与累计完成数 / 本次记录）。

    run_fn / settings / toolbox 可注入：单测不花 token、不碰真实语料就能验证
    续跑、快照冲突、故障注入和异常兜底。
    max_consecutive_errors > 0 时启用熔断（step13）：连续这么多题系统级失败就停止本批，
    剩余题不跑、留给 --resume；meta.json 的 aborted 字段记录熔断原因。
    """
    if resume and force:
        raise RunnerError("--resume 和 --force 不能同时使用")
    batch_dir = Path(batch_dir)
    meta_path = batch_dir / META_FILENAME
    results_path = batch_dir / RESULTS_FILENAME
    traces_dir = batch_dir / TRACES_DIRNAME

    selected = select_tasks(tasks, split=split)
    if not selected:
        raise RunnerError(f"split={split} 下没有任务")

    settings = settings or get_settings()
    toolbox = toolbox or build_default_tools()
    snapshot = build_snapshot(
        profile, selected, model=settings.model, split=split, tools=toolbox.names()
    )
    snap_hash = config_hash(snapshot)

    old_meta: dict[str, Any] | None = None
    if meta_path.exists():
        try:
            old_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise RunnerError(f"{meta_path} 不是合法 JSON：{exc}") from exc

    if old_meta is not None and not force:
        if old_meta.get("snapshot_hash") != snap_hash:
            raise RunnerError(
                "批次快照不一致：配置 / 任务集 / prompt 与已有批次不同，不能混跑。"
                f"请换 --batch-id 新开批次，或加 --force 覆盖 {batch_dir.name}"
            )
        if not resume:
            raise RunnerError(
                f"批次已存在：{batch_dir}。续跑加 --resume，重跑加 --force"
            )
    elif results_path.exists() and old_meta is None and not force:
        raise RunnerError(f"批次目录不完整（有 results 没 meta）：{batch_dir}，请加 --force 重跑")

    if force and batch_dir.exists():
        # 只清本批次的产物：results 与 traces 下的 jsonl，不动别的文件
        if results_path.exists():
            results_path.unlink()
        if traces_dir.exists():
            for f in traces_dir.glob("*.jsonl"):
                f.unlink()

    batch_dir.mkdir(parents=True, exist_ok=True)
    traces_dir.mkdir(parents=True, exist_ok=True)

    done = read_result_ids(results_path) if resume else set()
    pending = select_tasks(selected, done=done, limit=limit)

    created_at = (old_meta or {}).get("created_at") or now_iso()
    meta: dict[str, Any] = {
        "batch_id": batch_dir.name,
        "created_at": created_at,
        "updated_at": now_iso(),
        "snapshot": snapshot,
        "snapshot_hash": snap_hash,
        "completed": sorted(done),
    }
    _write_meta(meta_path, meta)

    t_all = time.perf_counter()
    new_records: list[dict[str, Any]] = []
    total = len(pending)
    consecutive_errors = 0
    abort: dict[str, Any] | None = None

    for index, task in enumerate(pending, 1):
        task_id = str(task["id"])
        # 题级 max_steps 覆盖 profile 默认值（eval/README.md 约定）
        task_steps = task.get("max_steps")
        cfg = replace(profile.loop, max_steps=int(task_steps)) if task_steps else profile.loop
        tb = (
            FaultInjectingToolbox(toolbox, task.get("fault"))
            if task.get("fault")
            else toolbox
        )
        trace_path = traces_dir / f"{task_id}.jsonl"
        if trace_path.exists():
            trace_path.unlink()          # 避免旧轨迹被 append 混进本次

        t0 = time.perf_counter()
        try:
            res = run_fn(
                task["question"],
                task_id=task_id,
                toolbox=tb,
                settings=settings,
                config=cfg,
                trace_path=trace_path,
                profile=profile.name,
            )
            record = res.to_dict()
            record.pop("trace_path", None)
            record["trace_file"] = f"{TRACES_DIRNAME}/{task_id}.jsonl"
        except Exception as exc:  # 单题崩了不拖垮整批；轨迹可能缺 run_end，打分按 non_convergence 算
            record = {
                "run_id": None,
                "task_id": task_id,
                "finished": False,
                "stop_reason": "runner_exception",
                "answer": "",
                "citations": [],
                "steps": 0,
                "usage_total": dict(_EMPTY_USAGE),
                "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
                "error": f"{type(exc).__name__}: {exc}",
                "trace_file": f"{TRACES_DIRNAME}/{task_id}.jsonl",
            }
        record["kind"] = task.get("kind")
        record["split"] = task.get("split")
        _append_result(results_path, record)
        new_records.append(record)
        if progress:
            progress(index, total, task, record)

        # 熔断：连续系统级失败达到阈值就停批，不再烧后面的题
        if _is_error_record(record):
            consecutive_errors += 1
        else:
            consecutive_errors = 0
        if max_consecutive_errors and consecutive_errors >= max_consecutive_errors and index < total:
            abort = {
                "reason": "circuit_open",
                "consecutive_errors": consecutive_errors,
                "after_index": index,
                "remaining": total - index,
                "at": now_iso(),
            }
            break

    done_ids = sorted(done | {str(r["task_id"]) for r in new_records})
    meta["completed"] = done_ids
    meta["updated_at"] = now_iso()
    if abort is not None:
        meta["aborted"] = abort
    else:
        meta.pop("aborted", None)
    _write_meta(meta_path, meta)

    return {
        "batch_dir": str(batch_dir),
        "batch_id": batch_dir.name,
        "snapshot_hash": snap_hash,
        "snapshot": snapshot,
        "n_selected": len(selected),
        "n_done_before": len(done),
        "n_run": len(new_records),
        "n_completed": len(done_ids),
        "stopped_early": abort is not None,
        "abort": abort,
        "elapsed_s": round(time.perf_counter() - t_all, 1),
        "records": new_records,
    }


# ---------------- CLI ----------------
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m harness.eval.runner",
        description="跑批：按 profile 跑 eval/tasks.jsonl，支持断点续跑与故障注入",
    )
    ap.add_argument("--profile", default=None, help="配置档案，如 configs/baseline.yaml；不给用 LoopConfig 默认")
    ap.add_argument("--tasks", default=str(TASKS_PATH), help="任务集路径")
    ap.add_argument("--split", choices=("all", "dev", "test"), default="all")
    ap.add_argument("--limit", type=int, default=0, help="本次最多跑 N 题（续跑时取还没做的）")
    ap.add_argument("--batch-id", default=None, help="默认 <profile>-<split>")
    ap.add_argument("--resume", action="store_true", help="续跑：跳过已完成的题")
    ap.add_argument("--force", action="store_true", help="覆盖已有批次（清空它的 results/traces）")
    ap.add_argument("--max-consecutive-errors", type=int, default=0,
                    help="熔断：连续 N 题系统级失败就停批（0 = 不熔断），剩余题可 --resume 续跑")
    args = ap.parse_args(argv)

    try:
        profile = load_profile(args.profile) if args.profile else Profile(name="default", loop=LoopConfig())
        tasks = load_tasks(Path(args.tasks))
    except (ProfileError, RunnerError) as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return 1

    batch_id = args.batch_id or f"{profile.name}-{args.split}"
    batch_dir = BATCHES_DIR / batch_id

    def progress(index: int, total: int, task: dict[str, Any], rec: dict[str, Any]) -> None:
        tokens = (rec.get("usage_total") or {}).get("total_tokens", 0)
        print(
            f"[{index}/{total}] {task['id']:6s} {str(task.get('kind', '')):13s} "
            f"finished={rec.get('finished')} stop={rec.get('stop_reason')} "
            f"steps={rec.get('steps')} tokens={tokens} {rec.get('latency_ms')}ms"
            + (f"  error={rec.get('error')}" if rec.get("error") else ""),
            flush=True,
        )

    try:
        summary = run_batch(
            batch_dir, tasks, profile=profile, split=args.split,
            resume=args.resume, force=args.force, limit=args.limit,
            max_consecutive_errors=args.max_consecutive_errors, progress=progress,
        )
    except (RunnerError, ConfigError) as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return 1

    print(
        f"\n批次 {summary['batch_id']}：本次跑 {summary['n_run']} 题，"
        f"累计完成 {summary['n_completed']}/{summary['n_selected']}，"
        f"用时 {summary['elapsed_s']}s"
    )
    if summary.get("stopped_early"):
        a = summary["abort"]
        print(f"⚠ 已熔断停止：连续 {a['consecutive_errors']} 题系统级失败，剩余 {a['remaining']} 题未跑；"
              f"排查后加 --resume 续跑")
    print(f"配置指纹 {summary['snapshot_hash'][:12]} · 目录 {summary['batch_dir']}")
    print(f"下一步出报告：python -m harness.eval.report --batch {summary['batch_id']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
