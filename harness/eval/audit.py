"""人工抽检：从批次里抽题、出抽检单、汇总人机一致率（step10）。

为什么自动打分之外还要人工抽检：
    scorer 只能判「关键词有没有、引用命中没有、必须工具用过没有」——它证明不了
    答案的推理和表述是对的。比如关键词凑巧出现在一句胡话里，scorer 会给 success。
    所以 baseline 定稿前必须有人看一部分原题：自动分和人工判断一致，数字才敢对外报；
    不一致的题要留 qid 和理由，后面调 scorer 或调 prompt 都有依据。

抽检怎么抽（确定性，可复现）：
    1. 所有失败题优先入样（失败题才是要归因的对象；失败多于 sample 时取报告顺序前 N 个）；
    2. 名额没满就从通过题里按 kind 分层随机补（固定 seed，同一批次同一 seed 抽出同一批）。
    这样既覆盖失败面，也有各类通过题做对照；抽检结果不会因为换了台机器而变。

人工判定怎么写：
    把 audit_sheet.jsonl 复制一份（或直接改），每条填 "verdict": "pass" | "fail"
    和可选 "note"。然后带着它再跑一次命令（--judgments），会输出：
      - 一致率 = 人工与自动判分同向的题 / 已判题数
      - 自动漏判（自动 pass、人工 fail）/ 自动误判（自动 fail、人工 pass）及分歧明细
    没判的题不计入一致率的分母，但会在报告里单列。

用法（项目根目录，PowerShell）：
    .\\.venv\\Scripts\\python.exe -m harness.eval.audit --batch baseline-dev --sample 8
    # 人工改完 audit_sheet.jsonl 的 verdict / note 后：
    .\\.venv\\Scripts\\python.exe -m harness.eval.audit --batch baseline-dev --sample 8 --judgments runs\\batches\\baseline-dev\\audit_sheet.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

from harness.eval.report import score_batch
from harness.eval.runner import (
    BATCHES_DIR,
    RESULTS_FILENAME,
    TASKS_PATH,
    RunnerError,
    load_tasks,
    read_results,
)

SHEET_MD = "audit_sheet.md"
SHEET_JSONL = "audit_sheet.jsonl"
AUDIT_MD = "audit.md"
VALID_VERDICTS = ("pass", "fail")


class AuditError(RuntimeError):
    """抽检参数或人工判定文件不合法。"""


# ---------------- 抽样 ----------------
def select_sample(
    report: dict[str, Any],
    *,
    sample: int = 8,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """按「失败优先 + 通过题按 kind 分层随机」选样，返回 report 里的逐题行（保持报告顺序）。"""
    if sample < 1:
        raise AuditError("--sample 至少为 1")
    rows = list(report.get("tasks") or [])
    if not rows:
        raise AuditError("报告里没有任何题，无法抽检")

    failed = [r for r in rows if not r["success"]]
    passed = [r for r in rows if r["success"]]
    picked: list[dict[str, Any]] = failed[:sample]

    remaining = sample - len(picked)
    if remaining > 0 and passed:
        rng = random.Random(seed)
        groups: dict[str, list[dict[str, Any]]] = {}
        for r in passed:
            groups.setdefault(str(r.get("kind") or "unknown"), []).append(r)
        for group in groups.values():
            rng.shuffle(group)
        kinds = sorted(groups)
        while remaining > 0:
            progressed = False
            for kind in kinds:
                if remaining <= 0:
                    break
                if groups[kind]:
                    picked.append(groups[kind].pop())
                    remaining -= 1
                    progressed = True
            if not progressed:
                break

    order = {r["task_id"]: i for i, r in enumerate(rows)}
    picked.sort(key=lambda r: order[r["task_id"]])
    return picked


def _auto_reason(row: dict[str, Any]) -> str:
    if row["success"]:
        return "自动判分：通过"
    res = row["result"]
    proc = row["process"]
    parts = [
        f"stop={res.get('stop_reason')}",
        f"归因={row.get('primary_failure') or '未归类'}",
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
    return "自动判分：失败（" + "；".join(parts) + "）"


def build_sheet(
    report: dict[str, Any],
    tasks: list[dict[str, Any]],
    *,
    results: list[dict[str, Any]] | None = None,
    sample: int = 8,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """抽题并组装抽检单条目（可直接写 JSONL，也是渲染 Markdown 的数据源）。

    终稿 answer / citations 不在 report 里（report 只有打分结果），从批次
    results.jsonl 的逐题记录取；没有传 results 时留空，不猜。
    """
    tasks_by_id = {str(t["id"]): t for t in tasks}
    results_by_id = {str(r.get("task_id")): r for r in (results or [])}
    entries: list[dict[str, Any]] = []
    for row in select_sample(report, sample=sample, seed=seed):
        tid = str(row["task_id"])
        task = tasks_by_id.get(tid, {})
        rec = results_by_id.get(tid, {})
        entries.append({
            "task_id": tid,
            "kind": task.get("kind", row.get("kind")),
            "split": task.get("split", row.get("split")),
            "negative": bool(task.get("negative", row.get("negative"))),
            "question": task.get("question", ""),
            "gold_answer": task.get("gold_answer", ""),
            "gold_chunks": task.get("gold_chunks", []),
            "answer_keywords": task.get("answer_keywords", []),
            "required_tools": task.get("required_tools", []),
            "answer": str(rec.get("answer") or ""),
            "citations": list(rec.get("citations") or []),
            "auto_success": bool(row["success"]),
            "auto_verdict": "pass" if row["success"] else "fail",
            "primary_failure": row.get("primary_failure"),
            "auto_reason": _auto_reason(row),
            "trace_file": row.get("trace_file", ""),
            "verdict": "",        # 人工填 "pass" / "fail"
            "note": "",           # 人工备注（判错的理由 / 疑点）
        })
    return entries


# ---------------- 渲染 / 落盘 ----------------
def render_sheet_md(entries: list[dict[str, Any]], *, batch_id: str) -> str:
    lines: list[str] = [f"# 人工抽检单 · {batch_id}", ""]
    lines.append(f"共抽 {len(entries)} 题。逐题对照「问题 / 参考答案 / 模型答案 / 引用」后，")
    lines.append(f"在 `{SHEET_JSONL}` 里给每题填 `verdict`（`pass` 或 `fail`）和可选 `note`，")
    lines.append("再带 `--judgments <填好的文件>` 重跑本命令，得到一致率与分歧明细。")
    lines.append("")
    lines.append("| task_id | kind | negative | 自动判分 | 主归因 |")
    lines.append("| --- | --- | --- | --- | --- |")
    for e in entries:
        lines.append(
            f"| {e['task_id']} | {e['kind']} | {'是' if e['negative'] else '否'} | "
            f"{e['auto_verdict']} | {e['primary_failure'] or '—'} |"
        )
    lines.append("")
    for i, e in enumerate(entries, 1):
        lines.append("---")
        lines.append("")
        lines.append(f"## {i}. `{e['task_id']}` · {e['kind']} · {'拒答题' if e['negative'] else '正样本'}")
        lines.append("")
        lines.append(f"**问题**：{e['question']}")
        lines.append("")
        lines.append(f"**参考答案（gold_answer）**：{e['gold_answer'] or '—'}")
        if e["gold_chunks"]:
            lines.append(f"- gold_chunks：`{', '.join(e['gold_chunks'])}`")
        if e["answer_keywords"]:
            lines.append(f"- answer_keywords：`{', '.join(e['answer_keywords'])}`")
        if e["required_tools"]:
            lines.append(f"- required_tools：`{', '.join(e['required_tools'])}`")
        lines.append("")
        lines.append("**模型答案**：")
        lines.append("")
        lines.append("```text")
        lines.append(str(e["answer"] or "（空）"))
        lines.append("```")
        if e["citations"]:
            lines.append(f"引用：`{', '.join(map(str, e['citations']))}`")
        lines.append("")
        lines.append(f"**自动判分**：{e['auto_reason']}")
        if e["trace_file"]:
            lines.append(f"- 轨迹：`{e['trace_file']}`")
        lines.append("")
        lines.append("**人工判定**：verdict = ______ ，note = ____________________")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def write_sheet(out_dir: Path, entries: list[dict[str, Any]], *, batch_id: str) -> tuple[Path, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    md_path = out_dir / SHEET_MD
    jsonl_path = out_dir / SHEET_JSONL
    md_path.write_text(render_sheet_md(entries, batch_id=batch_id), encoding="utf-8")
    lines = []
    for e in entries:
        # 手填字段留空也让 jsonl 合法可编辑
        lines.append(json.dumps(e, ensure_ascii=False, default=str))
    jsonl_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return md_path, jsonl_path


# ---------------- 人工判定汇总 ----------------
def read_judgments(path: str | Path) -> list[dict[str, Any]]:
    p = Path(path)
    if not p.exists():
        raise AuditError(f"判定文件不存在：{p}")
    rows: list[dict[str, Any]] = []
    with p.open(encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise AuditError(f"{p} 第 {lineno} 行不是合法 JSON：{exc}") from exc
            if not isinstance(row, dict) or not str(row.get("task_id") or "").strip():
                raise AuditError(f"{p} 第 {lineno} 行缺少 task_id")
            rows.append(row)
    if not rows:
        raise AuditError(f"判定文件为空：{p}")
    return rows


def summarize_judgments(
    entries: list[dict[str, Any]],
    judgments: list[dict[str, Any]],
) -> dict[str, Any]:
    """逐题比人工 verdict 与自动 auto_verdict，返回一致率 + 混淆计数 + 分歧明细。"""
    sheet = {str(e["task_id"]): e for e in entries}
    judged: dict[str, dict[str, Any]] = {}
    for j in judgments:
        tid = str(j["task_id"]).strip()
        if tid not in sheet:
            raise AuditError(f"判定里有不在抽检单中的 task_id：{tid}")
        verdict = str(j.get("verdict") or "").strip().lower()
        if verdict not in VALID_VERDICTS:
            raise AuditError(f"{tid} 的 verdict 必须是 pass / fail（得到 {j.get('verdict')!r}）")
        judged[tid] = {"verdict": verdict, "note": str(j.get("note") or "")}

    agree_pass = agree_fail = auto_missed = auto_false_alarm = 0
    disagreements: list[dict[str, Any]] = []
    for tid, e in sheet.items():
        j = judged.get(tid)
        if j is None:
            continue
        auto = e["auto_verdict"]
        human = j["verdict"]
        if auto == "pass" and human == "pass":
            agree_pass += 1
        elif auto == "fail" and human == "fail":
            agree_fail += 1
        elif auto == "pass" and human == "fail":
            auto_missed += 1
        else:
            auto_false_alarm += 1
        if auto != human:
            disagreements.append({
                "task_id": tid,
                "kind": e["kind"],
                "auto": auto,
                "human": human,
                "primary_failure": e["primary_failure"],
                "note": j["note"],
                "question": e["question"],
            })

    n_judged = agree_pass + agree_fail + auto_missed + auto_false_alarm
    agree = agree_pass + agree_fail
    return {
        "n_sampled": len(sheet),
        "n_judged": n_judged,
        "n_unjudged": len(sheet) - n_judged,
        "agree": agree,
        "agreement_rate": round(agree / n_judged, 4) if n_judged else None,
        "agree_pass": agree_pass,
        "agree_fail": agree_fail,
        "auto_missed": auto_missed,        # 自动 pass、人工 fail：scorer 可能过松
        "auto_false_alarm": auto_false_alarm,  # 自动 fail、人工 pass：scorer 或抽检口径可疑
        "disagreements": disagreements,
        "unjudged": [tid for tid in sheet if tid not in judged],
    }


def render_audit_md(summary: dict[str, Any], *, batch_id: str) -> str:
    s = summary
    lines: list[str] = [f"# 人工抽检结果 · {batch_id}", ""]
    lines.append(f"- 抽检 {s['n_sampled']} 题，已判 {s['n_judged']} 题，未判 {s['n_unjudged']} 题")
    rate = "—" if s["agreement_rate"] is None else f"{s['agreement_rate']:.1%}"
    lines.append(f"- **人机一致率：{rate}**（{s['agree']}/{s['n_judged']}，只算已判题）")
    lines.append("")
    lines.append("| 情形 | 题数 |")
    lines.append("| --- | --- |")
    lines.append(f"| 都判通过 | {s['agree_pass']} |")
    lines.append(f"| 都判失败 | {s['agree_fail']} |")
    lines.append(f"| 自动漏判（自动 pass、人工 fail） | {s['auto_missed']} |")
    lines.append(f"| 自动误判（自动 fail、人工 pass） | {s['auto_false_alarm']} |")
    lines.append("")
    if s["disagreements"]:
        lines.append("## 分歧明细")
        lines.append("")
        for d in s["disagreements"]:
            kind = "自动漏判" if d["auto"] == "pass" else "自动误判"
            lines.append(
                f"- `{d['task_id']}`（{d['kind']}）{kind}：自动 `{d['auto']}` / 人工 `{d['human']}`"
                f" · 主归因 {d['primary_failure'] or '—'}"
                + (f" · 备注：{d['note']}" if d["note"] else "")
            )
            lines.append(f"  - 问题：{d['question']}")
        lines.append("")
    if s["unjudged"]:
        lines.append(f"未判题：{', '.join(s['unjudged'])}")
        lines.append("")
    lines.append("说明：抽检只代表样本，不是全量复判；自动漏判/误判的 qid 要留档，"
                 "作为后续改 scorer 口径或 prompt 的依据。")
    lines.append("")
    return "\n".join(lines)


# ---------------- CLI ----------------
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m harness.eval.audit",
        description="人工抽检：生成抽检单，或按人工判定汇总一致率",
    )
    ap.add_argument("--batch", required=True, help="批次 id（runs/batches/<id>）或批次目录")
    ap.add_argument("--tasks", default=str(TASKS_PATH))
    ap.add_argument("--sample", type=int, default=8, help="抽检题数（失败题优先入样）")
    ap.add_argument("--seed", type=int, default=0, help="通过题分层抽样的随机种子")
    ap.add_argument("--judgments", default="", help="填好 verdict 的判定 JSONL；给了就只汇总不再重写抽检单")
    ap.add_argument("--out-dir", default="", help="抽检产物输出目录（默认批次目录）")
    args = ap.parse_args(argv)

    batch_dir = Path(args.batch)
    if not batch_dir.exists():
        batch_dir = BATCHES_DIR / args.batch
    try:
        tasks = load_tasks(Path(args.tasks))
        report = score_batch(batch_dir, tasks)
        results = read_results(batch_dir / RESULTS_FILENAME)
        entries = build_sheet(report, tasks, results=results, sample=args.sample, seed=args.seed)
        out_dir = Path(args.out_dir) if args.out_dir else batch_dir
        batch_id = str(report.get("batch_id") or batch_dir.name)

        if args.judgments:
            judgments = read_judgments(args.judgments)
            summary = summarize_judgments(entries, judgments)
            out_dir.mkdir(parents=True, exist_ok=True)
            md_path = out_dir / AUDIT_MD
            md_path.write_text(render_audit_md(summary, batch_id=batch_id), encoding="utf-8")
            rate = "—" if summary["agreement_rate"] is None else f"{summary['agreement_rate']:.1%}"
            print(
                f"抽检汇总：已判 {summary['n_judged']}/{summary['n_sampled']} 题 · "
                f"一致率 {rate} · 自动漏判 {summary['auto_missed']} · 自动误判 {summary['auto_false_alarm']}"
            )
            print(f"audit.md -> {md_path}")
            return 0

        md_path, jsonl_path = write_sheet(out_dir, entries, batch_id=batch_id)
        print(f"已抽 {len(entries)} 题（失败 {sum(1 for e in entries if not e['auto_success'])} / "
              f"通过 {sum(1 for e in entries if e['auto_success'])}）")
        print(f"抽检单 -> {md_path}")
        print(f"待填判定 -> {jsonl_path}（给每题填 verdict: pass|fail，再带 --judgments 重跑）")
        return 0
    except (RunnerError, AuditError, FileNotFoundError) as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
