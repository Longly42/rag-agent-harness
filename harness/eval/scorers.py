"""打分器：结果分 + 过程分 + 五类失败归因（W2 第一步）。

为什么从轨迹打分、而不是从 RunResult 打分：
    RunResult 只有「最后交了什么」，过程指标（工具调用、非法参数、重复调用、
    故障重试）全在 trace.jsonl 里。跑批器把轨迹落盘后，打分器只读 (task, events)，
    同一份证据既能离线重算，也能对历史 run 复评 —— 换判分口径不用重跑模型。

三类输出（score_run 的返回）：
    result    结果分：这题做对了没有（success 0/1 + 各项子判定）
    process   过程分：多少步 / 多少 token、调用合不合法、有没有重复、多少错误
    failures  失败归因：只对 success=False 的题打标签，五类见 FAILURE_KINDS

判分口径（与 eval/README.md 对齐）：
    正样本  success = 正常 finish + 关键词全覆盖 + 引用命中 gold chunk（chunk 级）
                      + 必需工具都成功用过 + 没有编造引用
    负样本  success = 正常 finish + 明确拒答 + citations 为空 + 没有编造引用
    节级引用命中只做参考指标、不参与 success —— chunk 级更严，与 RAG 项目的双口径一致。

五类失败归因（只有 success=False 才打；success=True 的过程瑕疵看过程分）：
    retrieval_miss        检索未召回：正样本且 gold chunk 从未出现在任何 search_docs /
                          read_section 的结果里
    wrong_tool            工具选错：required_tools 里有工具没被成功调用过
    bad_arguments         参数错：出现非法/无效调用（见 ILLEGAL_ERRORS）
    non_convergence       不收敛：没有正常 finish（max_steps / loop_detected /
                          token_budget / no_finish / llm_error / 轨迹缺 run_end）
    fabricated_citation   编造引用：citations 里出现本次运行任何工具都没返回过的 chunk_id
                          （哪怕它在语料里真实存在，没查到就引用也算编造）

    failures 是全部命中的标签；primary_failure 按优先级取一个：
    non_convergence > fabricated_citation > retrieval_miss > bad_arguments > wrong_tool。
    五类都不沾的（例如关键词没答全但证据、引用、工具都对）primary=None，报告归入「未归类」。
"""

from __future__ import annotations

import re
import statistics
from typing import Any

from harness.tools.corpus_store import CorpusStore, get_corpus_store

# 归因类别的固定顺序（报表按这个顺序展示）
FAILURE_KINDS = ("retrieval_miss", "wrong_tool", "bad_arguments", "non_convergence", "fabricated_citation")

# primary_failure 的优先级：先看「有没有把答案交出来」，再看「交出来的东西可不可信」
_PRIMARY_ORDER = ("non_convergence", "fabricated_citation", "retrieval_miss", "bad_arguments", "wrong_tool")

# 拒答话术（系统提示要求「文档中没有找到相关信息」；其余是模型常见的等价说法）。
# 这是启发式判定：宁可把「没有找到相关」这类说法都算拒答，也不要求逐字一致。
REFUSAL_MARKERS = (
    "文档中没有找到相关信息",
    "文档中未涉及",
    "没有找到相关",
    "未找到相关",
    "没有相关信息",
    "无法回答",
)

# 模型自己的调用问题：协议层非法（JSON 坏 / schema 不过 / 未知工具）+
# 业务层参数无效（空 query / 不存在的 chunk_id / 算不出的表达式）。
# 环境与服务类失败（search_unavailable / tool_exception / 注入故障）不算模型的错，
# 只计入 tool_errors。
ILLEGAL_ERRORS = frozenset(
    {"unknown_tool", "invalid_json", "invalid_arguments", "empty_query", "not_found", "calc_error"}
)


# ---------------- 小工具 ----------------
def normalize_text(text: str) -> str:
    """小写 + 去掉所有空白，用于关键词子串匹配（与 tasks 里 answer_keywords 的约定一致）。"""
    return re.sub(r"\s+", "", str(text)).lower()


def keyword_hits(answer: str, keywords: list[str]) -> tuple[list[str], list[str]]:
    """返回 (命中关键词, 未命中关键词)。关键词在任务集里已是小写无空格，这里再归一化一遍防标注手滑。"""
    text = normalize_text(answer)
    hit: list[str] = []
    missing: list[str] = []
    for kw in keywords or []:
        (hit if normalize_text(kw) in text else missing).append(kw)
    return hit, missing


def is_refusal(answer: str) -> bool:
    """答案是不是明确拒答（命中 REFUSAL_MARKERS 之一）。"""
    text = str(answer or "")
    return any(marker in text for marker in REFUSAL_MARKERS)


# ---------------- 轨迹解析 ----------------
def _flatten_calls(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """把各 step 里的 tool_calls 摊平成一条条记录；字段缺失按保守值处理。"""
    calls: list[dict[str, Any]] = []
    for event in events:
        if event.get("type") != "step":
            continue
        for raw in event.get("tool_calls") or []:
            result = raw.get("result") or {}
            meta = result.get("meta") or {}
            calls.append(
                {
                    "step": event.get("step"),
                    "name": raw.get("name"),
                    "arguments_raw": raw.get("arguments_raw", ""),
                    "valid_arguments": bool(raw.get("valid_arguments", True)),
                    "ok": bool(result.get("ok")),
                    "error": meta.get("error"),
                    "meta": meta,
                }
            )
    return calls


def observed_chunk_ids(calls: list[dict[str, Any]]) -> set[str]:
    """本次运行里「工具真的把哪些 chunk 递到过模型眼前」。

    只认成功调用：search_docs 的 results[*].chunk_id，read_section 的 chunk_id +
    section_chunks（读整节时同小节的块也会展示）。
    """
    seen: set[str] = set()
    for call in calls:
        if not call["ok"]:
            continue
        meta = call["meta"]
        if call["name"] == "search_docs":
            for item in meta.get("results") or []:
                if isinstance(item, dict) and item.get("chunk_id"):
                    seen.add(str(item["chunk_id"]))
        elif call["name"] == "read_section":
            if meta.get("chunk_id"):
                seen.add(str(meta["chunk_id"]))
            for cid in meta.get("section_chunks") or []:
                seen.add(str(cid))
    return seen


def _is_illegal(call: dict[str, Any]) -> bool:
    return (not call["valid_arguments"]) or (call["error"] in ILLEGAL_ERRORS)


def _section_key(corpus: CorpusStore, chunk_id: str) -> tuple[str, str] | None:
    row = corpus.get(chunk_id)
    if row is None:
        return None
    return (row.get("doc_id", ""), row.get("title_path", ""))


# ---------------- 主入口 ----------------
def score_run(
    task: dict[str, Any],
    events: list[dict[str, Any]],
    *,
    corpus: CorpusStore | None = None,
) -> dict[str, Any]:
    """一道题 + 一条轨迹 -> 结果分 / 过程分 / 失败归因。

    corpus 默认读语料库（节级口径要按 chunk_id 反查 doc_id + title_path）；
    单测传一个假 CorpusStore 即可离线跑，不碰真实语料。
    """
    corpus = corpus or get_corpus_store()
    steps = [event for event in events if event.get("type") == "step"]
    end = next((event for event in reversed(events) if event.get("type") == "run_end"), None)
    start = next((event for event in events if event.get("type") == "run_start"), None)

    complete = end is not None
    finished = bool(end and end.get("finished"))
    stop_reason = end.get("stop_reason") if end else None
    answer = str(end.get("answer", "") or "") if end else ""
    citations = [str(c) for c in (end.get("citations") or [])] if end else []

    calls = _flatten_calls(events)
    observed = observed_chunk_ids(calls)
    cited = set(citations)

    # ---- 结果分 ----
    negative = bool(task.get("negative"))
    gold = {str(c) for c in (task.get("gold_chunks") or [])}
    keywords = list(task.get("answer_keywords") or [])
    required_tools = list(task.get("required_tools") or [])

    # 必需工具：至少有一次成功调用（失败后重试成功也算）
    used_ok = {call["name"] for call in calls if call["ok"]}
    missing_tools = [tool for tool in required_tools if tool not in used_ok]

    fabricated = sorted(cited - observed)
    refused = is_refusal(answer)

    if negative:
        hit_kw, missing_kw = [], []
        answer_ok: bool | None = None
        citation_hit: bool | None = None
        section_hit: bool | None = None
        refusal_ok: bool | None = refused and not citations and not fabricated
        success = bool(finished and refusal_ok)
    else:
        hit_kw, missing_kw = keyword_hits(answer, keywords)
        answer_ok = not missing_kw
        citation_hit = bool(cited & gold)
        gold_secs = {key for key in (_section_key(corpus, g) for g in gold) if key is not None}
        cited_secs = {key for key in (_section_key(corpus, c) for c in cited) if key is not None}
        section_hit = bool(gold_secs & cited_secs)
        refusal_ok = None
        success = bool(
            finished and answer_ok and citation_hit and not missing_tools and not fabricated
        )

    result = {
        "success": success,
        "finished": finished,
        "complete": complete,           # 轨迹有没有 run_end（False=中途崩了/被截断）
        "stop_reason": stop_reason,
        "answer_ok": answer_ok,         # 正样本：关键词全覆盖；负样本：None
        "keyword_hits": hit_kw,
        "keyword_missing": missing_kw,
        "citation_hit": citation_hit,   # chunk 级：引用里有没有 gold；负样本 None
        "section_hit": section_hit,     # 节级：引用与 gold 同小节即可；负样本 None
        "refused": refused,             # 答案是否命中拒答话术（正样本可看误拒）
        "refusal_ok": refusal_ok,       # 负样本：拒答 + 零引用 + 无编造
        "fabricated_citations": fabricated,
        "missing_tools": missing_tools,
    }

    # ---- 过程分 ----
    illegal_calls = sum(1 for call in calls if _is_illegal(call))

    # 重复调用：同工具同参、且上一次同签名调用是成功的，再调一遍才算重复；
    # 失败后的重试（包括注入故障后的自愈）不算 —— 那正是希望模型做的事。
    last_ok: dict[tuple[str, str], bool] = {}
    duplicate_calls = 0
    for call in calls:
        sig = (str(call["name"]), str(call["arguments_raw"]))
        if sig in last_ok and last_ok[sig]:
            duplicate_calls += 1
        last_ok[sig] = call["ok"]

    usage = end.get("usage_total") if end else None
    if not usage:
        usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        for event in steps:
            u = (event.get("llm") or {}).get("usage") or {}
            for key in usage:
                usage[key] += int(u.get(key, 0) or 0)

    latency = end.get("latency_ms") if end else None
    process = {
        "steps": len(steps),
        "tool_calls": len(calls),
        "tool_errors": sum(1 for call in calls if not call["ok"]),
        "illegal_calls": illegal_calls,
        "duplicate_calls": duplicate_calls,
        "faults_injected": sum(1 for call in calls if call["error"] == "injected_fault"),
        "prompt_tokens": int(usage.get("prompt_tokens", 0) or 0),
        "completion_tokens": int(usage.get("completion_tokens", 0) or 0),
        "total_tokens": int(usage.get("total_tokens", 0) or 0),
        "latency_ms": float(latency) if latency is not None else None,
    }

    failures, primary = attribute_failures(
        task,
        result,
        process,
        observed=observed,
    )

    return {
        "task_id": task.get("id") or (start or {}).get("task_id"),
        "kind": task.get("kind"),
        "split": task.get("split"),
        "negative": negative,
        "result": result,
        "process": process,
        "failures": failures,
        "primary_failure": primary,
    }


def attribute_failures(
    task: dict[str, Any],
    result: dict[str, Any],
    process: dict[str, Any],
    *,
    observed: set[str] | None = None,
) -> tuple[list[str], str | None]:
    """五类失败归因。返回 (全部命中标签按优先级排, 主归因或 None)。

    成功题不打失败标签（过程瑕疵已由过程分记录），直接返回 ([], None)。
    observed 为 None 时无法判断检索召回，跳过 retrieval_miss。
    """
    if result.get("success"):
        return [], None

    gold = {str(c) for c in (task.get("gold_chunks") or [])}
    matched: set[str] = set()
    if not result.get("finished"):
        matched.add("non_convergence")
    if result.get("fabricated_citations"):
        matched.add("fabricated_citation")
    if observed is not None and (not task.get("negative")) and gold and not (gold & observed):
        matched.add("retrieval_miss")
    if process.get("illegal_calls", 0) > 0:
        matched.add("bad_arguments")
    if result.get("missing_tools"):
        matched.add("wrong_tool")

    failures = [kind for kind in _PRIMARY_ORDER if kind in matched]
    return failures, (failures[0] if failures else None)


# ---------------- 汇总 ----------------
def _rate(numerator: int, denominator: int) -> float | None:
    """分母为 0 的比率返回 None（报告里显示「—」），不拿 0.0 冒充「全错」。"""
    return round(numerator / denominator, 4) if denominator else None


def aggregate(scores: list[dict[str, Any]]) -> dict[str, Any]:
    """逐题得分 -> 一行可写进 report.json 的汇总指标。"""
    n = len(scores)
    if n == 0:
        return {"n": 0}

    pos = [s for s in scores if not s["negative"]]
    neg = [s for s in scores if s["negative"]]
    failed = [s for s in scores if not s["result"]["success"]]

    calls = sum(s["process"]["tool_calls"] for s in scores)
    tool_errors = sum(s["process"]["tool_errors"] for s in scores)
    illegal = sum(s["process"]["illegal_calls"] for s in scores)
    duplicates = sum(s["process"]["duplicate_calls"] for s in scores)
    latencies = [s["process"]["latency_ms"] for s in scores if s["process"]["latency_ms"] is not None]

    failure_counts = {
        kind: sum(1 for s in failed if s["primary_failure"] == kind) for kind in FAILURE_KINDS
    }
    failure_counts["unclassified"] = sum(1 for s in failed if s["primary_failure"] is None)

    by_kind: dict[str, dict[str, Any]] = {}
    for kind in sorted({s["kind"] for s in scores if s.get("kind")}):
        group = [s for s in scores if s.get("kind") == kind]
        by_kind[kind] = {
            "n": len(group),
            "success_rate": _rate(sum(1 for s in group if s["result"]["success"]), len(group)),
        }

    return {
        "n": n,
        "success_rate": _rate(sum(1 for s in scores if s["result"]["success"]), n),
        "finished_rate": _rate(sum(1 for s in scores if s["result"]["finished"]), n),
        "citation_hit_rate": _rate(sum(1 for s in pos if s["result"]["citation_hit"]), len(pos)),
        "section_hit_rate": _rate(sum(1 for s in pos if s["result"]["section_hit"]), len(pos)),
        "refusal_accuracy": _rate(sum(1 for s in neg if s["result"]["refusal_ok"]), len(neg)),
        "tool_success_rate": _rate(calls - tool_errors, calls),
        "illegal_call_rate": _rate(illegal, calls),
        "duplicate_call_rate": _rate(duplicates, calls),
        "avg_steps": round(statistics.fmean(s["process"]["steps"] for s in scores), 2),
        "avg_tokens": round(statistics.fmean(s["process"]["total_tokens"] for s in scores), 1),
        "latency_p50_ms": round(statistics.median(latencies), 1) if latencies else None,
        "failure_counts": failure_counts,
        "by_kind": by_kind,
    }
