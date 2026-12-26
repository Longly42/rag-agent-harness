"""5 条冒烟题：端到端验证 loop + 工具 + 轨迹（W1 DoD）。

    .\\.venv\\Scripts\\python.exe scripts\\smoke_run.py            # 全跑 5 条
    .\\.venv\\Scripts\\python.exe scripts\\smoke_run.py --limit 1  # 只跑第一条
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from harness.loop import LoopConfig, run_task  # noqa: E402

SMOKE_TASKS = [
    {
        "id": "smoke-1",
        "question": "在 Django 里，输入正确的用户名和密码登录后，页面又跳回登录页，而且没有任何报错信息，常见原因是什么？应该设置哪个配置项？",
    },
    {
        "id": "smoke-2",
        "question": "Vue 3 里 ref 和 reactive 有什么区别？什么时候该用哪一个？",
    },
    {
        "id": "smoke-3",
        "question": "Django 的 SESSION_COOKIE_AGE 默认值是多少秒？把这个默认值换算成天是多少天？请用计算工具算。",
    },
    {
        "id": "smoke-4",
        "question": "Kubernetes 的 PodDisruptionBudget 应该怎么配置？需要设置哪些字段？",
    },
    {
        "id": "smoke-5",
        "question": "Python 中 list 和 tuple 有什么区别？tuple 可以修改吗？",
    },
]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=len(SMOKE_TASKS))
    parser.add_argument("--max-steps", type=int, default=8)
    args = parser.parse_args()

    tasks = SMOKE_TASKS[: max(1, min(args.limit, len(SMOKE_TASKS)))]
    config = LoopConfig(max_steps=max(1, args.max_steps))
    results = []

    for index, task in enumerate(tasks, 1):
        t0 = time.perf_counter()
        res = run_task(task["question"], task_id=task["id"], config=config)
        elapsed = time.perf_counter() - t0
        results.append(res)
        answer = " ".join(res.answer.split())
        preview = answer if len(answer) <= 160 else answer[:160] + "…"
        print(
            f"[{index}/{len(tasks)}] {task['id']} finished={res.finished} stop={res.stop_reason} "
            f"steps={res.steps} tokens={res.usage_total['total_tokens']} {elapsed:.1f}s"
        )
        print(f"    answer: {preview or '(empty)'}")
        print(f"    citations: {', '.join(res.citations) or '(none)'}")
        print(f"    trace: {res.trace_path}")

    ok = sum(1 for r in results if r.finished)
    print(f"SUMMARY: {ok}/{len(results)} finished")
    return 0 if ok == len(results) else 2


if __name__ == "__main__":
    raise SystemExit(main())
