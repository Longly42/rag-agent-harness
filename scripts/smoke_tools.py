"""四个工具的冒烟脚本（会真实调用 RAG 检索；首次会启动 worker，约 20~40 秒）。

    .\\.venv\\Scripts\\python.exe scripts\\smoke_tools.py
    .\\.venv\\Scripts\\python.exe scripts\\smoke_tools.py --skip-search   # 不启动 RAG worker
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from harness.tools import build_default_tools  # noqa: E402
from harness.tools.corpus_store import get_corpus_store  # noqa: E402


def show(title: str, res, limit: int = 500) -> None:
    flag = "OK " if res.ok else "ERR"
    print(f"[{flag}] {title} | error={res.meta.get('error')}")
    text = res.content if len(res.content) <= limit else res.content[:limit] + "…"
    for line in text.splitlines():
        print("   " + line)
    print()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-search", action="store_true", help="跳过 search_docs（不启动 RAG worker）")
    parser.add_argument("--query", default="Django SESSION_COOKIE_DOMAIN 不生效")
    args = parser.parse_args()

    toolbox = build_default_tools()
    checks: list[bool] = []

    calc = toolbox.execute("calc", {"expression": "(1200*0.8)+35"})
    show("calc", calc)
    checks.append(calc.ok)

    chunk_id = None
    if not args.skip_search:
        t0 = time.perf_counter()
        search = toolbox.execute("search_docs", {"query": args.query, "top_k": 3})
        show(f"search_docs（{time.perf_counter() - t0:.1f}s，含 worker 启动）", search)
        checks.append(search.ok)
        if search.ok and search.meta.get("results"):
            chunk_id = search.meta["results"][0]["chunk_id"]

    if chunk_id is None:
        chunk_id = next(iter(get_corpus_store().by_id))
    section = toolbox.execute("read_section", {"chunk_id": chunk_id})
    show(f"read_section（{chunk_id}）", section, limit=300)
    checks.append(section.ok)

    finish = toolbox.execute("finish", {"answer": "冒烟答案", "citations": [chunk_id]})
    show("finish", finish)
    checks.append(finish.ok)

    ok = all(checks)
    print("ALL OK" if ok else "SOME FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
