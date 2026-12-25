"""RAG 检索 worker：由 rag-hybrid-retrieval-qa 的 venv 解释器启动，stdin/stdout 走 JSONL。

协议（每行一个 JSON）：
  -> {"cmd": "search", "query": "...", "top_k": 4}
  <- {"ok": true, "results": [{rank, chunk_id, score, doc_id, title_path, url, page_title, text}], "latency_ms": 12.3}
  <- {"ok": false, "error": "..."}
  -> {"cmd": "quit"}

启动完成后先输出一行 {"ready": true, "chunks": N, "index_ms": ..., "load_ms": ...}。
本脚本只依赖标准库 + RAG 项目里的检索模块，不 import harness。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

K1 = 1.5
B = 0.75
RRF_K = 60
DEPTH = 50


def _write(proto: Any, payload: dict[str, Any]) -> None:
    proto.write(json.dumps(payload, ensure_ascii=False) + "\n")
    proto.flush()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rag-root", required=True)
    args = parser.parse_args()

    root = Path(args.rag_root).resolve()
    sys.path.insert(0, str(root))

    proto = sys.stdout
    proto.reconfigure(encoding="utf-8", newline="\n")
    sys.stdin.reconfigure(encoding="utf-8")
    # 协议通道保留给 proto；库里的 print（含模型加载日志）全部改道 stderr，
    # 否则主进程按行解析 JSON 会被这些杂输出打断。
    sys.stdout = sys.stderr

    from scripts.search import get_index, load_corpus
    from src.retrieval.fuse import RRFFusion
    from src.retrieval.rerank import Reranker, load_texts
    from src.retrieval.vector import VectorIndex

    corpus_path = root / "data" / "corpus.jsonl"
    rows = load_corpus(corpus_path)
    by_id = {r["chunk_id"]: r for r in rows}

    t0 = time.perf_counter()
    index, index_ms, _ = get_index(rows, corpus_path, K1, B)
    vector = VectorIndex.load()
    rrf = RRFFusion([index, vector], k=RRF_K, depth=DEPTH)
    texts = load_texts(corpus_path, with_title=True)
    reranker = Reranker(rrf, texts, depth=DEPTH)

    # 预热：把 embedding 与 cross-encoder 的加载成本算在启动里，首条查询不背锅
    reranker.search("预热", 1)
    load_ms = (time.perf_counter() - t0) * 1000
    _write(proto, {"ready": True, "chunks": len(rows), "index_ms": round(index_ms, 1), "load_ms": round(load_ms, 1)})

    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        try:
            request = json.loads(line)
        except json.JSONDecodeError as exc:
            _write(proto, {"ok": False, "error": f"请求不是合法 JSON：{exc}"})
            continue

        cmd = request.get("cmd", "search")
        if cmd == "quit":
            _write(proto, {"ok": True})
            break

        query = str(request.get("query", "")).strip()
        try:
            top_k = int(request.get("top_k", 4))
        except (TypeError, ValueError):
            top_k = 4
        top_k = max(1, min(top_k, 10))
        if not query:
            _write(proto, {"ok": False, "error": "query 不能为空"})
            continue

        try:
            t1 = time.perf_counter()
            hits = reranker.search(query, k=top_k)
            latency_ms = (time.perf_counter() - t1) * 1000
            results = []
            for rank, (chunk_id, score) in enumerate(hits, 1):
                row = by_id.get(chunk_id, {})
                results.append(
                    {
                        "rank": rank,
                        "chunk_id": chunk_id,
                        "score": float(score),
                        "doc_id": row.get("doc_id", ""),
                        "title_path": row.get("title_path", ""),
                        "url": row.get("url", ""),
                        "page_title": row.get("page_title", ""),
                        "text": row.get("text", ""),
                    }
                )
            _write(proto, {"ok": True, "results": results, "latency_ms": round(latency_ms, 1)})
        except Exception as exc:  # 单条查询失败不拖垮 worker
            _write(proto, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
