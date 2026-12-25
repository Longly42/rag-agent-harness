"""RagClient：拉起 rag_worker 子进程（RAG 项目的 venv 解释器），按行收发 JSON。

为什么要常驻子进程而不是每次 import：
    检索要加载 bge 向量模型 + bge-reranker（首次约 20s）。常驻一次、后续每查 ~1s，
    否则 40 题 × 每步一次检索全都在重复付模型加载的钱。
"""

from __future__ import annotations

import atexit
import json
import os
import queue
import subprocess
import threading
from pathlib import Path
from typing import Any

from harness.tools import rag_paths

WORKER_SCRIPT = Path(__file__).with_name("rag_worker.py")


class RagError(RuntimeError):
    """RAG 检索桥不可用或查询失败。"""


class RagClient:
    def __init__(
        self,
        python: str | Path | None = None,
        worker: str | Path | None = None,
        rag_root: str | Path | None = None,
        startup_timeout: float = 420.0,
        request_timeout: float = 300.0,
    ):
        self._python = Path(python) if python else None
        self._worker = Path(worker) if worker else WORKER_SCRIPT
        self._rag_root = Path(rag_root) if rag_root else None
        self._startup_timeout = startup_timeout
        self._request_timeout = request_timeout
        self._proc: subprocess.Popen[str] | None = None
        self._queue: queue.Queue[str | None] = queue.Queue()
        self._lock = threading.Lock()

    # ---------- 生命周期 ----------

    def _spawn(self) -> None:
        python = self._python or rag_paths.rag_python()
        root = self._rag_root or rag_paths.rag_root()
        if not python.exists():
            raise RagError(f"找不到 RAG 解释器：{python}（可设环境变量 RAG_PYTHON）")
        if not root.exists():
            raise RagError(f"找不到 RAG 项目目录：{root}（可设环境变量 RAG_PROJECT_ROOT）")

        env = os.environ.copy()
        env["RAG_PROJECT_ROOT"] = str(root)
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUTF8"] = "1"
        kwargs: dict[str, Any] = {}
        if os.name == "nt":
            kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
        # 默认丢弃 worker 的 stderr（模型加载日志很吵）；排查时设 HARNESS_RAG_WORKER_STDERR=1
        stderr = None if os.getenv("HARNESS_RAG_WORKER_STDERR") else subprocess.DEVNULL

        proc = subprocess.Popen(
            [str(python), "-u", str(self._worker), "--rag-root", str(root)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=stderr,
            text=True,
            encoding="utf-8",
            bufsize=1,
            env=env,
            **kwargs,
        )
        self._proc = proc
        self._queue = queue.Queue()

        q = self._queue

        def pump() -> None:
            assert proc.stdout is not None
            try:
                for line in proc.stdout:
                    q.put(line)
            finally:
                q.put(None)

        threading.Thread(target=pump, daemon=True, name="rag-worker-pump").start()

    def _kill(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        try:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    proc.kill()
        except OSError:
            pass

    def close(self) -> None:
        with self._lock:
            proc = self._proc
            if proc is not None and proc.poll() is None and proc.stdin is not None:
                try:
                    proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                    proc.stdin.flush()
                    proc.wait(timeout=3)
                except (OSError, subprocess.TimeoutExpired):
                    pass
            self._kill()

    # ---------- 通信 ----------

    def _read_line(self, timeout: float) -> str:
        try:
            line = self._queue.get(timeout=timeout)
        except queue.Empty as exc:
            self._kill()
            raise RagError(f"RAG worker {timeout:.0f}s 内无响应，已回收；下次调用会重启") from exc
        if line is None:
            self._kill()
            raise RagError("RAG worker 已退出（可设 HARNESS_RAG_WORKER_STDERR=1 查看其 stderr）")
        return line

    def _ensure_ready(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        self._spawn()
        line = self._read_line(self._startup_timeout)
        try:
            msg = json.loads(line)
        except json.JSONDecodeError as exc:
            self._kill()
            raise RagError(f"RAG worker 启动输出异常：{line[:200]!r}") from exc
        if not msg.get("ready"):
            self._kill()
            raise RagError(f"RAG worker 未能就绪：{msg.get('error') or msg}")

    def search(self, query: str, top_k: int = 4) -> list[dict[str, Any]]:
        text = query.strip()
        if not text:
            raise RagError("query 不能为空")
        with self._lock:
            self._ensure_ready()
            assert self._proc is not None and self._proc.stdin is not None
            payload = json.dumps({"cmd": "search", "query": text, "top_k": top_k}, ensure_ascii=False)
            try:
                self._proc.stdin.write(payload + "\n")
                self._proc.stdin.flush()
            except OSError as exc:
                self._kill()
                raise RagError(f"向 RAG worker 发送请求失败：{exc}") from exc
            line = self._read_line(self._request_timeout)
            try:
                msg = json.loads(line)
            except json.JSONDecodeError as exc:
                self._kill()
                raise RagError(f"RAG worker 返回异常：{line[:200]!r}") from exc
            if not msg.get("ok"):
                raise RagError(str(msg.get("error") or "RAG 检索失败"))
            return list(msg.get("results") or [])


_client: RagClient | None = None
_client_lock = threading.Lock()


def get_rag_client() -> RagClient:
    """进程内单例：第一次真正调用 search_docs 时才启动 worker。"""
    global _client
    with _client_lock:
        if _client is None:
            _client = RagClient()
            atexit.register(_client.close)
        return _client
