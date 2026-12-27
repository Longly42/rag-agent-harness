import json
from collections import Counter
from pathlib import Path

import pytest

from harness.tools.rag_paths import corpus_path

TASKS_PATH = Path(__file__).resolve().parents[1] / "eval" / "tasks.jsonl"

KINDS = ("multi_hop", "compare", "calc", "unanswerable", "fault_recovery")
REQUIRED_KEYS = {
    "id",
    "kind",
    "split",
    "question",
    "gold_answer",
    "gold_chunks",
    "answer_keywords",
    "required_tools",
    "max_steps",
    "negative",
    "fault",
    "notes",
}


def load_tasks():
    lines = [line for line in TASKS_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [json.loads(line) for line in lines]


def test_count_and_split():
    tasks = load_tasks()
    assert len(tasks) == 40
    assert len({t["id"] for t in tasks}) == 40
    assert len({t["question"] for t in tasks}) == 40
    assert Counter(t["kind"] for t in tasks) == {k: 8 for k in KINDS}
    assert Counter(t["split"] for t in tasks) == {"dev": 30, "test": 10}
    for kind in KINDS:
        splits = Counter(t["split"] for t in tasks if t["kind"] == kind)
        assert splits == {"dev": 6, "test": 2}


def test_fields_and_types():
    for task in load_tasks():
        assert set(task) == REQUIRED_KEYS, task["id"]
        assert task["kind"] in KINDS
        assert task["split"] in ("dev", "test")
        assert isinstance(task["question"], str) and task["question"].strip()
        assert isinstance(task["gold_answer"], str) and task["gold_answer"].strip()
        assert isinstance(task["gold_chunks"], list) and all(isinstance(c, str) for c in task["gold_chunks"])
        assert isinstance(task["answer_keywords"], list)
        assert isinstance(task["required_tools"], list) and task["required_tools"]
        assert isinstance(task["max_steps"], int) and 1 <= task["max_steps"] <= 10
        assert isinstance(task["negative"], bool)
        assert task["fault"] is None or isinstance(task["fault"], dict)
        assert task["id"].startswith({"multi_hop": "t1", "compare": "t2", "calc": "t3", "unanswerable": "t4", "fault_recovery": "t5"}[task["kind"]])


def test_positive_tasks_have_gold_and_keywords():
    for task in load_tasks():
        if task["negative"]:
            continue
        assert task["gold_chunks"], task["id"]
        assert task["answer_keywords"], task["id"]
        assert all(k == k.lower() and " " not in k for k in task["answer_keywords"]), task["id"]


def test_unanswerable_tasks():
    for task in load_tasks():
        if task["kind"] != "unanswerable":
            continue
        assert task["negative"] is True
        assert task["gold_chunks"] == []
        assert task["answer_keywords"] == []
        assert task["fault"] is None
        assert task["max_steps"] <= 4


def test_calc_tasks_require_calc_tool():
    for task in load_tasks():
        if task["kind"] == "calc":
            assert "calc" in task["required_tools"], task["id"]
            assert "search_docs" in task["required_tools"], task["id"]
        else:
            assert "calc" not in task["required_tools"], task["id"]


def test_fault_tasks():
    for task in load_tasks():
        if task["kind"] != "fault_recovery":
            assert task["fault"] is None, task["id"]
            continue
        fault = task["fault"]
        assert fault is not None, task["id"]
        assert fault["kind"] == "tool_error_once"
        assert fault["tool"] == "search_docs"
        assert fault["times"] == 1
        assert fault["message"]
        assert task["negative"] is False
        assert task["gold_chunks"], task["id"]


@pytest.mark.skipif(not corpus_path().exists(), reason="需要同级 rag-hybrid-retrieval-qa 的语料文件")
def test_gold_chunks_exist_in_corpus():
    ids = set()
    with corpus_path().open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                ids.add(json.loads(line)["chunk_id"])
    for task in load_tasks():
        missing = [c for c in task["gold_chunks"] if c not in ids]
        assert not missing, f"{task['id']} 引用了不存在的 chunk: {missing}"
