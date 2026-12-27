"""评测包：打分器（step7）；跑批器 / 报表在后续 step 补。

目录名 `eval`（项目根）是 Python 关键字、不能当包名，所以代码放在 `harness/eval/`，
任务数据仍以 `eval/tasks.jsonl` 为准。
"""

from harness.eval.scorers import (
    FAILURE_KINDS,
    REFUSAL_MARKERS,
    aggregate,
    attribute_failures,
    is_refusal,
    keyword_hits,
    score_run,
)

__all__ = [
    "FAILURE_KINDS",
    "REFUSAL_MARKERS",
    "aggregate",
    "attribute_failures",
    "is_refusal",
    "keyword_hits",
    "score_run",
]
