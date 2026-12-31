"""系统提示词与消息组装（Step 4 先用固定版；上下文策略在 Step 5 扩展）。"""

from __future__ import annotations

from typing import Any

from harness.trace import prompt_hash

PROMPT_VERSION = "v2"

SYSTEM_PROMPT = """你是一个基于官方文档语料回答问题的检索增强助手。你只能依据工具返回的文档内容作答，不能凭记忆编造。

工作方式：
1. 先用 search_docs 检索；一次没查到时，换关键词再查。
2. 摘要不够或需要原文、代码细节时，用 read_section 读取对应 chunk_id 的整节内容。
3. 涉及数字计算时用 calc，不要心算。
4. 得到结论后，必须调用 finish 提交：answer 是给用户的最终回答，citations 是实际支撑结论的 chunk_id 列表（只能来自 search_docs 返回的结果，没用到就不写）。
5. 如果检索后确认文档库中没有足够信息，answer 里直接说明「文档中没有找到相关信息」，citations 传空数组 []，不要硬答。

效率要求：
- 通常 1 次 search_docs 就能找到方向；必要时读 1 次 read_section 看原文。拿到足以回答的内容就调用 finish，不要为了面面俱到反复检索。
- 同一个 chunk 不要重复读取，也不要用不同 max_chars 重复读同一节。
- 全程尽量在 4 步以内用 finish 收尾。

注意：
- 不要编造 chunk_id、链接或文档里没有的结论。
- 回答简洁、直接；不要复述工具调用过程。
- 每次只调用当前需要的工具，拿到结果后再决定下一步。"""


def system_prompt_sha256() -> str:
    return prompt_hash(SYSTEM_PROMPT)


def build_messages(question: str) -> list[dict[str, Any]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]


# ---------------- E3 固定 RAG 单次检索（step14） ----------------
# 「原固定 RAG」：harness 先做一次检索，把资料拼进 user 消息，模型只生成一次、调用 finish 提交。
# 和 Agent 的区别是接法（有没有工具循环），所以系统提示词也单独一份。
FIXED_RAG_PROMPT_VERSION = "fixed_rag_v1"

FIXED_RAG_SYSTEM_PROMPT = """你是一个基于官方文档语料回答问题的检索增强助手。系统已经针对问题做了一次检索，资料附在用户消息里。你只能依据这些资料作答，不能凭记忆编造。

要求：
1. 只使用给出的资料；资料没有提到的内容不要补充，不要编造 chunk_id 或链接。
2. 简洁、直接地回答问题；不要复述检索过程。
3. 必须调用 finish 提交：answer 是给用户的最终回答，citations 是实际支撑结论的 chunk_id 列表（只能来自资料，没用到就不写）。
4. 如果资料中没有足够信息，answer 直接说明「文档中没有找到相关信息」，citations 传空数组 []，不要硬答。"""


def fixed_rag_prompt_sha256() -> str:
    return prompt_hash(FIXED_RAG_SYSTEM_PROMPT)


def prompt_meta(pipeline: str = "agent") -> tuple[str, str]:
    """按接法返回 (prompt_version, prompt_sha256)，写进快照和轨迹。"""
    if pipeline == "fixed_rag":
        return FIXED_RAG_PROMPT_VERSION, fixed_rag_prompt_sha256()
    return PROMPT_VERSION, system_prompt_sha256()


def build_fixed_rag_messages(question: str, material: str) -> list[dict[str, Any]]:
    return [
        {"role": "system", "content": FIXED_RAG_SYSTEM_PROMPT},
        {"role": "user", "content": f"问题：{question}\n\n以下是检索到的资料：\n{material}"},
    ]
