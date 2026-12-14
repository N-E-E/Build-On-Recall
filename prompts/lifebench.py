"""LifeBench vocabulary and rendering over shared compilation principles.

No function in this module accepts an answer, QA category, evidence label, or
other hidden benchmark metadata.
"""

from __future__ import annotations

import re
from typing import Mapping, Sequence

from core.schema import EvidencePair, MemoryRegion, RetrievalItem
from .principles import (
    EVENT_DETAILS_SYNC_ZH,
    EVENT_NARRATIVE_RULES_ZH,
    EVENT_STATUS_SYNC_ZH,
)


SYSTEM = (
    "你是一名严谨的个人记忆助手。用户消息先提供记忆，最后给出一项任务。"
    "只能使用所提供的记忆，并执行最后的任务。"
)


def _artifact(pair: EvidencePair) -> str:
    return str(pair.source_span.get("artifact_text") or pair.text).strip()


def _record(pair: EvidencePair) -> str:
    record_id = str(pair.source_span.get("dia_id") or pair.pair_id)
    speaker = "、".join(pair.speaker_names)
    return (
        f"[{record_id}] {speaker}：{_artifact(pair)}"
        if speaker
        else f"[{record_id}] {_artifact(pair)}"
    )


def sync_compiler_messages(
    region: MemoryRegion, pair_by_id: Mapping[str, EvidencePair]
) -> list[dict[str, str]]:
    records = "\n".join(pair_by_id[pair_id].text for pair_id in region.pair_ids)
    rules = "\n".join(
        (
            "- 只使用给出的记录，不预测或回答任何未来问题。",
            (
                "- 合并同一事件在短信、通话、日历、照片、通知、健康记录"
                "和助手对话中的重复或互补信息。"
            ),
            EVENT_DETAILS_SYNC_ZH,
            EVENT_STATUS_SYNC_ZH,
            EVENT_NARRATIVE_RULES_ZH[2],
            EVENT_NARRATIVE_RULES_ZH[3],
        )
    )
    user = f"""将下面按时间排列、来自同一天局部时段的手机记录整理成一段简洁、可独立理解的个人事件记忆。

要求：
{rules}

只返回以下 JSON：
{{"memory":"按时间组织的紧凑事件记忆"}}

日期：{region.timestamp_text}
手机记录：
{records}"""
    return [
        {
            "role": "system",
            "content": (
                "You organize a bounded set of personal digital records into "
                "faithful memory. Do not answer a future question and do not "
                "add information."
            ),
        },
        {"role": "user", "content": user},
    ]


def shared_sections(
    regions: Sequence[MemoryRegion],
    pair_by_id: Mapping[str, EvidencePair],
) -> str:
    if not regions:
        return "# 手机记录\n本次没有首次访问的记录段。\n\n# 手机记录结束\n\n"
    blocks = []
    for number, region in enumerate(regions, start=1):
        records = "\n".join(_record(pair_by_id[pair_id]) for pair_id in region.pair_ids)
        blocks.append(
            f"## 记录段 {number}\n"
            f"日期：{region.timestamp_text}\n"
            f"{records}\n"
            f"## 记录段 {number}结束"
        )
    return (
        "# 手机记录\n"
        "以下是按记忆时间顺序排列的若干记录段；每段内部的记录也按时间排列。\n\n"
        + "\n\n".join(blocks)
        + "\n\n# 手机记录结束\n\n"
    )


def async_compiler_messages(
    regions: Sequence[MemoryRegion],
    section_number: int,
    pair_by_id: Mapping[str, EvidencePair],
) -> list[dict[str, str]]:
    if section_number < 1 or section_number > len(regions):
        raise ValueError(f"invalid section number: {section_number}")
    region = regions[section_number - 1]
    record_ids = "、".join(
        str(pair_by_id[pair_id].source_span.get("dia_id") or pair_id)
        for pair_id in region.pair_ids
    )
    rules = "\n".join(
        (
            "- 只使用给出的记录，不预测或回答任何未来问题。",
            "- 合并同一事件在短信、通话、日历、照片、通知、健康记录和助手对话中的重复或互补信息。",
            EVENT_DETAILS_SYNC_ZH,
            EVENT_STATUS_SYNC_ZH,
            EVENT_NARRATIVE_RULES_ZH[2],
            EVENT_NARRATIVE_RULES_ZH[3],
        )
    )
    suffix = f"""# 整理要求
本次只整理“记录段 {section_number}”。该段包含以下记录 ID：
{record_ids}

只使用上面列出的记录 ID；即使其他记录段内容相关，也不要写入结果。

将该记录段整理成一段简洁、可独立理解的个人事件记忆。

要求：
{rules}

只返回以下 JSON：
{{"memory":"按时间组织的紧凑事件记忆"}}"""
    return [
        {"role": "system", "content": SYSTEM},
        {
            "role": "user",
            "content": shared_sections(regions, pair_by_id) + suffix,
        },
    ]


def _choice_question(question: str) -> bool:
    return bool(
        re.search(
            r"(?is)A\s*[:：.]\s*.+?B\s*[:：.]\s*.+?C\s*[:：.]\s*.+?D\s*[:：.]",
            question,
        )
    )


def _answer_instruction(question: str) -> str:
    return (
        "这是选择题。只输出一个选项字母（A、B、C、D 或 E），不要解释。"
        if _choice_question(question)
        else "简洁回答问题；若检索到的记录不足以回答，请明确说无法从记忆中确定。"
    )


def _async_answer_instruction(question: str) -> str:
    return (
        "这是选择题。只输出一个选项字母（A、B、C、D 或 E），不要解释。"
        if _choice_question(question)
        else "简洁回答问题；若这些记忆不足以回答，请明确说无法从记忆中确定。"
    )


def sync_answer_messages(
    question: str,
    compiled: Sequence[tuple[RetrievalItem, float]],
    raw: Sequence[EvidencePair],
    _pair_by_id: Mapping[str, EvidencePair],
) -> list[dict[str, str]]:
    blocks = [
        f"[Compiled memory {index} | sources: {', '.join(item.source_pair_ids)}]\n{item.text}"
        for index, (item, _) in enumerate(compiled, start=1)
    ]
    blocks.extend(
        f"[Raw phone record {index} | source: {pair.pair_id} | date: {pair.timestamp_text}]\n{pair.text}"
        for index, pair in enumerate(raw, start=1)
    )
    evidence = "\n\n".join(blocks) if blocks else "No relevant memory was retrieved."
    user = f"""你是个人记忆助手。请只依据检索到的个人记忆回答，不要使用外部知识或编造信息。
注意时间顺序；如果较新的记录明确更新了旧状态，以与问题时间范围相符的记录为准。
{_answer_instruction(question)}

检索到的记忆：
{evidence}

问题：
{question}

回答："""
    return [{"role": "user", "content": user}]


def async_answer_messages(
    question: str,
    new_regions: Sequence[MemoryRegion],
    compiled: Sequence[tuple[RetrievalItem, float]],
    raw: Sequence[EvidencePair],
    pair_by_id: Mapping[str, EvidencePair],
) -> list[dict[str, str]]:
    excluded = {pair_id for region in new_regions for pair_id in region.pair_ids}
    deduplicated, seen = [], set()
    for pair in raw:
        if pair.pair_id not in excluded and pair.pair_id not in seen:
            deduplicated.append(pair)
            seen.add(pair.pair_id)
    blocks = [
        f"[历史记忆 {number}]\n{item.text}"
        for number, (item, _) in enumerate(compiled, start=1)
    ]
    blocks.extend(
        f"[补充原始记录 {number} | 日期：{pair.timestamp_text}]\n{_record(pair)}"
        for number, pair in enumerate(deduplicated, start=1)
    )
    retrieved = "\n\n".join(blocks) if blocks else "无。"
    suffix = f"""# 其他相关记忆
{retrieved}

# 回答任务
只依据上面的个人记忆回答，不使用外部知识，不编造信息。注意时间顺序；如果新记录明确更新了旧状态，以符合问题时间范围的记录为准。
{_async_answer_instruction(question)}

问题：{question}
回答："""
    return [
        {"role": "system", "content": SYSTEM},
        {
            "role": "user",
            "content": shared_sections(new_regions, pair_by_id) + suffix,
        },
    ]
