"""LongMemEval-s* rendering over shared conversation-memory principles."""

from __future__ import annotations

from typing import Mapping, Sequence

from core.schema import EvidencePair, MemoryRegion, RetrievalItem
from .principles import (
    ATOMIC_SCHEMA,
    CONVERSATION_MEMORY_BUDGET,
    CONVERSATION_MEMORY_COVERAGE,
)


SYNC_COMPILER_SYSTEM = (
    "You record reusable memories from conversations. Preserve what was said "
    "and when, and never add outside information."
)
SHARED_SYSTEM = (
    "You are a careful conversation memory assistant. The user message "
    "contains conversation memory first and one task last. Use only the "
    "provided memory and follow the final task."
)
ANSWER_INSTRUCTION = (
    "The history chats are between an assistant and a user. Answer the question "
    "from the retrieved history as concisely as possible, using a single phrase "
    "when appropriate. For a recommendation or preference question, use the "
    "user's remembered information. If the retrieved history does not contain "
    "enough information, say so. Do not invent details."
)


def source_block(pair: EvidencePair) -> str:
    return (
        f"[SOURCE {pair.pair_id}]\n"
        f"evidence_timestamp: {pair.timestamp_text}\n"
        f"speakers: {', '.join(pair.speaker_names)}\n"
        f"{pair.text}\n"
        "[/SOURCE]"
    )


def format_region(
    region: MemoryRegion, pair_by_id: Mapping[str, EvidencePair]
) -> str:
    lines = [
        f"region_id: {region.region_id}",
        f"session_id: {region.session_id}",
        f"region_timestamp: {region.timestamp_text}",
        "ordered_source_pairs:",
    ]
    for pair_id in region.pair_ids:
        lines.append(source_block(pair_by_id[pair_id]))
    return "\n".join(lines)


def sync_compiler_messages(
    region: MemoryRegion, pair_by_id: Mapping[str, EvidencePair]
) -> list[dict[str, str]]:
    user = f"""Read the portion of a conversation below and write a short list of self-contained memories.

{CONVERSATION_MEMORY_COVERAGE}

{CONVERSATION_MEMORY_BUDGET} Return compact JSON only:
{{
  "memories": [
    {{"text": "self-contained memory", "source_pair_ids": ["source id"]}}
  ]
}}

{format_region(region, pair_by_id)}"""
    return [
        {"role": "system", "content": SYNC_COMPILER_SYSTEM},
        {"role": "user", "content": user},
    ]


def shared_sections(
    regions: Sequence[MemoryRegion],
    pair_by_id: Mapping[str, EvidencePair],
) -> str:
    if not regions:
        return "# New Conversation Sections\nNone.\n\n# End Conversation Sections\n\n"
    sections = []
    for number, region in enumerate(regions, start=1):
        sources = "\n\n".join(
            source_block(pair_by_id[pair_id]) for pair_id in region.pair_ids
        )
        sections.append(
            f"## Conversation Section {number}\n"
            "The source records in this section are in chronological order.\n\n"
            f"{sources}\n\n"
            f"## End Conversation Section {number}"
        )
    return (
        "# New Conversation Sections\n"
        "Each numbered section is a separate bounded portion of conversation.\n\n"
        + "\n\n".join(sections)
        + "\n\n# End Conversation Sections\n\n"
    )


def async_compiler_messages(
    regions: Sequence[MemoryRegion],
    section_number: int,
    pair_by_id: Mapping[str, EvidencePair],
) -> list[dict[str, str]]:
    if section_number < 1 or section_number > len(regions):
        raise ValueError(f"invalid section number: {section_number}")
    suffix = f"""# Task
Write reusable memories from only Conversation Section {section_number} above. Other sections are not evidence for this output.

Process every SOURCE in Conversation Section {section_number}, in order.

{CONVERSATION_MEMORY_COVERAGE}

{CONVERSATION_MEMORY_BUDGET}
- Cite only SOURCE IDs from Conversation Section {section_number}.
- Return compact JSON only, with no text outside the object.

Return this schema:
{ATOMIC_SCHEMA}
"""
    return [
        {"role": "system", "content": SHARED_SYSTEM},
        {
            "role": "user",
            "content": shared_sections(regions, pair_by_id) + suffix,
        },
    ]


def compiled_packet(
    ranked: Sequence[tuple[RetrievalItem, float]],
    pair_by_id: Mapping[str, EvidencePair],
) -> str:
    chunks = []
    for number, (item, _) in enumerate(ranked, start=1):
        timestamps = list(
            dict.fromkeys(
                pair_by_id[pair_id].timestamp_text
                for pair_id in item.source_pair_ids
                if pair_id in pair_by_id
            )
        )
        chunks.append(
            f"[Compiled Memory {number} | time: {'; '.join(timestamps)}]\n"
            f"{item.text}"
        )
    return "\n\n".join(chunks)


def raw_packet(pairs: Sequence[EvidencePair]) -> str:
    return "\n\n".join(
        f"[Raw Conversation {number} | time: {pair.timestamp_text}]\n{pair.text}"
        for number, pair in enumerate(pairs, start=1)
    )


def sync_answer_messages(
    question: str,
    compiled: Sequence[tuple[RetrievalItem, float]],
    raw: Sequence[EvidencePair],
    pair_by_id: Mapping[str, EvidencePair],
) -> list[dict[str, str]]:
    evidence = "\n\n".join(
        value
        for value in (
            compiled_packet(compiled, pair_by_id),
            raw_packet(raw),
        )
        if value
    ) or "No relevant conversation was retrieved."
    user = f"""{ANSWER_INSTRUCTION}

RETRIEVED HISTORY:
{evidence}

QUESTION:
{question}

ANSWER:"""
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
    other = "\n\n".join(
        value
        for value in (
            compiled_packet(compiled, pair_by_id),
            raw_packet(deduplicated),
        )
        if value
    ) or "No other relevant conversation was retrieved."
    suffix = f"""# Other Retrieved History
{other}

# Task
{ANSWER_INSTRUCTION}

QUESTION:
{question}

ANSWER:"""
    return [
        {"role": "system", "content": SHARED_SYSTEM},
        {
            "role": "user",
            "content": shared_sections(new_regions, pair_by_id) + suffix,
        },
    ]
