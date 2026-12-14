"""DetectiveQA narrative-memory rendering without task-solving instructions."""

from __future__ import annotations

from typing import Mapping, Sequence

from core.schema import EvidencePair, MemoryRegion, RetrievalItem
from .principles import STORY_NARRATIVE_COVERAGE


SYNC_COMPILER_SYSTEM = (
    "You shorten story passages while preserving stated events and relationships. "
    "Do not solve a future task or add outside information."
)
SHARED_SYSTEM = (
    "You are a careful narrative-memory assistant. The user message contains "
    "book passages first and one task last. Use only the passages and follow "
    "the final task."
)
ANSWER_INSTRUCTION = (
    "Answer the question using only the retrieved passages from the book. "
    "Follow the output format requested inside the question. Select exactly "
    "one of the provided choices; do not use outside knowledge."
)


def region_text(
    region: MemoryRegion, pair_by_id: Mapping[str, EvidencePair]
) -> str:
    return "\n".join(pair_by_id[value].text for value in region.pair_ids)


def sync_compiler_messages(
    region: MemoryRegion, pair_by_id: Mapping[str, EvidencePair]
) -> list[dict[str, str]]:
    passage = region_text(region, pair_by_id)
    user = f"""Read the consecutive story passage below and write a shorter factual account that can be understood without the original passage.

{STORY_NARRATIVE_COVERAGE} Write no more than 180 words.

Return JSON only:
{{"episode":"short factual account"}}

STORY PASSAGE:
{passage}"""
    return [
        {"role": "system", "content": SYNC_COMPILER_SYSTEM},
        {"role": "user", "content": user},
    ]


def source_block(pair: EvidencePair) -> str:
    return f"[SOURCE {pair.pair_id}]\n{pair.text}\n[/SOURCE]"


def shared_sections(
    regions: Sequence[MemoryRegion],
    pair_by_id: Mapping[str, EvidencePair],
) -> str:
    if not regions:
        return "# New Book Sections\nNone.\n\n# End Book Sections\n\n"
    sections = []
    for number, region in enumerate(regions, start=1):
        sources = "\n\n".join(
            source_block(pair_by_id[value]) for value in region.pair_ids
        )
        sections.append(
            f"## Book Section {number}\n"
            "The source passages in this section are in book order.\n\n"
            f"{sources}\n\n"
            f"## End Book Section {number}"
        )
    return (
        "# New Book Sections\n"
        "Each numbered section is a separate bounded portion of the book.\n\n"
        + "\n\n".join(sections)
        + "\n\n# End Book Sections\n\n"
    )


def async_compiler_messages(
    regions: Sequence[MemoryRegion],
    section_number: int,
    pair_by_id: Mapping[str, EvidencePair],
) -> list[dict[str, str]]:
    if not 1 <= section_number <= len(regions):
        raise ValueError(f"invalid section number: {section_number}")
    suffix = f"""# Task
Read only Book Section {section_number} above and write a shorter factual account that can be understood without the original passage. Other sections are not evidence for this account.

{STORY_NARRATIVE_COVERAGE} Write no more than 180 words.

Write only the short factual account, without a heading or JSON wrapper.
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
) -> str:
    return "\n\n".join(
        f"[Short Account {number}]\n{item.text}"
        for number, (item, _) in enumerate(ranked, start=1)
    )


def raw_packet(pairs: Sequence[EvidencePair]) -> str:
    return "\n\n".join(
        f"[Book Passage {number}]\n{pair.text}"
        for number, pair in enumerate(pairs, start=1)
    )


def sync_answer_messages(
    question: str,
    compiled: Sequence[tuple[RetrievalItem, float]],
    raw: Sequence[EvidencePair],
) -> list[dict[str, str]]:
    evidence = "\n\n".join(
        value
        for value in (compiled_packet(compiled), raw_packet(raw))
        if value
    ) or "No relevant passage was retrieved."
    return [
        {
            "role": "user",
            "content": f"""{ANSWER_INSTRUCTION}

RETRIEVED BOOK PASSAGES:
{evidence}

QUESTION:
{question}""",
        }
    ]


def async_answer_messages(
    question: str,
    new_regions: Sequence[MemoryRegion],
    compiled: Sequence[tuple[RetrievalItem, float]],
    raw: Sequence[EvidencePair],
    pair_by_id: Mapping[str, EvidencePair],
) -> list[dict[str, str]]:
    excluded = {value for region in new_regions for value in region.pair_ids}
    deduplicated, seen = [], set()
    for pair in raw:
        if pair.pair_id not in excluded and pair.pair_id not in seen:
            deduplicated.append(pair)
            seen.add(pair.pair_id)
    other = "\n\n".join(
        value
        for value in (compiled_packet(compiled), raw_packet(deduplicated))
        if value
    ) or "No other relevant passage was retrieved."
    suffix = f"""# Other Retrieved Book Passages
{other}

# Task
{ANSWER_INSTRUCTION}

QUESTION:
{question}"""
    return [
        {"role": "system", "content": SHARED_SYSTEM},
        {
            "role": "user",
            "content": shared_sections(new_regions, pair_by_id) + suffix,
        },
    ]
