from __future__ import annotations

from typing import Mapping, Sequence

from core.schema import EvidencePair, MemoryRegion
from .principles import (
    ATOMIC_SCHEMA,
    SOURCEWISE_RULES,
)


COMMON_SYSTEM = (
    "You are a careful personal memory assistant. The user message contains "
    "memory first and one task last. Use only the memory, preserve stated "
    "details, and follow the final task."
)


def source_block(pair: EvidencePair) -> str:
    return (
        f"[SOURCE {pair.pair_id}]\n"
        f"evidence_timestamp: {pair.timestamp_text}\n"
        f"speakers: {', '.join(pair.speaker_names) or 'unknown'}\n"
        f"{pair.text}\n"
        "[/SOURCE]"
    )


def shared_sections(
    regions: Sequence[MemoryRegion], pair_by_id: Mapping[str, EvidencePair]
) -> str:
    if not regions:
        return "# New Raw Memory Sections\nNone.\n\n# End New Raw Memory Sections\n\n"
    sections = []
    for number, region in enumerate(regions, start=1):
        sources = "\n\n".join(
            source_block(pair_by_id[pair_id]) for pair_id in region.pair_ids
        )
        sections.append(
            f"## Memory Section {number}\n"
            "The source records in this section are in chronological order.\n\n"
            f"{sources}\n\n"
            f"## End Memory Section {number}"
        )
    return (
        "# New Raw Memory Sections\n"
        "Each numbered section is a separate piece of memory.\n\n"
        + "\n\n".join(sections)
        + "\n\n# End New Raw Memory Sections\n\n"
    )


def build_compiler_messages(
    regions: Sequence[MemoryRegion],
    section_number: int,
    pair_by_id: Mapping[str, EvidencePair],
) -> list[dict[str, str]]:
    """Frozen async source-wise suffix after the exact shared raw prefix."""

    if section_number < 1 or section_number > len(regions):
        raise ValueError(f"invalid section number: {section_number}")
    rules = "\n".join(
        rule.format(section_number=section_number) for rule in SOURCEWISE_RULES
    )
    suffix = f"""# Task
Create a reusable memory view of only Memory Section {section_number} above. Other sections are not evidence for this view.

Work through every SOURCE record in Memory Section {section_number}, one at a time and in order. Preserve each distinct, potentially answerable detail as a precise memory. Keep details separate unless they describe the same event or state and combining them remains precise. Do not combine details merely because they mention the same person or topic. State each fact once.

Rules:
{rules}

Return compact JSON only in this form:
{ATOMIC_SCHEMA}
"""
    return [
        {"role": "system", "content": COMMON_SYSTEM},
        {"role": "user", "content": shared_sections(regions, pair_by_id) + suffix},
    ]
