"""FactConsolidation rendering over shared factual/provenance principles."""

from __future__ import annotations

from typing import Mapping, Sequence

from core.schema import EvidencePair, MemoryRegion, RetrievalItem
from .principles import ATOMIC_SCHEMA, ORDERED_FACT_MEMORY_RULES


SYNC_COMPILER_SYSTEM = (
    "You maintain a factual knowledge pool. Preserve exact source facts and "
    "their serial numbers. Never use outside knowledge."
)
SHARED_SYSTEM = (
    "You are a careful knowledge-pool assistant. The user message contains "
    "ordered source facts first and one task last. Use only those facts and "
    "follow the final task."
)
ANSWER_INSTRUCTION = (
    "Pretend you are a knowledge management system. Each fact in the knowledge "
    "pool has a serial number, and a fact with a larger serial number is newer. "
    "Solve conflicts by finding the applicable fact with the largest serial "
    "number. Answer the question only from this knowledge pool, rather than "
    "from real-world knowledge. Give only the very concise answer without any "
    "other words. If the pool is insufficient, say Unknown."
)


def source_block(pair: EvidencePair) -> str:
    return f"[SOURCE {pair.pair_id}] {pair.text}"


def region_text(
    region: MemoryRegion, pair_by_id: Mapping[str, EvidencePair]
) -> str:
    return "\n".join(pair_by_id[value].text for value in region.pair_ids)


def sync_compiler_messages(
    region: MemoryRegion, pair_by_id: Mapping[str, EvidencePair]
) -> list[dict[str, str]]:
    sources = "\n".join(
        source_block(pair_by_id[value]) for value in region.pair_ids
    )
    rules = "\n".join(ORDERED_FACT_MEMORY_RULES)
    user = f"""Read this ordered page of facts and produce a reusable list of current facts.

Rules:
- This task is independent of any future question.
{rules}

Return compact JSON only:
{{"memories":[{{"text":"[fact 12] self-contained fact","source_fact_ids":["fc_000012"]}}]}}

ORDERED FACT PAGE:
{sources}"""
    return [
        {"role": "system", "content": SYNC_COMPILER_SYSTEM},
        {"role": "user", "content": user},
    ]


def shared_sections(
    regions: Sequence[MemoryRegion],
    pair_by_id: Mapping[str, EvidencePair],
) -> str:
    if not regions:
        return "# New Ordered Fact Pages\nNone.\n\n# End Ordered Fact Pages\n\n"
    sections = []
    for number, region in enumerate(regions, start=1):
        sources = "\n".join(
            source_block(pair_by_id[value]) for value in region.pair_ids
        )
        sections.append(
            f"## Fact Page {number}\n"
            "The source facts in this page are ordered by increasing serial.\n\n"
            f"{sources}\n\n"
            f"## End Fact Page {number}"
        )
    return (
        "# New Ordered Fact Pages\n"
        "Each numbered page is a separate bounded portion of the fact pool.\n\n"
        + "\n\n".join(sections)
        + "\n\n# End Ordered Fact Pages\n\n"
    )


def async_compiler_messages(
    regions: Sequence[MemoryRegion],
    section_number: int,
    pair_by_id: Mapping[str, EvidencePair],
) -> list[dict[str, str]]:
    if not 1 <= section_number <= len(regions):
        raise ValueError(f"invalid page number: {section_number}")
    rules = "\n".join(ORDERED_FACT_MEMORY_RULES)
    suffix = f"""# Task
Produce a reusable list of current facts from only Fact Page {section_number} above. Other pages are not evidence for this output.

Process every SOURCE in Fact Page {section_number}, in serial order.

Rules:
{rules}
- Cite only SOURCE IDs from Fact Page {section_number}.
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
) -> str:
    return "\n\n".join(
        f"[Consolidated fact {number}]\n{item.text}"
        for number, (item, _) in enumerate(ranked, start=1)
    )


def raw_packet(
    regions: Sequence[MemoryRegion],
    pair_by_id: Mapping[str, EvidencePair],
) -> str:
    return "\n\n".join(
        f"[Raw fact page {number}]\n{region_text(region, pair_by_id)}"
        for number, region in enumerate(regions, start=1)
    )


def sync_answer_messages(
    question: str,
    compiled: Sequence[tuple[RetrievalItem, float]],
    raw: Sequence[MemoryRegion],
    pair_by_id: Mapping[str, EvidencePair],
) -> list[dict[str, str]]:
    evidence = "\n\n".join(
        value
        for value in (compiled_packet(compiled), raw_packet(raw, pair_by_id))
        if value
    ) or "No relevant fact was retrieved."
    return [
        {
            "role": "user",
            "content": f"""{ANSWER_INSTRUCTION}

RETRIEVED KNOWLEDGE POOL:
{evidence}

QUESTION: {question}
ANSWER:""",
        }
    ]


def async_answer_messages(
    question: str,
    new_regions: Sequence[MemoryRegion],
    compiled: Sequence[tuple[RetrievalItem, float]],
    raw: Sequence[MemoryRegion],
    pair_by_id: Mapping[str, EvidencePair],
) -> list[dict[str, str]]:
    excluded = {region.region_id for region in new_regions}
    deduplicated, seen = [], set()
    for region in raw:
        if region.region_id not in excluded and region.region_id not in seen:
            deduplicated.append(region)
            seen.add(region.region_id)
    other = "\n\n".join(
        value
        for value in (
            compiled_packet(compiled),
            raw_packet(deduplicated, pair_by_id),
        )
        if value
    ) or "No other relevant fact was retrieved."
    suffix = f"""# Other Retrieved Knowledge
{other}

# Task
{ANSWER_INSTRUCTION}

QUESTION: {question}
ANSWER:"""
    return [
        {"role": "system", "content": SHARED_SYSTEM},
        {
            "role": "user",
            "content": shared_sections(new_regions, pair_by_id) + suffix,
        },
    ]
