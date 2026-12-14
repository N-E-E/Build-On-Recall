from __future__ import annotations

from typing import Mapping, Sequence

from core.schema import EvidencePair, MemoryRegion
from .principles import (
    ATOMIC_SCHEMA,
    COMPACT_JSON,
    EXHAUSTIVE_RULES,
    bullet_block,
)


SYSTEM_PROMPT = (
    "You are a memory compiler. Convert a bounded dialogue region into a "
    "reusable, query-independent memory view. Preserve facts and provenance "
    "exactly. Never infer unstated facts."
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
        pair = pair_by_id[pair_id]
        lines.extend(
            [
                f"[SOURCE {pair_id}]",
                f"evidence_timestamp: {pair.timestamp_text}",
                f"speakers: {', '.join(pair.speaker_names)}",
                pair.text,
                "[/SOURCE]",
            ]
        )
    return "\n".join(lines)


def build_messages(
    region: MemoryRegion, pair_by_id: Mapping[str, EvidencePair]
) -> list[dict[str, str]]:
    rules = list(EXHAUSTIVE_RULES)
    # These two clauses preserve the exact frozen sync semantics.
    rules.insert(0, "The output is query-independent. Process every SOURCE block in order.")
    user = (
        "Compile the ordered dialogue block into exhaustive, reusable atomic memories.\n\n"
        + rules.pop(0)
        + "\n\nRules:\n"
        + "\n".join(rules)
        + "\n"
        + COMPACT_JSON
        + "\n\nReturn this schema:\n"
        + "{\n  \"memories\": [\n"
        + "    {\"text\": \"self-contained atomic memory\", "
        + "\"source_pair_ids\": [\"source pair id\"]}\n  ]\n}\n\n"
        + format_region(region, pair_by_id)
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]
