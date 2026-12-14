"""LoCoMo input rendering and answer-format adapter.

No question category or expected answer attribute is exposed to the model.
"""

from __future__ import annotations

from typing import Mapping, Sequence

from core.schema import EvidencePair, MemoryRegion, RetrievalItem
from .compiler_async import COMMON_SYSTEM, shared_sections


ANSWER_SYSTEM = (
    "You are a careful personal memory assistant. Answer using only the "
    "provided memory evidence."
)

ANSWER_RULES = """# Task
Answer the question using the personal memory evidence chains below.

# Rules
1. Each chain is ordered by dialogue time. Use the ordering to reason about updates, current status, and conflicts.
2. Relation types explain why evidence items were grouped. They are cheap hints, not guaranteed facts.
3. For relative time phrases such as "last year", "yesterday", or "next month", use the evidence_date/evidence_timestamp as the anchor.
4. If a newer evidence item clearly updates an older one, prefer the newer evidence for current/status questions.
5. If the evidence is insufficient, answer that the information is not available.
6. The answer should be less than 5-6 words.
7. Do not invent information outside the evidence.
"""


def compiled_packet(
    ranked: Sequence[tuple[RetrievalItem, float]],
    pair_by_id: Mapping[str, EvidencePair],
) -> str:
    chunks = []
    for number, (item, _) in enumerate(ranked, start=1):
        times = []
        for pair_id in item.source_pair_ids:
            pair = pair_by_id.get(pair_id)
            if pair is not None and pair.timestamp_text not in times:
                times.append(pair.timestamp_text)
        chunks.append(
            f"[Compiled Memory {number} | sources: "
            f"{', '.join(item.source_pair_ids)} | "
            f"time: {'; '.join(times) or 'unknown'}]\n{item.text}"
        )
    return "\n\n".join(chunks)


def raw_packet(pairs: Sequence[EvidencePair]) -> str:
    return "\n\n".join(
        f"[Raw Memory {number} | source: {pair.pair_id} | "
        f"time: {pair.timestamp_text}]\n{pair.text}"
        for number, pair in enumerate(pairs, start=1)
    )


def sync_answer_messages(
    question: str,
    ranked_compiled: Sequence[tuple[RetrievalItem, float]],
    raw_pairs: Sequence[EvidencePair],
    pair_by_id: Mapping[str, EvidencePair],
) -> list[dict[str, str]]:
    memory = "\n\n".join(
        value
        for value in (
            compiled_packet(ranked_compiled, pair_by_id),
            raw_packet(raw_pairs),
        )
        if value
    )
    user = (
        ANSWER_RULES
        + "\n# Memory Evidence Chains\n"
        + memory
        + f"\n\n# Question\n{question}\n\n# Answer\n"
    )
    return [
        {"role": "system", "content": ANSWER_SYSTEM},
        {"role": "user", "content": user},
    ]


def async_answer_messages(
    question: str,
    new_regions: Sequence[MemoryRegion],
    ranked_compiled: Sequence[tuple[RetrievalItem, float]],
    raw_pairs: Sequence[EvidencePair],
    pair_by_id: Mapping[str, EvidencePair],
) -> list[dict[str, str]]:
    excluded = {pair_id for region in new_regions for pair_id in region.pair_ids}
    deduplicated = []
    seen = set()
    for pair in raw_pairs:
        if pair.pair_id not in excluded and pair.pair_id not in seen:
            seen.add(pair.pair_id)
            deduplicated.append(pair)
    suffix = (
        "# Previously Compiled Memory\n"
        + (compiled_packet(ranked_compiled, pair_by_id) or "None.")
        + "\n\n# Additional Raw Evidence\n"
        + (raw_packet(deduplicated) or "None.")
        + "\n\n# Task\n"
        + "Answer the question using only the memory above.\n\n"
        + "- Use record order to resolve updates, current states, and conflicts.\n"
        + "- Interpret relative times using the source time as the anchor.\n"
        + "- If the memory is insufficient, say the information is unavailable.\n"
        + "- Answer in fewer than 5-6 words and do not invent information.\n\n"
        + f"# Question\n{question}\n\n# Answer\n"
    )
    return [
        {"role": "system", "content": COMMON_SYSTEM},
        {
            "role": "user",
            "content": shared_sections(new_regions, pair_by_id) + suffix,
        },
    ]
