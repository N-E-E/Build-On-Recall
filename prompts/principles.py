"""Shared, benchmark-independent memory-compilation principles.

The two frozen methods compose these clauses. Mode-specific files may add only
mechanism-required control instructions (for example, selecting one section
from a shared prefix), never question-category hints.
"""

from __future__ import annotations


FACT_TYPES = (
    "events, states, plans, preferences, relationships, opinions, objects, "
    "image details, names, dates, quantities, durations, and changes"
)
NO_UNSUPPORTED_FACTS = "- Do not guess or use outside knowledge."

EXHAUSTIVE_RULES = (
    f"- Extract every durable or potentially answerable fact: {FACT_TYPES}.",
    "- Do not discard a detail because it seems minor.",
    (
        "- Each memory must be self-contained and explicitly name the correct "
        "person; avoid pronouns whose referent is outside the sentence."
    ),
    (
        "- Preserve exact numbers, titles, colors, object types, locations, "
        "and named entities."
    ),
    (
        "- For relative time, state both the original relative expression and "
        "its evidence timestamp. Do not guess an absolute date when it is ambiguous."
    ),
    (
        "- Greetings and pure acknowledgements may be omitted, but their "
        "concrete information may not be omitted."
    ),
    "- Each memory must cite only the source pair IDs that directly entail it.",
    "- Prefer several precise memories over one broad summary.",
)

SOURCEWISE_RULES = (
    f"- Extract {FACT_TYPES}, including minor concrete details.",
    (
        "- Make each memory self-contained, explicitly name the correct person, "
        "and avoid unclear pronouns."
    ),
    (
        "- Preserve exact numbers, titles, colors, object types, locations, "
        "and named entities."
    ),
    (
        "- For relative time, preserve the original relative expression and "
        "its evidence_timestamp. The evidence timestamp is the dialogue time, "
        "not necessarily the event time; do not substitute it for the event "
        "time or guess an ambiguous date."
    ),
    (
        "- Greetings and pure acknowledgements may be omitted, but their "
        "concrete information may not be omitted."
    ),
    # ``{section_number}`` is resolved by the mechanism-specific renderer.
    (
        "- Cite only SOURCE IDs from Memory Section {section_number}, and only "
        "when they directly support the memory."
    ),
    (
        "- Write each memory as one concise factual sentence. Include only the "
        "detail and context needed to understand it."
    ),
    (
        "- Emit a fact only once. When every distinct detail has been covered, "
        "end the memories array immediately; never repeat or rephrase an earlier memory."
    ),
    NO_UNSUPPORTED_FACTS,
)

COMPACT_JSON = "- Return compact JSON only, with no prose outside the object."
ATOMIC_SCHEMA = (
    '{"memories":[{"text":"self-contained atomic memory",'
    '"source_pair_ids":["source pair id"]}]}'
)

# Shared factuality/coverage policy for benchmarks whose natural compiled
# retrieval unit is one regional event narrative rather than atomic facts.
EVENT_NARRATIVE_RULES_ZH = (
    "- 保留有明确依据的人物、时间、地点、行为、计划、结果、数量、偏好和状态变化。",
    "- 区分已经发生的事、他人所说的事和尚未完成的计划。",
    "- 不要因为一次行为就推断长期习惯，不添加常识或猜测。",
    "- 删除纯重复和无信息的措辞，但不要因为细节看似不重要就将其省略。",
)

# The reference sync LifeBench prompt used these two synonymous phrasings.
# Keeping them here (rather than duplicating a full benchmark prompt) preserves
# its result-producing instruction text.
EVENT_DETAILS_SYNC_ZH = (
    "- 保留有明确依据的人物、时间、地点、行为、计划、结果、数量、偏好表达和状态变化。"
)
EVENT_STATUS_SYNC_ZH = "- 区分已经发生的事、他人所说的事以及尚未完成的计划。"

CONVERSATION_MEMORY_COVERAGE = (
    "Record what the user said, did, preferred, planned, experienced, or "
    "changed, and what the assistant stated, suggested, calculated, or "
    "promised. Preserve exact names, numbers, dates, durations, lists, and "
    "ordering. State who each memory is about and include the session date in "
    "the sentence. Keep previous and updated information distinct. Do not "
    "guess, answer a future question, or use outside knowledge."
)
CONVERSATION_MEMORY_BUDGET = (
    "Return at most 8 memories. Each memory must be at most 35 words and cite "
    "only the SOURCE IDs that directly support it. Combine closely related "
    "details rather than splitting a list of tips into separate memories."
)

ORDERED_FACT_MEMORY_RULES = (
    "- Preserve exact names, relations, values, qualifiers, and fact serial numbers.",
    "- Each output item must be self-contained and atomic.",
    (
        "- If this page contains incompatible statements about the "
        "same subject and relation, keep only the statement with the largest "
        "fact serial. Otherwise keep every distinct fact."
    ),
    "- Do not merge unrelated facts, guess missing links, or use outside knowledge.",
    "- Cite only the SOURCE IDs that directly support each item.",
)

STORY_NARRATIVE_COVERAGE = (
    "Preserve concrete people, actions, dialogue claims, observations, "
    "objects, locations, event order, causes, outcomes, relationships, and "
    "uncertainty. Distinguish what a character says or believes from what the "
    "passage establishes. Do not guess, draw a new conclusion, use outside "
    "knowledge, or anticipate a future question."
)


def bullet_block(*groups: tuple[str, ...] | list[str]) -> str:
    return "\n".join(item for group in groups for item in group)
