"""LoCoMo input adapter used by the formal experiment runner."""

from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path
from typing import Any

from core.io import read_json, read_jsonl
from core.schema import EvidencePair, MemoryRegion


TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_\-']*")


def token_count(text: str) -> int:
    return max(1, len(TOKEN_RE.findall(text or "")))


def parse_timestamp(value: str) -> datetime | None:
    normalized = re.sub(
        r"\b(am|pm)\b", lambda match: match.group(1).upper(), value or "", flags=re.I
    )
    for fmt in ("%I:%M %p on %d %B, %Y", "%I:%M %p on %d %b, %Y"):
        try:
            return datetime.strptime(normalized, fmt)
        except ValueError:
            pass
    return None


def session_keys(conversation: dict[str, Any]) -> list[str]:
    return sorted(
        (
            key
            for key, value in conversation.items()
            if re.fullmatch(r"session_\d+", key) and isinstance(value, list)
        ),
        key=lambda key: int(key.split("_")[-1]),
    )


def turn_text(turn: dict[str, Any]) -> str:
    text = str(turn.get("text") or "")
    if turn.get("blip_caption"):
        text += f" (image description: {turn['blip_caption']})"
    return text


def build_pairs(sample: dict[str, Any]) -> list[EvidencePair]:
    pairs = []
    for session_order, session_id in enumerate(
        session_keys(sample["conversation"]), start=1
    ):
        turns = sample["conversation"][session_id]
        timestamp = str(
            sample["conversation"].get(f"{session_id}_date_time") or ""
        )
        for pair_index, start in enumerate(range(0, len(turns), 2)):
            values = turns[start : start + 2]
            text = "\n".join(
                f"{turn.get('dia_id', '')} {turn.get('speaker', 'Unknown')}: "
                f"{turn_text(turn)}".strip()
                for turn in values
            )
            pairs.append(
                EvidencePair(
                    pair_id=(
                        f"{sample['sample_id']}:{session_id}:pair{pair_index:03d}"
                    ),
                    conversation_id=str(sample["sample_id"]),
                    session_id=session_id,
                    session_order=session_order,
                    pair_index=pair_index,
                    turn_start=str(values[0].get("dia_id") or ""),
                    turn_end=str(values[-1].get("dia_id") or ""),
                    timestamp_text=timestamp,
                    timestamp_dt=parse_timestamp(timestamp),
                    speaker_names=sorted(
                        {str(turn.get("speaker") or "Unknown") for turn in values}
                    ),
                    text=text,
                    token_count=token_count(text),
                    source_span={
                        "dia_ids": [turn.get("dia_id") for turn in values],
                        "turn_count": len(values),
                    },
                )
            )
    return pairs


def load_inputs(
    *,
    data_path: str | Path,
    sample_index: int,
    trace_path: str | Path,
    regions_path: str | Path,
    categories: set[str],
    limit_qa: int,
) -> tuple[
    dict[str, Any],
    dict[str, EvidencePair],
    list[MemoryRegion],
    list[dict[str, Any]],
]:
    sample = read_json(data_path)[sample_index]
    pairs = build_pairs(sample)
    pair_by_id = {pair.pair_id: pair for pair in pairs}
    payload = read_json(regions_path)
    regions = [MemoryRegion(**value) for value in payload["regions"]]
    rows = [
        row
        for row in read_jsonl(trace_path)
        if str(row.get("category")) in categories
    ]
    if limit_qa:
        rows = rows[:limit_qa]
    return sample, pair_by_id, regions, rows
