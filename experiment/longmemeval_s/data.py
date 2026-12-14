"""Public-flat-context-only LongMemEval-s* data adaptation."""

from __future__ import annotations

import ast
import re
from pathlib import Path
from statistics import mean
from typing import Any, Sequence

import numpy as np

from core.io import read_json, write_json
from core.regions import SessionBoundedContiguousRegionBuilder
from core.schema import EvidencePair, MemoryRegion


TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_\-']*")


def token_count(text: str) -> int:
    return max(1, len(TOKEN_RE.findall(text or "")))


def load_row(
    data_path: str | Path, source: str, context_index: int
) -> dict[str, Any]:
    import pyarrow.parquet as pq

    rows = [
        row
        for row in pq.read_table(data_path).to_pylist()
        if (row.get("metadata") or {}).get("source") == source
    ]
    if not 0 <= context_index < len(rows):
        raise ValueError(f"context index {context_index} outside 0..{len(rows)-1}")
    return dict(rows[context_index])


def parse_flat_sessions(context: str) -> list[tuple[str, list[dict[str, str]]]]:
    """Parse only public role/content records from the flat context."""

    value = ast.literal_eval(context)
    if not isinstance(value, list) or len(value) % 2:
        raise ValueError("context must be an alternating timestamp/session list")
    sessions = []
    for offset in range(0, len(value), 2):
        timestamp, raw_turns = value[offset], value[offset + 1]
        if not isinstance(timestamp, str) or not isinstance(raw_turns, list):
            raise ValueError(f"invalid session at offset {offset}")
        turns = []
        for raw in raw_turns:
            if not isinstance(raw, dict):
                raise ValueError(f"invalid turn at offset {offset}")
            role = str(raw.get("role") or "unknown").lower()
            content = str(raw.get("content") or "").strip()
            if content:
                # All non-role/content annotations are deliberately discarded.
                turns.append({"role": role, "content": content})
        if turns:
            sessions.append((timestamp.removeprefix("Chat Time:").strip(), turns))
    if not sessions:
        raise ValueError("no public sessions parsed")
    return sessions


def group_exchanges(turns: Sequence[dict[str, str]]) -> list[list[dict[str, str]]]:
    result, current = [], []
    for turn in turns:
        if turn["role"] == "user" and current:
            result.append(current)
            current = []
        current.append(dict(turn))
    if current:
        result.append(current)
    return result


def split_exchange(
    exchange: Sequence[dict[str, str]], max_tokens: int
) -> list[str]:
    payload_limit = max(32, max_tokens - 20)
    atoms = []
    for turn in exchange:
        role = turn["role"].capitalize()
        paragraphs = [
            value.strip()
            for value in re.split(r"\n\s*\n", turn["content"])
            if value.strip()
        ]
        for paragraph in paragraphs:
            words, size = paragraph.split(), max(1, payload_limit - 2)
            atoms.extend(
                f"{role}: {' '.join(words[start:start+size])}"
                for start in range(0, len(words), size)
            )
    chunks, current, current_tokens = [], [], 0
    for atom in atoms:
        size = token_count(atom)
        if current and current_tokens + size > payload_limit:
            chunks.append("\n\n".join(current))
            current, current_tokens = [], 0
        current.append(atom)
        current_tokens += size
    if current:
        chunks.append("\n\n".join(current))
    return chunks


def build_raw_units(
    context: str,
    source: str,
    context_index: int,
    max_tokens: int,
) -> tuple[list[EvidencePair], dict[str, Any]]:
    sessions = parse_flat_sessions(context)
    conversation_id, units, split_count = (
        f"{source}:context_{context_index:02d}",
        [],
        0,
    )
    for session_index, (timestamp, turns) in enumerate(sessions):
        for exchange_index, exchange in enumerate(group_exchanges(turns)):
            pieces = split_exchange(exchange, max_tokens)
            split_count += int(len(pieces) > 1)
            speakers = list(dict.fromkeys(turn["role"] for turn in exchange))
            for piece_index, piece in enumerate(pieces):
                pair_id = (
                    f"lm{context_index:02d}_s{session_index:03d}_"
                    f"e{exchange_index:02d}_p{piece_index:02d}"
                )
                text = (
                    f"[Session: {timestamp} | exchange {exchange_index} | "
                    f"part {piece_index}]\n{piece}"
                )
                units.append(
                    EvidencePair(
                        pair_id=pair_id,
                        conversation_id=conversation_id,
                        session_id=f"session_{session_index:03d}",
                        session_order=session_index,
                        pair_index=len(units),
                        turn_start=f"{exchange_index}:{piece_index}",
                        turn_end=f"{exchange_index}:{piece_index}",
                        timestamp_text=timestamp,
                        timestamp_dt=None,
                        speaker_names=speakers,
                        text=text,
                        token_count=token_count(text),
                        source_span={
                            "session_index": session_index,
                            "exchange_index": exchange_index,
                            "piece_index": piece_index,
                        },
                    )
                )
    return units, {
        "session_count": len(sessions),
        "raw_unit_count": len(units),
        "split_exchange_count": split_count,
        "raw_unit_avg_tokens": mean(unit.token_count for unit in units),
        "raw_unit_max_tokens": max(unit.token_count for unit in units),
        "parser": "flat_context role/content only",
    }


def prepare_regions(
    units: Sequence[EvidencePair],
    vectors: np.ndarray,
    *,
    min_tokens: int,
    max_tokens: int,
    boundary_quantile: float,
) -> tuple[list[MemoryRegion], dict[str, Any]]:
    return SessionBoundedContiguousRegionBuilder(
        min_tokens=min_tokens,
        max_tokens=max_tokens,
        boundary_quantile=boundary_quantile,
        atomic_group_field="exchange_index",
    ).build(units, vectors)


def rank_ids(
    query_vectors: np.ndarray,
    unit_vectors: np.ndarray,
    units: Sequence[EvidencePair],
    top_k: int,
) -> list[list[str]]:
    scores = query_vectors @ unit_vectors.T
    return [
        [units[int(index)].pair_id for index in np.argsort(-row)[:top_k]]
        for row in scores
    ]


def save_prepared(
    root: str | Path,
    *,
    units: Sequence[EvidencePair],
    regions: Sequence[MemoryRegion],
    retrieval_ids: Sequence[Sequence[str]],
    diagnostics: dict[str, Any],
) -> None:
    from dataclasses import asdict

    target = Path(root)
    write_json(target / "raw_units.json", [asdict(value) for value in units])
    write_json(target / "regions.json", [asdict(value) for value in regions])
    write_json(
        target / "retrieval.json",
        [
            {"query_position": index, "raw_ranked_unit_ids": list(values)}
            for index, values in enumerate(retrieval_ids)
        ],
    )
    write_json(target / "region_diagnostics.json", diagnostics)


def load_prepared(
    root: str | Path,
) -> tuple[list[EvidencePair], list[MemoryRegion], list[dict[str, Any]], dict[str, Any]]:
    target = Path(root)
    return (
        [EvidencePair(**value) for value in read_json(target / "raw_units.json")],
        [MemoryRegion(**value) for value in read_json(target / "regions.json")],
        read_json(target / "retrieval.json"),
        read_json(target / "region_diagnostics.json"),
    )
