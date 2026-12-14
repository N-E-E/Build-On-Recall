"""LifeBench-only input adaptation.

The method sees chronological phone-record text, record dates/order, and the
current question. It never sees gold answers, evidence annotations, QA
categories, event summaries, observations, or session summaries.
"""

from __future__ import annotations

import re
from pathlib import Path
from statistics import mean
from typing import Any, Sequence

import numpy as np

from core.io import read_json, write_json
from core.regions import DateBoundedContiguousRegionBuilder
from core.schema import EvidencePair, MemoryRegion


SESSION_KEY = re.compile(r"session_(\d+)$")


def session_keys(conversation: dict[str, Any]) -> list[str]:
    return sorted(
        (
            key
            for key, value in conversation.items()
            if SESSION_KEY.fullmatch(key) and isinstance(value, list)
        ),
        key=lambda key: int(SESSION_KEY.fullmatch(key).group(1)),
    )


def load_sample(path: str | Path, sample_index: int) -> dict[str, Any]:
    samples = read_json(path)
    if not 0 <= sample_index < len(samples):
        raise ValueError(f"sample index {sample_index} outside 0..{len(samples)-1}")
    return samples[sample_index]


def build_raw_units(
    sample: dict[str, Any], sample_index: int, tokenizer: Any
) -> tuple[list[EvidencePair], list[str], dict[str, Any]]:
    conversation = sample["conversation"]
    conversation_id = f"lifebench:sample_{sample_index:02d}:{sample['sample_id']}"
    units, index_texts, session_sizes = [], [], []
    for session_order, session_id in enumerate(session_keys(conversation)):
        turns = conversation[session_id]
        date = str(conversation.get(f"{session_id}_date_time") or "unknown date")
        session_sizes.append(len(turns))
        for turn_index, turn in enumerate(turns):
            artifact = " ".join(str(turn.get("text") or "").split())
            if not artifact:
                continue
            dia_id = str(turn.get("dia_id") or f"{session_id}_turn{turn_index}")
            speaker = str(
                turn.get("speaker") or sample.get("sample_id") or "user"
            )
            pair_id = f"lb{sample_index:02d}_u{len(units):05d}"
            text = f"[{date} | {dia_id}] {speaker}: {artifact}"
            units.append(
                EvidencePair(
                    pair_id=pair_id,
                    conversation_id=conversation_id,
                    session_id=session_id,
                    session_order=session_order,
                    pair_index=turn_index,
                    turn_start=dia_id,
                    turn_end=dia_id,
                    timestamp_text=date,
                    timestamp_dt=None,
                    speaker_names=[speaker],
                    text=text,
                    token_count=len(
                        tokenizer.encode(text, add_special_tokens=False)
                    ),
                    source_span={
                        "sample_id": sample["sample_id"],
                        "session_id": session_id,
                        "session_order": session_order,
                        "date": date,
                        "dia_id": dia_id,
                        "artifact_text": artifact,
                    },
                )
            )
            # IDs and repeated speaker prefixes are excluded from retrieval.
            index_texts.append(artifact)
    diagnostics = {
        "sample_id": sample["sample_id"],
        "session_count": len(session_sizes),
        "raw_unit_count": len(units),
        "raw_unit_avg_tokens": mean(unit.token_count for unit in units),
        "raw_unit_max_tokens": max(unit.token_count for unit in units),
        "raw_unit": "one textualized phone artifact",
    }
    return units, index_texts, diagnostics


def rank_ids(
    query_vectors: np.ndarray,
    unit_vectors: np.ndarray,
    units: Sequence[EvidencePair],
    *,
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
    write_json(target / "region_diagnostics.json", diagnostics)
    write_json(
        target / "retrieval.json",
        [
            {"query_position": index, "raw_ranked_unit_ids": list(values)}
            for index, values in enumerate(retrieval_ids)
        ],
    )


def load_prepared(
    root: str | Path,
) -> tuple[list[EvidencePair], list[MemoryRegion], list[dict[str, Any]], dict[str, Any]]:
    target = Path(root)
    units = [EvidencePair(**value) for value in read_json(target / "raw_units.json")]
    regions = [MemoryRegion(**value) for value in read_json(target / "regions.json")]
    retrieval = read_json(target / "retrieval.json")
    diagnostics = read_json(target / "region_diagnostics.json")
    return units, regions, retrieval, diagnostics


def prepare_regions(
    units: Sequence[EvidencePair],
    unit_vectors: np.ndarray,
    *,
    min_tokens: int,
    max_tokens: int,
    boundary_quantile: float,
) -> tuple[list[MemoryRegion], dict[str, Any]]:
    return DateBoundedContiguousRegionBuilder(
        min_tokens=min_tokens,
        max_tokens=max_tokens,
        boundary_quantile=boundary_quantile,
    ).build(units, unit_vectors)
