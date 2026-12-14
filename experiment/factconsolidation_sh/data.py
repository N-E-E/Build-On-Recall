"""Public ordered-fact-only adaptation for FactConsolidation-SH."""

from __future__ import annotations

import re
from pathlib import Path
from statistics import mean
from typing import Any, Sequence

import numpy as np

from core.io import read_json, write_json
from core.regions import FixedTokenPageRegionBuilder
from core.schema import EvidencePair, MemoryRegion
from prompts.factconsolidation import region_text


FACT_PATTERN = re.compile(
    r"(?m)^\s*(\d+)\.\s+(.*?)(?=\n\s*\d+\.\s+|\Z)", re.DOTALL
)


def load_row(data_path: str | Path, length: str) -> dict[str, Any]:
    import pyarrow.parquet as pq

    source = f"factconsolidation_sh_{length}"
    rows = [
        row
        for row in pq.read_table(data_path).to_pylist()
        if (row.get("metadata") or {}).get("source") == source
    ]
    if len(rows) != 1:
        raise ValueError(f"expected one row for {source}, found {len(rows)}")
    return dict(rows[0])


def parse_facts(
    context: str, source: str, tokenizer: Any
) -> tuple[list[EvidencePair], dict[str, Any]]:
    matches = FACT_PATTERN.findall(str(context))
    if not matches:
        raise ValueError("no numbered facts parsed")
    facts, serials = [], set()
    for index, (serial_text, raw_text) in enumerate(matches):
        serial = int(serial_text)
        if serial in serials:
            raise ValueError(f"duplicate fact serial {serial}")
        serials.add(serial)
        body = " ".join(raw_text.split())
        text = f"[{serial}] {body}"
        facts.append(
            EvidencePair(
                pair_id=f"fc_{serial:06d}",
                conversation_id=source,
                session_id="knowledge_pool",
                session_order=0,
                pair_index=index,
                turn_start=str(serial),
                turn_end=str(serial),
                timestamp_text=f"fact serial {serial}",
                timestamp_dt=None,
                speaker_names=[],
                text=text,
                token_count=len(
                    tokenizer.encode(text, add_special_tokens=False)
                ),
                source_span={"fact_serial": serial},
            )
        )
    if [fact.source_span["fact_serial"] for fact in facts] != sorted(serials):
        raise ValueError("facts are not ordered by increasing serial")
    return facts, {
        "fact_count": len(facts),
        "raw_unit": "one public numbered fact",
        "raw_fact_avg_tokens": mean(value.token_count for value in facts),
        "method_fields": ["context", "questions"],
        "forbidden_method_fields": [
            "answers before evaluation",
            "metadata.demo",
            "metadata.haystack_sessions",
            "metadata.keypoints",
            "metadata.previous_events",
            "metadata.qa_pair_ids",
            "metadata.question_dates",
            "metadata.question_ids",
            "metadata.question_types",
        ],
    }


def build_regions(
    facts: Sequence[EvidencePair], max_tokens: int
) -> tuple[list[MemoryRegion], dict[str, Any]]:
    regions, builder = FixedTokenPageRegionBuilder(
        max_tokens=max_tokens
    ).build(facts)
    pair_by_id = {value.pair_id: value for value in facts}
    sizes = [
        sum(pair_by_id[value].token_count for value in region.pair_ids)
        for region in regions
    ]
    return regions, {
        "region_count": len(regions),
        "region_avg_tokens": mean(sizes),
        "region_min_tokens": min(sizes),
        "region_max_tokens": max(sizes),
        "region_avg_facts": mean(len(value.pair_ids) for value in regions),
        "builder": builder,
    }


def rank_region_ids(
    query_vectors: np.ndarray,
    region_vectors: np.ndarray,
    regions: Sequence[MemoryRegion],
    top_k: int,
) -> list[list[str]]:
    scores = query_vectors @ region_vectors.T
    return [
        [regions[int(index)].region_id for index in np.argsort(-row)[:top_k]]
        for row in scores
    ]


def save_prepared(
    root: str | Path,
    *,
    facts: Sequence[EvidencePair],
    regions: Sequence[MemoryRegion],
    retrieval_ids: Sequence[Sequence[str]],
    diagnostics: dict[str, Any],
) -> None:
    from dataclasses import asdict

    target = Path(root)
    write_json(target / "raw_facts.json", [asdict(value) for value in facts])
    write_json(target / "regions.json", [asdict(value) for value in regions])
    write_json(
        target / "retrieval.json",
        [
            {"query_position": index, "raw_ranked_region_ids": list(values)}
            for index, values in enumerate(retrieval_ids)
        ],
    )
    write_json(target / "region_diagnostics.json", diagnostics)


def load_prepared(
    root: str | Path,
) -> tuple[list[EvidencePair], list[MemoryRegion], list[dict[str, Any]], dict[str, Any]]:
    target = Path(root)
    return (
        [EvidencePair(**value) for value in read_json(target / "raw_facts.json")],
        [MemoryRegion(**value) for value in read_json(target / "regions.json")],
        read_json(target / "retrieval.json"),
        read_json(target / "region_diagnostics.json"),
    )
