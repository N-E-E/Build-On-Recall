"""Public numbered-book-only DetectiveQA adaptation."""

from __future__ import annotations

import re
from pathlib import Path
from statistics import mean
from typing import Any, Sequence

import numpy as np

from core.io import read_json, write_json
from core.regions import SessionBoundedContiguousRegionBuilder
from core.schema import EvidencePair, MemoryRegion


TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_\-']*")
NUMBERED_PARAGRAPH = re.compile(
    r"(?ms)^\s*\[(\d+)\]\s*(.*?)(?=^\s*\[\d+\]\s*|\Z)"
)
CHAPTER_HEADING = re.compile(
    r"(?i)^\s*(?:chapter|part|book)\b|^\s*(?:prologue|epilogue)\s*$"
)


def token_count(text: str) -> int:
    return max(1, len(TOKEN_RE.findall(text or "")))


def load_rows(data_path: str | Path) -> list[dict[str, Any]]:
    import pyarrow.parquet as pq

    rows = [
        dict(row)
        for row in pq.read_table(data_path).to_pylist()
        if (row.get("metadata") or {}).get("source") == "detective_qa"
    ]
    if len(rows) != 10:
        raise ValueError(f"expected ten DetectiveQA rows, found {len(rows)}")
    return rows


def load_row(data_path: str | Path, context_index: int) -> dict[str, Any]:
    rows = load_rows(data_path)
    if not 0 <= context_index < len(rows):
        raise ValueError(f"context index outside 0..{len(rows)-1}")
    return rows[context_index]


def retrieval_question(question: str) -> str:
    marker, value = "Now Answer the Question:", str(question)
    if marker.lower() in value.lower():
        value = value[value.lower().rfind(marker.lower()) + len(marker) :]
    value = re.split(
        r"(?im)^\s*Output\s*:\s*$", value, maxsplit=1
    )[0]
    return " ".join(value.split())


def parse_paragraphs(context: str) -> list[dict[str, Any]]:
    matches = NUMBERED_PARAGRAPH.findall(str(context))
    if not matches:
        raise ValueError("DetectiveQA context has no numbered paragraphs")
    paragraphs, chapter_index = [], 0
    for serial_text, body in matches:
        body = body.strip()
        heading = bool(CHAPTER_HEADING.search(body))
        if heading:
            chapter_index += 1
        paragraphs.append(
            {
                "serial": int(serial_text),
                "text": f"[{int(serial_text)}] {body}",
                "chapter_index": chapter_index,
                "is_heading": heading,
            }
        )
    return paragraphs


def split_words(text: str, max_tokens: int) -> list[str]:
    if token_count(text) <= max_tokens:
        return [text.strip()]
    words = text.split()
    return [
        " ".join(words[start : start + max_tokens])
        for start in range(0, len(words), max_tokens)
    ]


def build_raw_units(
    context: str,
    context_index: int,
    *,
    target_tokens: int,
    max_tokens: int,
) -> tuple[list[EvidencePair], dict[str, Any]]:
    paragraphs = parse_paragraphs(context)
    atoms, split_count = [], 0
    for paragraph in paragraphs:
        pieces = split_words(paragraph["text"], max_tokens)
        split_count += int(len(pieces) > 1)
        atoms.extend(
            paragraph | {"text": piece, "piece_index": piece_index}
            for piece_index, piece in enumerate(pieces)
        )
    groups, current, current_tokens = [], [], 0
    for atom in atoms:
        size = token_count(atom["text"])
        if current and (
            atom["chapter_index"] != current[-1]["chapter_index"]
            or current_tokens + size > max_tokens
        ):
            groups.append(current)
            current, current_tokens = [], 0
        current.append(atom)
        current_tokens += size
        if current_tokens >= target_tokens:
            groups.append(current)
            current, current_tokens = [], 0
    if current:
        groups.append(current)

    conversation_id, units = f"detective_qa:context_{context_index:02d}", []
    for index, group in enumerate(groups):
        serials = [value["serial"] for value in group]
        text = "\n".join(value["text"] for value in group)
        units.append(
            EvidencePair(
                pair_id=f"dq{context_index:02d}_u{index:04d}",
                conversation_id=conversation_id,
                session_id=f"chapter_{group[0]['chapter_index']:03d}",
                session_order=group[0]["chapter_index"],
                pair_index=index,
                turn_start=str(min(serials)),
                turn_end=str(max(serials)),
                timestamp_text=f"book paragraphs {min(serials)}-{max(serials)}",
                timestamp_dt=None,
                speaker_names=[],
                text=text,
                token_count=token_count(text),
                source_span={
                    "paragraph_serials": serials,
                    "chapter_index": group[0]["chapter_index"],
                },
            )
        )
    return units, {
        "numbered_paragraph_count": len(paragraphs),
        "detected_chapter_count": max(
            value["chapter_index"] for value in paragraphs
        ),
        "split_oversized_paragraph_count": split_count,
        "raw_unit_count": len(units),
        "raw_unit_avg_tokens": mean(value.token_count for value in units),
        "raw_unit_max_tokens": max(value.token_count for value in units),
        "method_fields": ["public context", "current question"],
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
    retrieval_questions: Sequence[str],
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
    write_json(target / "retrieval_questions.json", list(retrieval_questions))
    write_json(target / "region_diagnostics.json", diagnostics)


def load_prepared(
    root: str | Path,
) -> tuple[
    list[EvidencePair],
    list[MemoryRegion],
    list[dict[str, Any]],
    list[str],
    dict[str, Any],
]:
    target = Path(root)
    return (
        [EvidencePair(**value) for value in read_json(target / "raw_units.json")],
        [MemoryRegion(**value) for value in read_json(target / "regions.json")],
        read_json(target / "retrieval.json"),
        read_json(target / "retrieval_questions.json"),
        read_json(target / "region_diagnostics.json"),
    )
