from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any


@dataclass
class EvidencePair:
    pair_id: str
    conversation_id: str
    session_id: str
    session_order: int
    pair_index: int
    turn_start: str
    turn_end: str
    timestamp_text: str
    timestamp_dt: datetime | None
    speaker_names: list[str]
    text: str
    token_count: int
    source_span: dict[str, Any]
    keyphrases: list[str] = field(default_factory=list)
    anchors: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class MemoryRegion:
    region_id: str
    region_version: str
    region_hash: str
    conversation_id: str
    session_id: str
    region_index: int
    pair_ids: list[str]
    timestamp_text: str
    builder_name: str
    builder_config: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RetrievalItem:
    text: str
    source_pair_ids: list[str]

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "RetrievalItem":
        return cls(
            text=str(value.get("text") or "").strip(),
            source_pair_ids=[str(item) for item in value.get("source_pair_ids", [])],
        )


@dataclass
class CompiledView:
    region_id: str
    region_version: str
    region_hash: str
    compiler_name: str
    compiler_version: str
    answer_text: str
    retrieval_items: list[RetrievalItem]
    source_pair_ids: list[str]
    compile_usage: dict[str, int] = field(default_factory=dict)
    compile_latency_sec: float = 0.0
    raw_response: str = ""
    parse_status: str = "ok"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "CompiledView":
        return cls(
            region_id=str(value["region_id"]),
            region_version=str(value["region_version"]),
            region_hash=str(value["region_hash"]),
            compiler_name=str(value["compiler_name"]),
            compiler_version=str(value["compiler_version"]),
            answer_text=str(value.get("answer_text") or "").strip(),
            retrieval_items=[
                RetrievalItem.from_dict(item)
                for item in value.get("retrieval_items", [])
            ],
            source_pair_ids=[str(item) for item in value.get("source_pair_ids", [])],
            compile_usage={
                str(key): int(number)
                for key, number in value.get("compile_usage", {}).items()
                if isinstance(number, (int, float))
            },
            compile_latency_sec=float(value.get("compile_latency_sec", 0.0)),
            raw_response=str(value.get("raw_response") or ""),
            parse_status=str(value.get("parse_status") or "ok"),
        )
