"""Zero-LLM contiguous semantic region construction."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from typing import Mapping, Sequence

import numpy as np

from .schema import EvidencePair, MemoryRegion


def _hash(value: object) -> str:
    encoded = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def regions_from_chunks(
    chunks: Sequence[Sequence[EvidencePair]],
    *,
    builder_name: str,
    builder_config: dict[str, object],
    global_index: bool = False,
) -> list[MemoryRegion]:
    counts, result = defaultdict(int), []
    for global_position, value in enumerate(chunks):
        chunk = list(value)
        if not chunk:
            continue
        if len({pair.session_id for pair in chunk}) != 1:
            raise ValueError("a region may not cross a session boundary")
        session_id = chunk[0].session_id
        index, pair_ids = (
            global_position if global_index else counts[session_id]
        ), [pair.pair_id for pair in chunk]
        counts[session_id] += 1
        fingerprint = {
            "builder": builder_name,
            "config": builder_config,
            "pair_ids": pair_ids,
            "pair_texts": [pair.text for pair in chunk],
        }
        region_hash = _hash(fingerprint)
        result.append(
            MemoryRegion(
                region_id=(
                    f"{chunk[0].conversation_id}:{session_id}:"
                    f"{builder_name}:r{index:03d}"
                ),
                region_version=region_hash[:16],
                region_hash=region_hash,
                conversation_id=chunk[0].conversation_id,
                session_id=session_id,
                region_index=index,
                pair_ids=pair_ids,
                timestamp_text=chunk[0].timestamp_text,
                builder_name=builder_name,
                builder_config=builder_config,
            )
        )
    return result


class ContiguousTopicRegionBuilder:
    """Frozen LoCoMo region rule, separated from feature extraction.

    Input pairs must already carry the zero-LLM keyphrases and anchors used by
    the score. This separation makes the builder reusable while allowing a
    dataset adapter to choose a suitable zero-LLM feature extractor.
    """

    name = "cheap_topic"

    def __init__(
        self,
        *,
        threshold: float = 0.42,
        max_pairs: int = 8,
        max_tokens: int = 768,
    ) -> None:
        self.threshold = threshold
        self.max_pairs = max_pairs
        self.max_tokens = max_tokens

    @staticmethod
    def score(
        pair: EvidencePair,
        current: Sequence[EvidencePair],
        embedding_similarity: float,
    ) -> float:
        current_keyphrases = {value for item in current for value in item.keyphrases}
        current_anchors = {value for item in current for value in item.anchors}
        keyphrases, anchors = set(pair.keyphrases), set(pair.anchors)
        kp_overlap = len(keyphrases & current_keyphrases) / max(
            1, len(keyphrases | current_keyphrases)
        )
        anchor_overlap = len(anchors & current_anchors) / max(
            1, len(anchors | current_anchors)
        )
        return (
            0.55 * embedding_similarity
            + 0.25 * kp_overlap
            + 0.20 * anchor_overlap
        )

    def build(
        self, pairs: Sequence[EvidencePair], embeddings: np.ndarray
    ) -> list[MemoryRegion]:
        chunks, current, indices = [], [], []
        for index, pair in enumerate(pairs):
            if current and pair.session_id != current[-1].session_id:
                chunks.append(current)
                current, indices = [], []
            merge = False
            if current:
                centroid = np.mean(embeddings[indices], axis=0)
                similarity = float(embeddings[index] @ centroid)
                merge = (
                    self.score(pair, current, similarity) >= self.threshold
                    and sum(item.token_count for item in current) + pair.token_count
                    <= self.max_tokens
                    and len(current) < self.max_pairs
                )
            if not current or merge:
                current.append(pair)
                indices.append(index)
            else:
                chunks.append(current)
                current, indices = [pair], [index]
        if current:
            chunks.append(current)
        config = {
            "topic_threshold": self.threshold,
            "max_pairs": self.max_pairs,
            "max_tokens": self.max_tokens,
        }
        return regions_from_chunks(
            chunks, builder_name=self.name, builder_config=config
        )


class DateBoundedContiguousRegionBuilder:
    """Zero-LLM contiguous regions for chronological dated records."""

    name = "date_contiguous_topic"

    def __init__(
        self,
        *,
        min_tokens: int = 400,
        max_tokens: int = 700,
        boundary_quantile: float = 0.20,
    ) -> None:
        self.min_tokens = min_tokens
        self.max_tokens = max_tokens
        self.boundary_quantile = boundary_quantile

    def build(
        self, pairs: Sequence[EvidencePair], embeddings: np.ndarray
    ) -> tuple[list[MemoryRegion], dict[str, object]]:
        similarities = [
            float(embeddings[index] @ embeddings[index + 1])
            for index in range(len(pairs) - 1)
            if pairs[index].session_id == pairs[index + 1].session_id
        ]
        threshold = (
            float(np.quantile(np.asarray(similarities), self.boundary_quantile))
            if similarities
            else -1.0
        )
        chunks, current, current_tokens = [], [], 0
        for index, pair in enumerate(pairs):
            if current:
                previous = pairs[index - 1]
                date_break = pair.session_id != previous.session_id
                token_break = current_tokens + pair.token_count > self.max_tokens
                semantic_break = (
                    current_tokens >= self.min_tokens
                    and not date_break
                    and float(embeddings[index - 1] @ embeddings[index])
                    <= threshold
                )
                if date_break or token_break or semantic_break:
                    chunks.append(current)
                    current, current_tokens = [], 0
            current.append(pair)
            current_tokens += pair.token_count
        if current:
            chunks.append(current)
        config = {
            "min_tokens": self.min_tokens,
            "max_tokens": self.max_tokens,
            "boundary_quantile": self.boundary_quantile,
            "resolved_similarity_threshold": threshold,
            "date_boundaries_mandatory": True,
            "uses_query": False,
            "uses_qa_metadata": False,
        }
        return (
            regions_from_chunks(
                chunks,
                builder_name=self.name,
                builder_config=config,
                global_index=True,
            ),
            config,
        )


class SessionBoundedContiguousRegionBuilder:
    """Zero-LLM contiguous regions that keep logical raw groups atomic."""

    name = "session_contiguous_topic"

    def __init__(
        self,
        *,
        min_tokens: int = 600,
        max_tokens: int = 1000,
        boundary_quantile: float = 0.20,
        atomic_group_field: str | None = None,
    ) -> None:
        self.min_tokens = min_tokens
        self.max_tokens = max_tokens
        self.boundary_quantile = boundary_quantile
        self.atomic_group_field = atomic_group_field

    def build(
        self, pairs: Sequence[EvidencePair], embeddings: np.ndarray
    ) -> tuple[list[MemoryRegion], dict[str, object]]:
        adjacent = [
            float(embeddings[index] @ embeddings[index + 1])
            for index in range(len(pairs) - 1)
            if pairs[index].session_id == pairs[index + 1].session_id
        ]
        threshold = (
            float(np.quantile(np.asarray(adjacent), self.boundary_quantile))
            if adjacent
            else -1.0
        )
        chunks, position = [], 0
        while position < len(pairs):
            session_id = pairs[position].session_id
            session_end = position
            while (
                session_end < len(pairs)
                and pairs[session_end].session_id == session_id
            ):
                session_end += 1
            blocks: list[list[int]] = []
            for index in range(position, session_end):
                group = (
                    pairs[index].source_span.get(self.atomic_group_field)
                    if self.atomic_group_field
                    else index
                )
                if (
                    blocks
                    and self.atomic_group_field
                    and pairs[blocks[-1][0]].source_span.get(
                        self.atomic_group_field
                    )
                    == group
                ):
                    blocks[-1].append(index)
                else:
                    blocks.append([index])
            current, current_tokens = [], 0
            for block in blocks:
                block_tokens = sum(pairs[index].token_count for index in block)
                if current:
                    similarity = float(
                        embeddings[current[-1]] @ embeddings[block[0]]
                    )
                    if (
                        current_tokens + block_tokens > self.max_tokens
                        or (
                            current_tokens >= self.min_tokens
                            and similarity <= threshold
                        )
                    ):
                        chunks.append([pairs[index] for index in current])
                        current, current_tokens = [], 0
                current.extend(block)
                current_tokens += block_tokens
            if current:
                chunks.append([pairs[index] for index in current])
            position = session_end
        config = {
            "min_tokens": self.min_tokens,
            "max_tokens": self.max_tokens,
            "boundary_quantile": self.boundary_quantile,
            "resolved_similarity_threshold": threshold,
            "session_boundaries_mandatory": True,
            "atomic_group_field": self.atomic_group_field,
            "uses_query": False,
            "uses_qa_metadata": False,
        }
        return (
            regions_from_chunks(
                chunks,
                builder_name=self.name,
                builder_config=config,
                global_index=True,
            ),
            config,
        )


class FixedTokenPageRegionBuilder:
    """Pack ordered atomic records into bounded contiguous pages."""

    name = "contiguous_fixed_token_pages"

    def __init__(self, *, max_tokens: int) -> None:
        self.max_tokens = max_tokens

    def build(
        self, pairs: Sequence[EvidencePair]
    ) -> tuple[list[MemoryRegion], dict[str, object]]:
        chunks, current, current_tokens = [], [], 0
        for pair in pairs:
            if current and current_tokens + pair.token_count > self.max_tokens:
                chunks.append(current)
                current, current_tokens = [], 0
            current.append(pair)
            current_tokens += pair.token_count
        if current:
            chunks.append(current)
        config = {
            "algorithm": self.name,
            "max_tokens": self.max_tokens,
            "atomic_record_boundary_preserved": True,
            "semantic_or_task_specific_boundary": False,
            "uses_query": False,
            "uses_qa_metadata": False,
        }
        regions = regions_from_chunks(
            chunks,
            builder_name=self.name,
            builder_config=config,
            global_index=True,
        )
        return regions, config


def pair_to_region(
    regions: Sequence[MemoryRegion],
) -> dict[str, MemoryRegion]:
    result = {}
    for region in regions:
        for pair_id in region.pair_ids:
            if pair_id in result:
                raise ValueError(f"pair belongs to multiple regions: {pair_id}")
            result[pair_id] = region
    return result


def hit_regions(
    ranked_pair_ids: Sequence[str], mapping: Mapping[str, MemoryRegion]
) -> list[MemoryRegion]:
    result, seen = [], set()
    for pair_id in ranked_pair_ids:
        region = mapping[pair_id]
        if region.region_id not in seen:
            seen.add(region.region_id)
            result.append(region)
    return result
