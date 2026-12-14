from __future__ import annotations

from collections import Counter
from typing import Sequence

import numpy as np

from .schema import RetrievalItem


class EmbeddingModel:
    def __init__(self, model_name: str, device: str, batch_size: int = 16) -> None:
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name, device=device)
        self.batch_size = batch_size

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 1), dtype=np.float32)
        return np.asarray(
            self.model.encode(
                list(texts),
                batch_size=self.batch_size,
                normalize_embeddings=True,
                show_progress_bar=False,
            ),
            dtype=np.float32,
        )


class DynamicCompiledIndex:
    """Append-only atomic-memory index with pre-encoded benchmark questions."""

    def __init__(self, encoder: EmbeddingModel, questions: Sequence[str]) -> None:
        self.encoder = encoder
        self.query_vectors = encoder.encode(questions)
        self.items: list[RetrievalItem] = []
        self.region_ids: list[str] = []
        self.vectors: list[np.ndarray] = []

    def add(self, region_id: str, items: Sequence[RetrievalItem]) -> None:
        vectors = self.encoder.encode([item.text for item in items])
        for item, vector in zip(items, vectors):
            self.items.append(item)
            self.region_ids.append(region_id)
            self.vectors.append(vector)

    def rank(
        self, query_position: int, *, top_k: int, max_per_source: int = 2
    ) -> list[tuple[RetrievalItem, float]]:
        if not self.vectors:
            return []
        matrix = np.asarray(self.vectors, dtype=np.float32)
        scores, order = matrix @ self.query_vectors[query_position], None
        order = np.argsort(-scores)
        result, source_counts, seen_text = [], Counter(), set()
        for index in order:
            item = self.items[int(index)]
            normalized = " ".join(item.text.lower().split())
            primary = item.source_pair_ids[0] if item.source_pair_ids else "unknown"
            if normalized in seen_text or source_counts[primary] >= max_per_source:
                continue
            seen_text.add(normalized)
            source_counts[primary] += 1
            result.append((item, float(scores[int(index)])))
            if len(result) >= top_k:
                break
        return result
