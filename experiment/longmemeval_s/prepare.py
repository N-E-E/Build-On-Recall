#!/usr/bin/env python3
"""Prepare one LongMemEval-s* context without reading support metadata."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.io import read_json
from core.retrieval import EmbeddingModel
from core.schema import MemoryRegion
from experiment.longmemeval_s.data import (
    build_raw_units,
    load_row,
    prepare_regions,
    rank_ids,
    save_prepared,
)


def run(args: argparse.Namespace) -> None:
    target = Path(args.out_dir)
    required = (
        target / "raw_units.json",
        target / "regions.json",
        target / "retrieval.json",
        target / "region_diagnostics.json",
    )
    if all(path.exists() for path in required) and not args.force:
        print(f"Prepared input already exists; skipping: {target}")
        return
    row = load_row(args.data, args.source, args.context_index)
    units, raw_diagnostics = build_raw_units(
        str(row["context"]), args.source, args.context_index, args.raw_max_tokens
    )
    questions = [str(value) for value in row["questions"]]
    frozen_retrieval = (
        read_json(target / "retrieval.json")
        if (target / "retrieval.json").exists()
        else None
    )
    frozen_regions = (
        [
            MemoryRegion(**value)
            for value in read_json(target / "regions.json")
        ]
        if (target / "regions.json").exists()
        else None
    )
    vectors = None
    if frozen_regions is None or frozen_retrieval is None:
        encoder = EmbeddingModel(
            args.embedder, args.embedding_device, args.embedding_batch_size
        )
        vectors = encoder.encode(
            [unit.text for unit in units]
            + ([] if frozen_retrieval is not None else questions)
        )
    if frozen_regions is None:
        regions, builder = prepare_regions(
            units,
            vectors[: len(units)],
            min_tokens=args.region_min_tokens,
            max_tokens=args.region_max_tokens,
            boundary_quantile=args.boundary_quantile,
        )
    else:
        regions = frozen_regions
        builder = {
            **regions[0].builder_config,
            "name": regions[0].builder_name,
            "frozen_from_sync_reference": True,
        }
        allowed = {unit.pair_id for unit in units}
        membership = [pair_id for region in regions for pair_id in region.pair_ids]
        if len(membership) != len(set(membership)) or set(membership) != allowed:
            raise ValueError("frozen regions do not partition the raw units")
    if frozen_retrieval is None:
        retrieval_ids = rank_ids(
            vectors[len(units) :],
            vectors[: len(units)],
            units,
            args.trigger_top_k,
        )
    else:
        if len(frozen_retrieval) != len(questions):
            raise ValueError("frozen retrieval query count mismatch")
        allowed = {unit.pair_id for unit in units}
        retrieval_ids = [
            list(value["raw_ranked_unit_ids"])[: args.trigger_top_k]
            for value in frozen_retrieval
        ]
        if any(value not in allowed for ids in retrieval_ids for value in ids):
            raise ValueError("frozen retrieval contains unknown raw unit ID")
    diagnostics = raw_diagnostics | {
        "region_count": len(regions),
        "region_builder": builder,
        "retrieval_source": (
            "frozen sanitized raw top-k IDs"
            if frozen_retrieval is not None
            else "fresh BGE-M3 computation"
        ),
        "region_source": (
            "frozen sanitized reference sync partition"
            if frozen_regions is not None
            else "fresh BGE-M3 computation"
        ),
        "method_input": [
            "public flat context role/content",
            "session timestamp/order",
            "current question for embedding retrieval only",
        ],
        "forbidden_method_input": [
            "haystack_sessions",
            "has_answer",
            "keypoints",
            "previous_events",
            "question_types",
            "question_ids",
            "qa_pair_ids",
            "answers before evaluation",
        ],
    }
    save_prepared(
        target,
        units=units,
        regions=regions,
        retrieval_ids=retrieval_ids,
        diagnostics=diagnostics,
    )
    print(json.dumps(diagnostics, ensure_ascii=False, indent=2))


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument("--data", required=True)
    value.add_argument("--source", default="longmemeval_s*")
    value.add_argument("--context-index", type=int, required=True)
    value.add_argument("--out-dir", required=True)
    value.add_argument("--raw-max-tokens", type=int, default=512)
    value.add_argument("--region-min-tokens", type=int, default=600)
    value.add_argument("--region-max-tokens", type=int, default=1000)
    value.add_argument("--boundary-quantile", type=float, default=0.20)
    value.add_argument("--trigger-top-k", type=int, default=8)
    value.add_argument("--embedder", required=True)
    value.add_argument("--embedding-device", default="cuda:0")
    value.add_argument("--embedding-batch-size", type=int, default=4)
    value.add_argument("--force", action="store_true")
    return value


if __name__ == "__main__":
    run(parser().parse_args())
