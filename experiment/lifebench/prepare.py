#!/usr/bin/env python3
"""Prepare query-independent regions and raw top-8 retrieval for one sample."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.retrieval import EmbeddingModel
from core.io import read_json
from experiment.lifebench.data import (
    build_raw_units,
    load_sample,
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
    sample = load_sample(args.data, args.sample_index)
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer_path, local_files_only=True
    )
    units, index_texts, raw_diagnostics = build_raw_units(
        sample, args.sample_index, tokenizer
    )
    questions = [str(value.get("question") or "") for value in sample.get("qa", [])]
    frozen_retrieval = (
        read_json(target / "retrieval.json")
        if (target / "retrieval.json").exists()
        else None
    )
    encoder = EmbeddingModel(
        args.embedder, args.embedding_device, args.embedding_batch_size
    )
    vectors = encoder.encode(
        index_texts if frozen_retrieval is not None else index_texts + questions
    )
    unit_vectors = vectors[: len(units)]
    regions, builder = prepare_regions(
        units,
        unit_vectors,
        min_tokens=args.region_min_tokens,
        max_tokens=args.region_max_tokens,
        boundary_quantile=args.boundary_quantile,
    )
    if frozen_retrieval is None:
        query_vectors = vectors[len(units) :]
        retrieval_ids = rank_ids(
            query_vectors, unit_vectors, units, top_k=args.trigger_top_k
        )
    else:
        if len(frozen_retrieval) != len(questions):
            raise ValueError("frozen retrieval query count does not match dataset")
        allowed = {unit.pair_id for unit in units}
        retrieval_ids = [
            list(value["raw_ranked_unit_ids"])[: args.trigger_top_k]
            for value in frozen_retrieval
        ]
        if any(pair_id not in allowed for row in retrieval_ids for pair_id in row):
            raise ValueError("frozen retrieval contains an unknown raw unit ID")
    diagnostics = raw_diagnostics | {
        "region_count": len(regions),
        "region_builder": builder,
        "method_input": [
            "chronological phone-record text",
            "record date/order",
            "current query for embedding retrieval only",
        ],
        "forbidden_method_input": [
            "answers",
            "evidence",
            "question category",
            "event_summary",
            "observation",
            "session_summary",
            "daily_event",
            "event_id",
        ],
        "retrieval_source": (
            "frozen sanitized raw top-k IDs"
            if frozen_retrieval is not None
            else "fresh BGE-M3 computation"
        ),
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
    value.add_argument("--sample-index", type=int, required=True)
    value.add_argument("--out-dir", required=True)
    value.add_argument("--tokenizer-path", required=True)
    value.add_argument("--embedder", required=True)
    value.add_argument("--embedding-device", default="cpu")
    value.add_argument("--embedding-batch-size", type=int, default=16)
    value.add_argument("--region-min-tokens", type=int, default=400)
    value.add_argument("--region-max-tokens", type=int, default=700)
    value.add_argument("--boundary-quantile", type=float, default=0.20)
    value.add_argument("--trigger-top-k", type=int, default=8)
    value.add_argument("--force", action="store_true")
    return value


if __name__ == "__main__":
    run(parser().parse_args())
