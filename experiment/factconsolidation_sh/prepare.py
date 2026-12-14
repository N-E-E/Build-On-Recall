#!/usr/bin/env python3
"""Prepare one FactConsolidation-SH length from public ordered facts only."""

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
from experiment.factconsolidation_sh.data import (
    build_regions,
    load_row,
    parse_facts,
    rank_region_ids,
    save_prepared,
)
from prompts.factconsolidation import region_text


def run(args: argparse.Namespace) -> None:
    target = Path(args.out_dir)
    required = (
        target / "raw_facts.json",
        target / "regions.json",
        target / "retrieval.json",
        target / "region_diagnostics.json",
    )
    if all(value.exists() for value in required) and not args.force:
        print(f"Prepared input already exists; skipping: {target}")
        return

    row = load_row(args.data, args.length)
    source = f"factconsolidation_sh_{args.length}"
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer_path, local_files_only=True
    )
    facts, raw_diagnostics = parse_facts(
        str(row["context"]), source, tokenizer
    )
    questions = [str(value) for value in row["questions"]]
    frozen_regions = (
        [
            MemoryRegion(**value)
            for value in read_json(target / "regions.json")
        ]
        if (target / "regions.json").exists()
        else None
    )
    frozen_retrieval = (
        read_json(target / "retrieval.json")
        if (target / "retrieval.json").exists()
        else None
    )
    if frozen_regions is None:
        regions, region_diagnostics = build_regions(
            facts, args.region_max_tokens
        )
    else:
        regions = frozen_regions
        allowed = {value.pair_id for value in facts}
        membership = [
            pair_id for region in regions for pair_id in region.pair_ids
        ]
        if len(membership) != len(set(membership)) or set(membership) != allowed:
            raise ValueError("frozen regions do not partition the numbered facts")
        sizes = [
            sum(
                next(
                    fact.token_count
                    for fact in facts
                    if fact.pair_id == pair_id
                )
                for pair_id in region.pair_ids
            )
            for region in regions
        ]
        region_diagnostics = {
            "region_count": len(regions),
            "region_avg_tokens": sum(sizes) / len(sizes),
            "region_min_tokens": min(sizes),
            "region_max_tokens": max(sizes),
            "region_avg_facts": sum(
                len(value.pair_ids) for value in regions
            )
            / len(regions),
            "builder": regions[0].builder_config,
            "region_source": "frozen historical SH partition",
        }

    if frozen_retrieval is None:
        pair_by_id = {value.pair_id: value for value in facts}
        encoder = EmbeddingModel(
            args.embedder, args.embedding_device, args.embedding_batch_size
        )
        vectors = encoder.encode(
            [region_text(value, pair_by_id) for value in regions] + questions
        )
        retrieval_ids = rank_region_ids(
            vectors[len(regions) :],
            vectors[: len(regions)],
            regions,
            args.trigger_top_k,
        )
        retrieval_source = "fresh BGE-M3 computation"
    else:
        if len(frozen_retrieval) != len(questions):
            raise ValueError("frozen retrieval query count mismatch")
        allowed = {value.region_id for value in regions}
        retrieval_ids = [
            list(value["raw_ranked_region_ids"])[: args.trigger_top_k]
            for value in frozen_retrieval
        ]
        if any(value not in allowed for row in retrieval_ids for value in row):
            raise ValueError("frozen retrieval contains unknown region ID")
        retrieval_source = "frozen sanitized BGE-M3 raw-page top-10"

    diagnostics = raw_diagnostics | region_diagnostics | {
        "length": args.length,
        "retrieval_source": retrieval_source,
        "compiler_query_visibility": False,
        "shared_sh_mh_memory_implementation": True,
    }
    save_prepared(
        target,
        facts=facts,
        regions=regions,
        retrieval_ids=retrieval_ids,
        diagnostics=diagnostics,
    )
    print(json.dumps(diagnostics, ensure_ascii=False, indent=2))


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument("--data", required=True)
    value.add_argument("--length", choices=("64k",), required=True)
    value.add_argument("--out-dir", required=True)
    value.add_argument("--tokenizer-path", required=True)
    value.add_argument("--region-max-tokens", type=int, default=256)
    value.add_argument("--trigger-top-k", type=int, default=10)
    value.add_argument("--embedder", required=True)
    value.add_argument("--embedding-device", default="cuda:0")
    value.add_argument("--embedding-batch-size", type=int, default=8)
    value.add_argument("--force", action="store_true")
    return value


if __name__ == "__main__":
    run(parser().parse_args())
