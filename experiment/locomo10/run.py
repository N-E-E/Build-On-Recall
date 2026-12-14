#!/usr/bin/env python3
"""Run one frozen JIT-memory method on one LoCoMo conversation."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path
from statistics import mean
from typing import Any, Sequence

from tqdm import tqdm


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.compiler import AsyncRegionCompiler, SyncRegionCompiler
from core.io import append_jsonl, read_jsonl, write_json
from core.judge import LLMJudge
from core.llm import CallResult, ChatClient
from core.regions import hit_regions, pair_to_region
from core.retrieval import DynamicCompiledIndex, EmbeddingModel
from core.schema import CompiledView, EvidencePair, MemoryRegion
from core.store import JsonCompiledViewStore
from prompts.compiler_async import (
    build_compiler_messages as build_async_compiler_messages,
)
from prompts.compiler_sync import build_messages as build_sync_compiler_messages
from prompts.locomo import async_answer_messages, sync_answer_messages
from experiment.locomo10.data import load_inputs


METHODS = ("sync", "async")


def stable_salt(*values: Any) -> str:
    return hashlib.sha256("|".join(map(str, values)).encode()).hexdigest()


def call_record(call: CallResult) -> dict[str, Any]:
    return {
        "usage": call.usage,
        "prompt_tokens": call.prompt_tokens,
        "completion_tokens": call.completion_tokens,
        "cached_tokens": call.cached_tokens,
        "computed_prefill_tokens": call.computed_prefill_tokens,
        "latency_sec": call.latency_sec,
        "ttft_sec": call.ttft_sec,
        "finish_reason": call.finish_reason,
        "metric_delta": call.metric_delta,
    }


def compile_sync(
    regions: Sequence[MemoryRegion],
    *,
    compiler: SyncRegionCompiler,
    pair_by_id: dict[str, EvidencePair],
    store: JsonCompiledViewStore,
    run_id: str,
) -> list[tuple[MemoryRegion, CompiledView, CallResult | None]]:
    result = []
    for region in regions:
        view = store.get(compiler.name, compiler.version, region)
        call = None
        if view is None:
            view, call = compiler.compile(
                region,
                pair_by_id,
                cache_salt=stable_salt(run_id, region.region_hash),
            )
            store.put(view)
        result.append((region, view, call))
    return result


def run(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    if out_dir.exists() and any(out_dir.iterdir()) and not args.resume:
        raise FileExistsError(f"non-empty output directory: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    sample, pair_by_id, regions, rows = load_inputs(
        data_path=args.data,
        sample_index=args.sample_index,
        trace_path=args.trace,
        regions_path=args.regions_manifest,
        categories=set(args.allow_categories),
        limit_qa=args.limit_qa,
    )
    region_by_pair = pair_to_region(regions)
    missing = {
        pair_id
        for row in rows
        for pair_id in row["top_pair_ids"][: args.trigger_top_k]
        if pair_id not in region_by_pair
    }
    if missing:
        raise ValueError(f"region manifest misses {len(missing)} retrieved pairs")

    public_args = {
        key: value
        for key, value in vars(args).items()
        if key not in {"api_key", "judge_api_key"}
    }
    config = {
        **public_args,
        "answer_api_key_configured": bool(args.api_key),
        "judge_api_key_configured": bool(args.judge_api_key),
        "answer_evaluation": "one unified LLM judge prompt per question",
        "sample_id": sample["sample_id"],
        "compiler_query_visibility": False,
        "raw_trigger_unit": f"pair top-{args.trigger_top_k}",
        "compiled_retrieval_unit": "atomic memory",
        "region_builder": {
            "name": "zero-LLM contiguous topic",
            "topic_threshold": 0.42,
            "max_pairs": 8,
            "max_tokens": 768,
        },
        "parse_policy": "deterministic recovery; auditable raw-pair fallback",
        "answer_prompt_style": "chain_short",
        "new_view_visibility": (
            "current_query_after_compile"
            if args.method == "sync"
            else "future_queries_only"
        ),
    }
    write_json(out_dir / "config.json", config)
    progress_path = out_dir / "progress.jsonl"
    done = (
        {int(row["qa_index"]): row for row in read_jsonl(progress_path)}
        if args.resume and progress_path.exists()
        else {}
    )

    answer_client = ChatClient(
        base_url=args.base_url,
        api_key=args.api_key,
        model=args.model,
        metrics=args.metrics,
    )
    compiler_client = ChatClient(
        base_url=args.base_url,
        api_key=args.api_key,
        model=args.model,
        metrics=args.metrics,
    )
    encoder = EmbeddingModel(
        args.embedder, args.embedding_device, args.embedding_batch_size
    )
    index = DynamicCompiledIndex(
        encoder, [str(row["question"]) for row in rows]
    )
    store = JsonCompiledViewStore(out_dir / "compiled_cache")
    judge = None
    if args.judge:
        judge = LLMJudge(
            ChatClient(
                base_url=args.judge_base_url,
                api_key=args.judge_api_key,
                model=args.judge_model,
                metrics=False,
            )
        )
    sync_compiler = SyncRegionCompiler(
        compiler_client,
        build_sync_compiler_messages,
        max_tokens=args.compiler_max_tokens,
    )
    async_compiler = AsyncRegionCompiler(
        compiler_client,
        build_async_compiler_messages,
        max_tokens=args.compiler_max_tokens,
    )
    active, active_views = set(), {}
    results = []

    # Resume reconstructs state from cached views in strict query order.
    for query_position, source in enumerate(tqdm(rows, desc=args.method)):
        qa_index = int(source["qa_index"])
        if qa_index in done:
            prior = done[qa_index]
            for entry in prior.get("compilations", []):
                region_id = str(entry["region_id"])
                region = next(value for value in regions if value.region_id == region_id)
                compiler = sync_compiler if args.method == "sync" else async_compiler
                view = store.get(
                    compiler.name,
                    compiler.version,
                    region,
                    cache_key=entry.get("cache_key"),
                )
                if view is None:
                    raise RuntimeError(
                        f"resume record exists but compiled view is missing: {region_id}"
                    )
                if region_id not in active:
                    index.add(region_id, view.retrieval_items)
                    active.add(region_id)
                    active_views[region_id] = view
            results.append(prior)
            continue
        touched = hit_regions(
            source["top_pair_ids"][: args.trigger_top_k], region_by_pair
        )
        new_regions = [
            region for region in touched if region.region_id not in active
        ]
        compilation_records = []

        if args.method == "sync":
            # Sync semantics: first-touch regions compile before answering
            # and are immediately searchable by the triggering query.
            for region, view, call in compile_sync(
                new_regions,
                compiler=sync_compiler,
                pair_by_id=pair_by_id,
                store=store,
                run_id=args.run_id,
            ):
                index.add(region.region_id, view.retrieval_items)
                active.add(region.region_id)
                active_views[region.region_id] = view
                compilation_records.append(
                    {
                        "region_id": region.region_id,
                        "parse_status": view.parse_status,
                        "item_count": len(view.retrieval_items),
                        "cache_reused": call is None,
                        "call": call_record(call) if call else None,
                    }
                )
            ranked = index.rank(query_position, top_k=args.compiled_top_k)
            raw_pairs = [
                pair_by_id[pair_id]
                for pair_id in source["top_pair_ids"][: args.raw_top_k]
            ]
            rendered_raw = raw_pairs
            messages = sync_answer_messages(
                str(source["question"]), ranked, raw_pairs, pair_by_id
            )
            answer = answer_client.call(
                messages,
                max_tokens=args.answer_max_tokens,
                cache_salt=stable_salt(args.run_id, "answer", qa_index),
            )
        else:
            # Frozen async semantics: answer first with all new raw
            # sections and historical compiled memory, then compile future views.
            ranked = index.rank(query_position, top_k=args.compiled_top_k)
            raw_pairs = [
                pair_by_id[pair_id]
                for pair_id in source["top_pair_ids"][: args.raw_top_k]
            ]
            excluded = {
                pair_id for region in new_regions for pair_id in region.pair_ids
            }
            rendered_raw, raw_seen = [], set()
            for pair in raw_pairs:
                if pair.pair_id not in excluded and pair.pair_id not in raw_seen:
                    raw_seen.add(pair.pair_id)
                    rendered_raw.append(pair)
            event_salt = stable_salt(
                args.run_id,
                qa_index,
                *[region.region_hash for region in new_regions],
            )
            messages = async_answer_messages(
                str(source["question"]),
                new_regions,
                ranked,
                raw_pairs,
                pair_by_id,
            )
            answer = answer_client.call(
                messages,
                max_tokens=args.answer_max_tokens,
                cache_salt=event_salt,
            )
            for section_number, region in enumerate(new_regions, start=1):
                cache_key = stable_salt(
                    "async-view",
                    region.region_hash,
                    *[value.region_hash for value in new_regions],
                )
                view = store.get(
                    async_compiler.name,
                    async_compiler.version,
                    region,
                    cache_key=cache_key,
                )
                call = None
                if view is None:
                    view, call = async_compiler.compile(
                        new_regions,
                        section_number,
                        pair_by_id,
                        cache_salt=event_salt,
                    )
                    store.put(view, cache_key=cache_key)
                index.add(region.region_id, view.retrieval_items)
                active.add(region.region_id)
                active_views[region.region_id] = view
                compilation_records.append(
                    {
                        "section_number": section_number,
                        "region_id": region.region_id,
                        "co_triggered_region_ids": [
                            value.region_id for value in new_regions
                        ],
                        "cache_key": cache_key,
                        "parse_status": view.parse_status,
                        "item_count": len(view.retrieval_items),
                        "cache_reused": call is None,
                        "call": call_record(call) if call else None,
                    }
                )

        judged = None
        if judge is not None:
            judgment = judge.judge(
                str(source["question"]),
                str(source.get("answer", "")),
                answer.text,
            )
            judged = {
                "correct": judgment.correct,
                "label": judgment.label,
                "raw": judgment.raw,
                "usage": judgment.usage,
                "latency_sec": judgment.latency_sec,
            }

        result = {
            "method": args.method,
            "sample_id": source["sample_id"],
            "query_position": query_position,
            "qa_index": qa_index,
            "question": source["question"],
            "gold_answer": source.get("answer", ""),
            "category": source.get("category"),
            "generated_answer": answer.text,
            "judge": judged,
            "triggered_region_ids": [region.region_id for region in touched],
            "new_region_ids": [region.region_id for region in new_regions],
            "active_region_count": len(active),
            "selected_compiled_source_ids": [
                list(item.source_pair_ids) for item, _ in ranked
            ],
            "raw_grounding_pair_ids": [pair.pair_id for pair in rendered_raw],
            "answer_call": call_record(answer),
            "compilations": compilation_records,
        }
        append_jsonl(progress_path, result)
        done[qa_index] = result
        results.append(result)

    write_json(
        out_dir / "compiled_manifest.json",
        {region_id: view.to_dict() for region_id, view in active_views.items()},
    )
    summary = summarize(results, config)
    write_json(out_dir / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def summarize(rows: list[dict[str, Any]], config: dict[str, Any]) -> dict[str, Any]:
    judged = [row for row in rows if row.get("judge") is not None]
    answer_calls = [row["answer_call"] for row in rows]
    compilation_entries = [
        entry for row in rows for entry in row["compilations"]
    ]
    compiler_calls = [
        entry["call"] for entry in compilation_entries if entry["call"] is not None
    ]
    touches = sum(len(row["triggered_region_ids"]) for row in rows)
    new = sum(len(row["new_region_ids"]) for row in rows)
    answer_prefill = sum(call["computed_prefill_tokens"] for call in answer_calls)
    compile_prefill = sum(call["computed_prefill_tokens"] for call in compiler_calls)
    completions = sum(call["completion_tokens"] for call in answer_calls + compiler_calls)
    return {
        "config": config,
        "qa_count": len(rows),
        "accuracy": {
            "deepseek_judged_count": len(judged),
            "deepseek_accuracy": (
                mean(row["judge"]["correct"] for row in judged)
                if judged
                else None
            ),
        },
        "reuse": {
            "queries_with_new_compilation": sum(
                bool(row["new_region_ids"]) for row in rows
            ),
            "queries_without_new_compilation": sum(
                not row["new_region_ids"] for row in rows
            ),
            "compiled_region_count": new,
            "triggered_region_touch_count": touches,
            "reused_region_touch_count": touches - new,
            "region_touch_reuse_rate": (touches - new) / max(1, touches),
        },
        "answer": {
            "avg_prompt_tokens": mean(
                call["prompt_tokens"] for call in answer_calls
            ),
            "logical_prompt_tokens": sum(
                call["prompt_tokens"] for call in answer_calls
            ),
            "computed_prefill_tokens": answer_prefill,
            "completion_tokens": sum(
                call["completion_tokens"] for call in answer_calls
            ),
            "latency_sec": sum(call["latency_sec"] for call in answer_calls),
        },
        "compilation": {
            "call_count": len(compiler_calls),
            "cache_reused_count": sum(
                entry["cache_reused"] for entry in compilation_entries
            ),
            "item_count": sum(
                entry["item_count"] for entry in compilation_entries
            ),
            "parse_status_counts": dict(
                Counter(entry["parse_status"] for entry in compilation_entries)
            ),
            "logical_prompt_tokens": sum(
                call["prompt_tokens"] for call in compiler_calls
            ),
            "cached_tokens": sum(call["cached_tokens"] for call in compiler_calls),
            "computed_prefill_tokens": compile_prefill,
            "completion_tokens": sum(
                call["completion_tokens"] for call in compiler_calls
            ),
            "latency_sec": sum(call["latency_sec"] for call in compiler_calls),
        },
        "actual_token_cost": {
            "computed_prefill_tokens": answer_prefill + compile_prefill,
            "completion_tokens": completions,
            "total": answer_prefill + compile_prefill + completions,
        },
    }


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument("--method", choices=METHODS, required=True)
    value.add_argument("--data", required=True)
    value.add_argument("--sample-index", type=int, required=True)
    value.add_argument("--trace", required=True)
    value.add_argument("--regions-manifest", required=True)
    value.add_argument("--out-dir", required=True)
    value.add_argument("--run-id", required=True)
    value.add_argument("--allow-categories", nargs="+", default=["1", "2", "3", "4"])
    value.add_argument("--limit-qa", type=int, default=0)
    value.add_argument("--trigger-top-k", type=int, default=8)
    value.add_argument("--compiled-top-k", type=int, default=8)
    value.add_argument("--raw-top-k", type=int, default=4)
    value.add_argument(
        "--base-url",
        default=os.getenv("VLLM_BASE_URL", "http://127.0.0.1:8000/v1"),
    )
    value.add_argument(
        "--api-key", default=os.getenv("VLLM_API_KEY", "vllm-api-key")
    )
    value.add_argument("--model", default=os.getenv("VLLM_MODEL", "qwen3-4b"))
    value.add_argument("--answer-max-tokens", type=int, default=128)
    value.add_argument("--compiler-max-tokens", type=int, default=2048)
    value.add_argument("--embedder", required=True)
    value.add_argument("--embedding-device", default="cpu")
    value.add_argument("--embedding-batch-size", type=int, default=16)
    value.add_argument("--metrics", action=argparse.BooleanOptionalAction, default=True)
    value.add_argument("--judge", action="store_true")
    value.add_argument(
        "--judge-base-url", default=os.getenv("JUDGE_BASE_URL", "")
    )
    value.add_argument(
        "--judge-api-key", default=os.getenv("JUDGE_API_KEY", "")
    )
    value.add_argument("--judge-model", default=os.getenv("JUDGE_MODEL", ""))
    value.add_argument("--resume", action="store_true")
    return value


if __name__ == "__main__":
    run(parser().parse_args())
