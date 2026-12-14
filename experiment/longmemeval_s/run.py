#!/usr/bin/env python3
"""Run one paper JIT-memory method on one LongMemEval-s* context."""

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
from core.scoring import multi_reference_qa_metrics
from core.store import JsonCompiledViewStore
from experiment.longmemeval_s.data import load_prepared, load_row
from prompts.longmemeval import (
    async_answer_messages,
    sync_answer_messages,
    sync_compiler_messages,
    async_compiler_messages,
)


METHODS = ("sync", "async")


def stable_salt(*values: Any) -> str:
    return hashlib.sha256("|".join(map(str, values)).encode()).hexdigest()


def async_view_cache_key(
    region: MemoryRegion, shared_regions: Sequence[MemoryRegion]
) -> str:
    """Bind a split view to its target and exact ordered shared prefix."""
    if not any(value.region_id == region.region_id for value in shared_regions):
        raise ValueError(
            f"target region is absent from shared prefix: {region.region_id}"
        )
    return stable_salt(
        "async-view",
        region.region_hash,
        *[value.region_hash for value in shared_regions],
    )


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


def _compiler(
    method: str, client: ChatClient, max_tokens: int
) -> SyncRegionCompiler | AsyncRegionCompiler:
    if method == "sync":
        return SyncRegionCompiler(
            client, sync_compiler_messages, max_tokens=max_tokens
        )
    return AsyncRegionCompiler(
        client, async_compiler_messages, max_tokens=max_tokens
    )


def run(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    if out_dir.exists() and any(out_dir.iterdir()) and not args.resume:
        raise FileExistsError(f"non-empty output directory: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    row = load_row(args.data, args.source, args.context_index)
    questions = [str(value) for value in row["questions"]]
    answer_rows = list(row["answers"])
    units, regions, retrieval, diagnostics = load_prepared(args.prepared_dir)
    if not (len(questions) == len(answer_rows) == len(retrieval)):
        raise ValueError("question, answer, and retrieval counts differ")
    if args.limit_queries:
        questions = questions[: args.limit_queries]
        answer_rows = answer_rows[: args.limit_queries]
        retrieval = retrieval[: args.limit_queries]

    pair_by_id = {pair.pair_id: pair for pair in units}
    region_by_id = {region.region_id: region for region in regions}
    region_by_pair = pair_to_region(regions)
    public_args = {
        key: value
        for key, value in vars(args).items()
        if key not in {"api_key", "judge_api_key"}
    }
    config = {
        **public_args,
        "answer_api_key_configured": bool(args.api_key),
        "judge_api_key_configured": bool(args.judge_api_key),
        "compiler_query_visibility": False,
        "method_input": diagnostics["method_input"],
        "forbidden_method_input": diagnostics["forbidden_method_input"],
        "answer_evaluation": "one frozen DeepSeek judge prompt for every question",
        "evaluation_metadata_used": [],
        "new_view_visibility": (
            "current_query_after_compile"
            if args.method == "sync"
            else "future_queries_only"
        ),
        "compiled_view_cache_identity": (
            "compiler version + target region hash"
            if args.method == "sync"
            else (
                "compiler version + target region hash + ordered "
                "co-triggered shared-prefix region hashes"
            )
        ),
        "parse_policy": "deterministic recovery; auditable raw-pair fallback",
        "region_builder": diagnostics["region_builder"],
    }
    write_json(out_dir / "config.json", config)

    progress_path = out_dir / "progress.jsonl"
    done = (
        {
            int(value["query_position"]): value
            for value in read_jsonl(progress_path)
        }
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
    compiler = _compiler(
        args.method, compiler_client, args.compiler_max_tokens
    )
    encoder = EmbeddingModel(
        args.embedder, args.embedding_device, args.embedding_batch_size
    )
    index = DynamicCompiledIndex(encoder, questions)
    store = JsonCompiledViewStore(out_dir / "compiled_cache")
    judge = None
    if args.judge:
        judge = LLMJudge(
            ChatClient(
                base_url=args.judge_base_url,
                api_key=args.judge_api_key,
                model=args.judge_model,
            )
        )

    active: set[str] = set()
    active_views: dict[str, CompiledView] = {}
    results = []
    for position, trace in enumerate(
        tqdm(
            retrieval,
            desc=(
                f"longmemeval-s {args.method} "
                f"context {args.context_index:02d}"
            ),
        )
    ):
        if position in done:
            prior = done[position]
            for entry in prior.get("compilations", []):
                region = region_by_id[str(entry["region_id"])]
                view = store.get(
                    compiler.name,
                    compiler.version,
                    region,
                    cache_key=entry.get("cache_key"),
                )
                if view is None:
                    raise RuntimeError(
                        f"resume view missing: {region.region_id}"
                    )
                if region.region_id not in active:
                    index.add(region.region_id, view.retrieval_items)
                    active.add(region.region_id)
                    active_views[region.region_id] = view
            results.append(prior)
            continue

        question = questions[position]
        raw_answers = answer_rows[position]
        answers = (
            [str(value) for value in raw_answers]
            if isinstance(raw_answers, (list, tuple))
            else [str(raw_answers)]
        )
        ranked_ids = list(trace["raw_ranked_unit_ids"])[
            : args.trigger_top_k
        ]
        touched = hit_regions(ranked_ids, region_by_pair)
        new_regions = [
            region for region in touched if region.region_id not in active
        ]
        if args.method == "async":
            new_regions.sort(key=lambda region: region.region_index)
        raw_pairs = [
            pair_by_id[pair_id]
            for pair_id in ranked_ids[: args.raw_top_k]
        ]
        compilation_records = []

        if args.method == "sync":
            for region in new_regions:
                view = store.get(compiler.name, compiler.version, region)
                call = None
                if view is None:
                    view, call = compiler.compile(
                        region,
                        pair_by_id,
                        cache_salt=stable_salt(
                            args.run_id,
                            args.context_index,
                            region.region_hash,
                        ),
                    )
                    store.put(view)
                index.add(region.region_id, view.retrieval_items)
                active.add(region.region_id)
                active_views[region.region_id] = view
                compilation_records.append(
                    _compilation_record(region.region_id, view, call)
                )
            ranked_compiled = index.rank(
                position, top_k=args.compiled_top_k
            )
            rendered_raw = raw_pairs
            answer_messages = sync_answer_messages(
                question, ranked_compiled, raw_pairs, pair_by_id
            )
            answer = answer_client.call(
                answer_messages,
                max_tokens=args.answer_max_tokens,
                cache_salt=stable_salt(
                    args.run_id, args.context_index, "answer", position
                ),
            )
        else:
            # Only views compiled by earlier queries are visible to this answer.
            ranked_compiled = index.rank(
                position, top_k=args.compiled_top_k
            )
            excluded = {
                pair_id
                for region in new_regions
                for pair_id in region.pair_ids
            }
            rendered_raw, seen = [], set()
            for pair in raw_pairs:
                if pair.pair_id not in excluded and pair.pair_id not in seen:
                    rendered_raw.append(pair)
                    seen.add(pair.pair_id)
            event_salt = stable_salt(
                args.run_id,
                args.context_index,
                position,
                *[region.region_hash for region in new_regions],
            )
            answer = answer_client.call(
                async_answer_messages(
                    question,
                    new_regions,
                    ranked_compiled,
                    raw_pairs,
                    pair_by_id,
                ),
                max_tokens=args.answer_max_tokens,
                cache_salt=event_salt,
            )
            for section_number, region in enumerate(new_regions, start=1):
                cache_key = async_view_cache_key(region, new_regions)
                view = store.get(
                    compiler.name,
                    compiler.version,
                    region,
                    cache_key=cache_key,
                )
                call = None
                if view is None:
                    view, call = compiler.compile(
                        new_regions,
                        section_number,
                        pair_by_id,
                        cache_salt=event_salt,
                    )
                    store.put(view, cache_key=cache_key)
                index.add(region.region_id, view.retrieval_items)
                active.add(region.region_id)
                active_views[region.region_id] = view
                record = _compilation_record(region.region_id, view, call)
                record.update(
                    {
                        "cache_key": cache_key,
                        "section_number": section_number,
                        "co_triggered_region_ids": [
                            value.region_id for value in new_regions
                        ],
                    }
                )
                compilation_records.append(record)

        judged = None
        if judge is not None:
            judgment = judge.judge(
                question,
                json.dumps(answers, ensure_ascii=False),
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
            "context_index": args.context_index,
            "query_position": position,
            "question": question,
            "gold_answers": answers,
            "generated_answer": answer.text,
            "metrics": multi_reference_qa_metrics(answer.text, answers),
            "judge": judged,
            "triggered_region_ids": [
                region.region_id for region in touched
            ],
            "new_region_ids": [
                region.region_id for region in new_regions
            ],
            "active_region_count": len(active),
            "selected_compiled_source_ids": [
                list(item.source_pair_ids)
                for item, _ in ranked_compiled
            ],
            "raw_grounding_pair_ids": [
                pair.pair_id for pair in rendered_raw
            ],
            "answer_call": call_record(answer),
            "compilations": compilation_records,
        }
        append_jsonl(progress_path, result)
        results.append(result)

    write_json(
        out_dir / "compiled_manifest.json",
        {key: value.to_dict() for key, value in active_views.items()},
    )
    summary = summarize(results, config)
    write_json(out_dir / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def _compilation_record(
    region_id: str,
    view: CompiledView,
    call: CallResult | None,
) -> dict[str, Any]:
    return {
        "region_id": region_id,
        "parse_status": view.parse_status,
        "item_count": len(view.retrieval_items),
        "cache_reused": call is None,
        "call": call_record(call) if call else None,
    }


def summarize(
    rows: Sequence[dict[str, Any]], config: dict[str, Any]
) -> dict[str, Any]:
    judged = [row for row in rows if row.get("judge") is not None]
    answer_calls = [row["answer_call"] for row in rows]
    entries = [entry for row in rows for entry in row["compilations"]]
    compiler_calls = [
        entry["call"] for entry in entries if entry["call"] is not None
    ]
    touches = sum(len(row["triggered_region_ids"]) for row in rows)
    new = sum(len(row["new_region_ids"]) for row in rows)
    answer_prefill = sum(
        call["computed_prefill_tokens"] for call in answer_calls
    )
    compile_prefill = sum(
        call["computed_prefill_tokens"] for call in compiler_calls
    )
    answer_completion = sum(
        call["completion_tokens"] for call in answer_calls
    )
    compile_completion = sum(
        call["completion_tokens"] for call in compiler_calls
    )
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
            "exact_match": mean(
                row["metrics"]["exact_match"] for row in rows
            ),
            "substring_exact_match": mean(
                row["metrics"]["substring_exact_match"] for row in rows
            ),
            "token_f1": mean(
                row["metrics"]["token_f1"] for row in rows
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
            "completion_tokens": answer_completion,
            "latency_sec": sum(
                call["latency_sec"] for call in answer_calls
            ),
        },
        "compilation": {
            "call_count": len(compiler_calls),
            "cache_reused_count": sum(
                entry["cache_reused"] for entry in entries
            ),
            "parse_status_counts": dict(
                Counter(entry["parse_status"] for entry in entries)
            ),
            "logical_prompt_tokens": sum(
                call["prompt_tokens"] for call in compiler_calls
            ),
            "cached_tokens": sum(
                call["cached_tokens"] for call in compiler_calls
            ),
            "computed_prefill_tokens": compile_prefill,
            "completion_tokens": compile_completion,
            "latency_sec": sum(
                call["latency_sec"] for call in compiler_calls
            ),
        },
        "actual_token_cost": {
            "computed_prefill_tokens": answer_prefill + compile_prefill,
            "completion_tokens": answer_completion + compile_completion,
            "total": (
                answer_prefill
                + compile_prefill
                + answer_completion
                + compile_completion
            ),
        },
    }


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument("--method", choices=METHODS, required=True)
    value.add_argument("--data", required=True)
    value.add_argument("--source", default="longmemeval_s*")
    value.add_argument("--context-index", type=int, required=True)
    value.add_argument("--prepared-dir", required=True)
    value.add_argument("--out-dir", required=True)
    value.add_argument("--run-id", required=True)
    value.add_argument("--limit-queries", type=int, default=0)
    value.add_argument("--trigger-top-k", type=int, default=8)
    value.add_argument("--compiled-top-k", type=int, default=4)
    value.add_argument("--raw-top-k", type=int, default=2)
    value.add_argument(
        "--base-url",
        default=os.getenv("VLLM_BASE_URL", "http://127.0.0.1:8000/v1"),
    )
    value.add_argument(
        "--api-key", default=os.getenv("VLLM_API_KEY", "vllm-api-key")
    )
    value.add_argument("--model", default=os.getenv("VLLM_MODEL", "qwen3-4b"))
    value.add_argument("--answer-max-tokens", type=int, default=128)
    value.add_argument("--compiler-max-tokens", type=int, default=1024)
    value.add_argument("--embedder", required=True)
    value.add_argument("--embedding-device", default="cpu")
    value.add_argument("--embedding-batch-size", type=int, default=16)
    value.add_argument(
        "--metrics", action=argparse.BooleanOptionalAction, default=True
    )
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
