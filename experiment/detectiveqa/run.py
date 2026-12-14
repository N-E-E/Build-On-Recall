#!/usr/bin/env python3
"""Run one paper JIT-memory method on one DetectiveQA book."""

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

from core.compiler import (
    AsyncSingleMemoryCompiler,
    SyncSingleMemoryCompiler,
)
from core.io import append_jsonl, read_jsonl, write_json
from core.judge import LLMJudge
from core.llm import CallResult, ChatClient
from core.regions import hit_regions, pair_to_region
from core.retrieval import DynamicCompiledIndex, EmbeddingModel
from core.schema import CompiledView, EvidencePair, MemoryRegion
from core.scoring import extract_choice, multi_reference_qa_metrics
from core.store import JsonCompiledViewStore
from experiment.detectiveqa.data import load_prepared, load_row
from prompts.detectiveqa import (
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


def compilation_record(
    region: MemoryRegion,
    view: CompiledView,
    call: CallResult | None,
) -> dict[str, Any]:
    return {
        "region_id": region.region_id,
        "parse_status": view.parse_status,
        "item_count": len(view.retrieval_items),
        "cache_reused": call is None,
        "call": call_record(call) if call else None,
    }


def run(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    if out_dir.exists() and any(out_dir.iterdir()) and not args.resume:
        raise FileExistsError(f"non-empty output directory: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    row = load_row(args.data, args.context_index)
    questions = [str(value) for value in row["questions"]]
    answer_rows = list(row["answers"])
    units, regions, retrieval, retrieval_questions, diagnostics = load_prepared(
        args.prepared_dir
    )
    if not (
        len(questions)
        == len(answer_rows)
        == len(retrieval)
        == len(retrieval_questions)
    ):
        raise ValueError("question, answer, and prepared counts differ")
    if args.limit_queries:
        questions = questions[: args.limit_queries]
        answer_rows = answer_rows[: args.limit_queries]
        retrieval = retrieval[: args.limit_queries]
        retrieval_questions = retrieval_questions[: args.limit_queries]
    pair_by_id = {value.pair_id: value for value in units}
    region_by_id = {value.region_id: value for value in regions}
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
        "activation": f"raw passage top-{args.trigger_top_k}",
        "answer_retrieval": (
            f"compiled account top-{args.compiled_top_k} + "
            f"raw passage top-{args.raw_top_k}"
        ),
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
        "primary_metric": "native parsed A-D choice accuracy",
        "answer_evaluation": (
            "native parsed choice plus one frozen DeepSeek judge prompt "
            "for every question"
        ),
        "evaluation_metadata_used": [],
        "method_fields": diagnostics["method_fields"],
        "forbidden_method_fields": diagnostics["forbidden_method_fields"],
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
    compiler = (
        SyncSingleMemoryCompiler(
            compiler_client,
            sync_compiler_messages,
            name="detective_narrative_sync",
            version="paper_v1",
            max_tokens=args.compiler_max_tokens,
            json_key="episode",
        )
        if args.method == "sync"
        else AsyncSingleMemoryCompiler(
            compiler_client,
            async_compiler_messages,
            name="detective_narrative_async",
            version="paper_v1",
            max_tokens=args.compiler_max_tokens,
        )
    )
    encoder = EmbeddingModel(
        args.embedder, args.embedding_device, args.embedding_batch_size
    )
    index = DynamicCompiledIndex(encoder, retrieval_questions)
    store = JsonCompiledViewStore(out_dir / "compiled_cache")
    judge = (
        LLMJudge(
            ChatClient(
                base_url=args.judge_base_url,
                api_key=args.judge_api_key,
                model=args.judge_model,
            )
        )
        if args.judge
        else None
    )

    active: set[str] = set()
    active_views: dict[str, CompiledView] = {}
    results = []
    for position, trace in enumerate(
        tqdm(
            retrieval,
            desc=f"detectiveqa {args.method} book {args.context_index:02d}",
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
        gold_choices = {
            value
            for answer in answers
            if (value := extract_choice(answer)) is not None
        }
        ranked_ids = list(trace["raw_ranked_unit_ids"])[
            : args.trigger_top_k
        ]
        touched = hit_regions(ranked_ids, region_by_pair)
        new_regions = [
            value for value in touched if value.region_id not in active
        ]
        if args.method == "async":
            new_regions.sort(key=lambda value: value.region_index)
        raw_pairs = [
            pair_by_id[value] for value in ranked_ids[: args.raw_top_k]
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
                    compilation_record(region, view, call)
                )
            ranked_compiled = index.rank(
                position, top_k=args.compiled_top_k
            )
            rendered_raw = raw_pairs
            answer = answer_client.call(
                sync_answer_messages(question, ranked_compiled, raw_pairs),
                max_tokens=args.answer_max_tokens,
                cache_salt=stable_salt(
                    args.run_id, args.context_index, "answer", position
                ),
            )
        else:
            ranked_compiled = index.rank(
                position, top_k=args.compiled_top_k
            )
            excluded = {
                pair_id
                for region in new_regions
                for pair_id in region.pair_ids
            }
            rendered_raw = [
                value for value in raw_pairs if value.pair_id not in excluded
            ]
            event_salt = stable_salt(
                args.run_id,
                args.context_index,
                position,
                *[value.region_hash for value in new_regions],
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
                record = compilation_record(region, view, call)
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

        predicted_choice = extract_choice(answer.text)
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
            "retrieval_question": retrieval_questions[position],
            "question": question,
            "gold_answers": answers,
            "gold_choices": sorted(gold_choices),
            "generated_answer": answer.text,
            "predicted_choice": predicted_choice,
            "choice_correct": predicted_choice in gold_choices,
            "metrics": multi_reference_qa_metrics(answer.text, answers),
            "judge": judged,
            "triggered_region_ids": [
                value.region_id for value in touched
            ],
            "new_region_ids": [
                value.region_id for value in new_regions
            ],
            "active_region_count": len(active),
            "selected_compiled_source_ids": [
                list(item.source_pair_ids)
                for item, _ in ranked_compiled
            ],
            "raw_grounding_pair_ids": [
                value.pair_id for value in rendered_raw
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
        value["computed_prefill_tokens"] for value in answer_calls
    )
    compile_prefill = sum(
        value["computed_prefill_tokens"] for value in compiler_calls
    )
    answer_completion = sum(
        value["completion_tokens"] for value in answer_calls
    )
    compile_completion = sum(
        value["completion_tokens"] for value in compiler_calls
    )
    return {
        "config": config,
        "qa_count": len(rows),
        "accuracy": {
            "choice_accuracy": mean(
                row["choice_correct"] for row in rows
            ),
            "answer_parse_rate": mean(
                row["predicted_choice"] is not None for row in rows
            ),
            "deepseek_judged_count": len(judged),
            "deepseek_accuracy": (
                mean(row["judge"]["correct"] for row in judged)
                if judged
                else None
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
                value["prompt_tokens"] for value in answer_calls
            ),
            "logical_prompt_tokens": sum(
                value["prompt_tokens"] for value in answer_calls
            ),
            "computed_prefill_tokens": answer_prefill,
            "completion_tokens": answer_completion,
            "latency_sec": sum(
                value["latency_sec"] for value in answer_calls
            ),
        },
        "compilation": {
            "call_count": len(compiler_calls),
            "cache_reused_count": sum(
                value["cache_reused"] for value in entries
            ),
            "parse_status_counts": dict(
                Counter(value["parse_status"] for value in entries)
            ),
            "logical_prompt_tokens": sum(
                value["prompt_tokens"] for value in compiler_calls
            ),
            "cached_tokens": sum(
                value["cached_tokens"] for value in compiler_calls
            ),
            "computed_prefill_tokens": compile_prefill,
            "completion_tokens": compile_completion,
            "latency_sec": sum(
                value["latency_sec"] for value in compiler_calls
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
    value.add_argument("--answer-max-tokens", type=int, default=512)
    value.add_argument("--compiler-max-tokens", type=int, default=320)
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
