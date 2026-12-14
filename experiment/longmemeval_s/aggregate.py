#!/usr/bin/env python3
"""Aggregate the five LongMemEval-s* context runs for one method."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.io import read_json, write_json


def run(args: argparse.Namespace) -> None:
    root = Path(args.run_root)
    summaries = [
        read_json(root / f"context_{index:02d}" / "summary.json")
        for index in range(args.expected_contexts)
    ]
    qa_count = sum(value["qa_count"] for value in summaries)
    judged_count = sum(
        value["accuracy"]["deepseek_judged_count"] for value in summaries
    )
    correct = sum(
        value["accuracy"]["deepseek_accuracy"]
        * value["accuracy"]["deepseek_judged_count"]
        for value in summaries
        if value["accuracy"]["deepseek_accuracy"] is not None
    )
    reuse, answer, compilation, cost, statuses = (
        Counter(),
        Counter(),
        Counter(),
        Counter(),
        Counter(),
    )
    for value in summaries:
        reuse.update(
            {
                key: number
                for key, number in value["reuse"].items()
                if key != "region_touch_reuse_rate"
            }
        )
        answer.update(
            {
                key: number
                for key, number in value["answer"].items()
                if key != "avg_prompt_tokens"
            }
        )
        compilation.update(
            {
                key: number
                for key, number in value["compilation"].items()
                if key != "parse_status_counts"
            }
        )
        statuses.update(value["compilation"]["parse_status_counts"])
        cost.update(value["actual_token_cost"])
    output = {
        "run_root": str(root),
        "context_count": len(summaries),
        "qa_count": qa_count,
        "accuracy": {
            "deepseek_judged_count": judged_count,
            "deepseek_accuracy": correct / max(1, judged_count),
            **{
                metric: sum(
                    value["accuracy"][metric] * value["qa_count"]
                    for value in summaries
                )
                / max(1, qa_count)
                for metric in (
                    "exact_match",
                    "substring_exact_match",
                    "token_f1",
                )
            },
        },
        "reuse": {
            **dict(reuse),
            "region_touch_reuse_rate": (
                reuse["reused_region_touch_count"]
                / max(1, reuse["triggered_region_touch_count"])
            ),
        },
        "answer": {
            **dict(answer),
            "avg_prompt_tokens": answer["logical_prompt_tokens"]
            / max(1, qa_count),
        },
        "compilation": {
            **dict(compilation),
            "parse_status_counts": dict(statuses),
        },
        "actual_token_cost": dict(cost),
    }
    write_json(root / "aggregate_summary.json", output)
    print(json.dumps(output, ensure_ascii=False, indent=2))


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument("--run-root", required=True)
    value.add_argument("--expected-contexts", type=int, default=5)
    return value


if __name__ == "__main__":
    run(parser().parse_args())
