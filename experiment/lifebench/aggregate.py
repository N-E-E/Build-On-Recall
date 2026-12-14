#!/usr/bin/env python3
"""Aggregate ten LifeBench user-sample runs for one method."""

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
        read_json(root / f"sample_{index:02d}" / "summary.json")
        for index in range(args.expected_samples)
    ]
    qa_count = sum(value["qa_count"] for value in summaries)
    choice_count = sum(
        value["accuracy"]["choice_count"] for value in summaries
    )
    open_count = sum(
        value["accuracy"]["open_judged_count"] for value in summaries
    )
    choice_correct = sum(
        value["accuracy"]["choice_accuracy"]
        * value["accuracy"]["choice_count"]
        for value in summaries
        if value["accuracy"]["choice_accuracy"] is not None
    )
    open_correct = sum(
        value["accuracy"]["open_judge_accuracy"]
        * value["accuracy"]["open_judged_count"]
        for value in summaries
        if value["accuracy"]["open_judge_accuracy"] is not None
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
    scored = choice_count + open_count
    output = {
        "run_root": str(root),
        "sample_count": len(summaries),
        "qa_count": qa_count,
        "accuracy": {
            "choice_count": choice_count,
            "choice_accuracy": choice_correct / max(1, choice_count),
            "open_judged_count": open_count,
            "open_judge_accuracy": open_correct / max(1, open_count),
            "combined_accuracy": (choice_correct + open_correct) / max(1, scored),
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
            "avg_prompt_tokens": answer["logical_prompt_tokens"] / max(1, qa_count),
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
    value.add_argument("--expected-samples", type=int, default=10)
    return value


if __name__ == "__main__":
    run(parser().parse_args())
