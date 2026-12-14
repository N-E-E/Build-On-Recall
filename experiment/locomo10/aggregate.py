#!/usr/bin/env python3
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
    judged_count = sum(
        value.get("accuracy", {}).get("deepseek_judged_count", 0)
        for value in summaries
    )
    judged_correct = sum(
        (value.get("accuracy", {}).get("deepseek_accuracy") or 0.0)
        * value.get("accuracy", {}).get("deepseek_judged_count", 0)
        for value in summaries
    )
    answer = Counter()
    compilation = Counter()
    cost = Counter()
    statuses = Counter()
    reuse_keys = (
        "queries_with_new_compilation",
        "queries_without_new_compilation",
        "compiled_region_count",
        "triggered_region_touch_count",
        "reused_region_touch_count",
    )
    reuse = Counter()
    for value in summaries:
        reuse.update({key: value["reuse"][key] for key in reuse_keys})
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
        "sample_count": len(summaries),
        "qa_count": qa_count,
        "accuracy": {
            "deepseek_judged_count": judged_count,
            "deepseek_accuracy": (
                judged_correct / judged_count if judged_count else None
            ),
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
    value = argparse.ArgumentParser()
    value.add_argument("--run-root", required=True)
    value.add_argument("--expected-samples", type=int, default=10)
    return value


if __name__ == "__main__":
    run(parser().parse_args())
