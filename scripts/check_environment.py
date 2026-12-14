#!/usr/bin/env python3
"""Check local files, Python dependencies, and optional model paths."""

from __future__ import annotations

import argparse
import importlib
import json
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REQUIRED_MODULES = (
    "httpx",
    "numpy",
    "openai",
    "pyarrow",
    "sentence_transformers",
    "torch",
    "tqdm",
    "transformers",
)
REQUIRED_DATA = (
    "benchmark/locomo/data/locomo10.json",
    "benchmark/1754955896-LifeBench/life_bench_data/locomo_format/our.json",
    "benchmark/MemoryAgentBench/data/Accurate_Retrieval.parquet",
    "benchmark/MemoryAgentBench/data/Conflict_Resolution.parquet",
    "benchmark/MemoryAgentBench/data/Long_Range_Understanding.parquet",
)


def run(args: argparse.Namespace) -> int:
    missing_modules = []
    for name in REQUIRED_MODULES:
        try:
            importlib.import_module(name)
        except Exception as exc:  # report broken binary installs as unavailable
            missing_modules.append(f"{name}: {type(exc).__name__}: {exc}")

    missing_data = [
        str(ROOT / relative)
        for relative in REQUIRED_DATA
        if not (ROOT / relative).is_file()
    ]
    model_paths = {
        "BGE_M3_PATH/EMBEDDER": os.getenv("EMBEDDER")
        or os.getenv("BGE_M3_PATH"),
        "QWEN_MODEL_PATH/TOKENIZER": os.getenv("TOKENIZER")
        or os.getenv("QWEN_MODEL_PATH"),
    }
    missing_models = {
        label: value
        for label, value in model_paths.items()
        if not value or not Path(value).is_dir()
    }
    endpoint = os.getenv("VLLM_BASE_URL", "http://127.0.0.1:8000/v1")
    vllm_check: dict[str, object] = {"checked": False, "ok": None}
    if args.check_vllm:
        vllm_check["checked"] = True
        try:
            import httpx

            response = httpx.get(
                f"{endpoint.rstrip('/')}/models",
                headers={
                    "Authorization": (
                        "Bearer "
                        + os.getenv("VLLM_API_KEY", "vllm-api-key")
                    )
                },
                timeout=10,
            )
            response.raise_for_status()
            vllm_check["ok"] = True
        except Exception as exc:
            vllm_check.update(
                {
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
    report = {
        "project_root": str(ROOT),
        "python_dependencies_ok": not missing_modules,
        "missing_or_broken_modules": missing_modules,
        "benchmark_data_ok": not missing_data,
        "missing_data": missing_data,
        "model_paths": model_paths,
        "model_paths_ok": not missing_models,
        "missing_model_paths": missing_models,
        "vllm_endpoint": endpoint,
        "vllm_check": vllm_check,
        "judge_configured": all(
            os.getenv(name)
            for name in ("JUDGE_BASE_URL", "JUDGE_API_KEY", "JUDGE_MODEL")
        ),
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    required_ok = not missing_modules and not missing_data
    if args.require_models:
        required_ok = required_ok and not missing_models
    if args.check_vllm:
        required_ok = required_ok and vllm_check["ok"] is True
    return 0 if required_ok else 1


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument(
        "--require-models",
        action="store_true",
        help="also fail when BGE-M3 or Qwen model paths are absent",
    )
    value.add_argument(
        "--check-vllm",
        action="store_true",
        help="also query the configured local /models endpoint",
    )
    return value


if __name__ == "__main__":
    raise SystemExit(run(parser().parse_args()))
