from __future__ import annotations

import re
from dataclasses import dataclass

import httpx


METRICS = {
    "prefix_cache_queries": "vllm:prefix_cache_queries_total",
    "prefix_cache_hits": "vllm:prefix_cache_hits_total",
    "logical_prompt_tokens": "vllm:prompt_tokens_total",
    "computed_prefill_tokens": "vllm:request_prefill_kv_computed_tokens_sum",
    "prefill_time_sec": "vllm:request_prefill_time_seconds_sum",
}


@dataclass(frozen=True)
class MetricSnapshot:
    values: dict[str, float]

    def delta(self, before: "MetricSnapshot") -> dict[str, float]:
        return {
            key: self.values.get(key, 0.0) - before.values.get(key, 0.0)
            for key in METRICS
        }


class VLLMMetrics:
    """Per-request deltas are valid only when the measured server is idle."""

    def __init__(self, base_url: str) -> None:
        root = re.sub(r"/v1/?$", "", base_url.rstrip("/"))
        self.url = root + "/metrics"
        self.client = httpx.Client(trust_env=False, timeout=30.0)

    def snapshot(self) -> MetricSnapshot:
        response = self.client.get(self.url)
        response.raise_for_status()
        totals = {key: 0.0 for key in METRICS}
        reverse = {metric: key for key, metric in METRICS.items()}
        for line in response.text.splitlines():
            if not line or line.startswith("#"):
                continue
            name = line.split("{", 1)[0].split(None, 1)[0]
            key = reverse.get(name)
            if key is not None:
                totals[key] += float(line.rsplit(None, 1)[-1])
        return MetricSnapshot(totals)
