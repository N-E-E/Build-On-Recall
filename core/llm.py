from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import httpx
from openai import OpenAI

from .metrics import VLLMMetrics


@dataclass
class CallResult:
    text: str
    usage: dict[str, Any]
    latency_sec: float
    ttft_sec: float
    finish_reason: str | None
    metric_delta: dict[str, float]

    @property
    def prompt_tokens(self) -> int:
        return int(self.usage.get("prompt_tokens", 0) or 0)

    @property
    def completion_tokens(self) -> int:
        return int(self.usage.get("completion_tokens", 0) or 0)

    @property
    def cached_tokens(self) -> int:
        details = self.usage.get("prompt_tokens_details") or {}
        return int(details.get("cached_tokens", 0) or 0) or int(
            round(self.metric_delta.get("prefix_cache_hits", 0.0))
        )

    @property
    def computed_prefill_tokens(self) -> int:
        measured = int(
            round(self.metric_delta.get("computed_prefill_tokens", 0.0))
        )
        return measured or max(0, self.prompt_tokens - self.cached_tokens)


class ChatClient:
    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        temperature: float = 0.0,
        metrics: bool = False,
        disable_thinking: bool = True,
    ) -> None:
        options: dict[str, Any] = {"base_url": base_url, "api_key": api_key}
        if "127.0.0.1" in base_url or "localhost" in base_url:
            options["http_client"] = httpx.Client(trust_env=False, timeout=600.0)
        self.client = OpenAI(**options)
        self.model = model
        self.temperature = temperature
        self.metrics = VLLMMetrics(base_url) if metrics else None
        self.disable_thinking = disable_thinking

    def call(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int | None,
        response_format: dict[str, Any] | None = None,
        cache_salt: str | None = None,
    ) -> CallResult:
        before = self.metrics.snapshot() if self.metrics else None
        started, first_token = time.perf_counter(), None
        pieces, usage, finish_reason = [], {}, None
        extra_body: dict[str, Any] = {}
        if self.disable_thinking:
            extra_body["chat_template_kwargs"] = {"enable_thinking": False}
        if cache_salt is not None:
            extra_body["cache_salt"] = cache_salt
        request: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if max_tokens is not None:
            request["max_tokens"] = max_tokens
        if extra_body:
            request["extra_body"] = extra_body
        if response_format is not None:
            request["response_format"] = response_format
        for chunk in self.client.chat.completions.create(**request):
            if getattr(chunk, "usage", None) is not None:
                usage = chunk.usage.model_dump()
            for choice in chunk.choices:
                content = choice.delta.content or ""
                if content:
                    first_token = first_token or time.perf_counter()
                    pieces.append(content)
                if choice.finish_reason is not None:
                    finish_reason = str(choice.finish_reason)
        ended = time.perf_counter()
        after = self.metrics.snapshot() if self.metrics else None
        return CallResult(
            text="".join(pieces).strip(),
            usage=usage,
            latency_sec=ended - started,
            ttft_sec=(first_token or ended) - started,
            finish_reason=finish_reason,
            metric_delta=(
                after.delta(before)
                if after is not None and before is not None
                else {}
            ),
        )
