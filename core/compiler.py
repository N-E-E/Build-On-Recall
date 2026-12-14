from __future__ import annotations

from typing import Callable, Mapping, Sequence

from .llm import CallResult, ChatClient
from .output_parsing import (
    atomic_response_format,
    parse_atomic_memory_output,
    parse_single_memory_output,
)
from .schema import CompiledView, EvidencePair, MemoryRegion, RetrievalItem


SyncPromptBuilder = Callable[
    [MemoryRegion, Mapping[str, EvidencePair]], list[dict[str, str]]
]
AsyncPromptBuilder = Callable[
    [Sequence[MemoryRegion], int, Mapping[str, EvidencePair]],
    list[dict[str, str]],
]


def _view(
    *,
    region: MemoryRegion,
    name: str,
    version: str,
    call: CallResult,
    items: list[RetrievalItem],
    parse_status: str,
) -> CompiledView:
    answer_text = (
        "Atomic memories:\n"
        + "\n".join(
            f"- [{', '.join(item.source_pair_ids)}] {item.text}" for item in items
        )
        if items
        else "No reusable memory."
    )
    usage = {
        key: int(value or 0)
        for key, value in call.usage.items()
        if key in {"prompt_tokens", "completion_tokens", "total_tokens"}
        and isinstance(value, (int, float))
    }
    return CompiledView(
        region_id=region.region_id,
        region_version=region.region_version,
        region_hash=region.region_hash,
        compiler_name=name,
        compiler_version=version,
        answer_text=answer_text,
        retrieval_items=items,
        source_pair_ids=list(region.pair_ids),
        compile_usage=usage,
        compile_latency_sec=call.latency_sec,
        raw_response=call.text,
        parse_status=parse_status,
    )


def _validated_items(
    call: CallResult,
    region: MemoryRegion,
    pair_by_id: Mapping[str, EvidencePair],
    *,
    raw_fallback: bool,
) -> tuple[list[RetrievalItem], str]:
    parsed = parse_atomic_memory_output(
        call.text,
        allowed_source_ids=region.pair_ids,
        finish_reason=call.finish_reason,
    )
    if parsed.success:
        return (
            [
                RetrievalItem(item.text, list(item.source_pair_ids))
                for item in parsed.items
            ],
            parsed.status,
        )
    if not raw_fallback:
        raise RuntimeError(
            f"unparseable compiler output for {region.region_id}; "
            f"finish_reason={call.finish_reason}"
        )
    return (
        [
            RetrievalItem(pair_by_id[pair_id].text, [pair_id])
            for pair_id in region.pair_ids
            if pair_by_id[pair_id].text.strip()
        ],
        "fallback_raw_pairs_unparseable",
    )


class SyncRegionCompiler:
    """Compile each newly activated region before answering the query."""

    name = "sync_exhaustive_atomic"
    version = "paper_v1"

    def __init__(
        self,
        client: ChatClient,
        prompt_builder: SyncPromptBuilder,
        *,
        max_tokens: int = 2048,
        raw_fallback: bool = True,
    ) -> None:
        self.client = client
        self.prompt_builder = prompt_builder
        self.max_tokens = max_tokens
        self.raw_fallback = raw_fallback

    def compile(
        self,
        region: MemoryRegion,
        pair_by_id: Mapping[str, EvidencePair],
        *,
        cache_salt: str | None = None,
    ) -> tuple[CompiledView, CallResult]:
        call = self.client.call(
            self.prompt_builder(region, pair_by_id),
            max_tokens=self.max_tokens,
            response_format={"type": "json_object"},
            cache_salt=cache_salt,
        )
        items, status = _validated_items(
            call, region, pair_by_id, raw_fallback=self.raw_fallback
        )
        return (
            _view(
                region=region,
                name=self.name,
                version=self.version,
                call=call,
                items=items,
                parse_status=status,
            ),
            call,
        )


class AsyncRegionCompiler:
    """One target region per request, with all new regions as shared prefix."""

    name = "async_sourcewise"
    version = "paper_v1"

    def __init__(
        self,
        client: ChatClient,
        prompt_builder: AsyncPromptBuilder,
        *,
        max_tokens: int = 2048,
        raw_fallback: bool = True,
    ) -> None:
        self.client = client
        self.prompt_builder = prompt_builder
        self.max_tokens = max_tokens
        self.raw_fallback = raw_fallback

    def compile(
        self,
        new_regions: Sequence[MemoryRegion],
        section_number: int,
        pair_by_id: Mapping[str, EvidencePair],
        *,
        cache_salt: str,
    ) -> tuple[CompiledView, CallResult]:
        region = new_regions[section_number - 1]
        call = self.client.call(
            self.prompt_builder(new_regions, section_number, pair_by_id),
            max_tokens=self.max_tokens,
            response_format=atomic_response_format(region.pair_ids),
            cache_salt=cache_salt,
        )
        items, status = _validated_items(
            call, region, pair_by_id, raw_fallback=self.raw_fallback
        )
        return (
            _view(
                region=region,
                name=self.name,
                version=self.version,
                call=call,
                items=items,
                parse_status=status,
            ),
            call,
        )


class SyncSingleMemoryCompiler:
    """Compile one region into one reusable narrative retrieval item."""

    def __init__(
        self,
        client: ChatClient,
        prompt_builder: SyncPromptBuilder,
        *,
        name: str,
        version: str,
        max_tokens: int,
        json_key: str | None,
        raw_fallback: bool = True,
    ) -> None:
        self.client = client
        self.prompt_builder = prompt_builder
        self.name = name
        self.version = version
        self.max_tokens = max_tokens
        self.json_key = json_key
        self.raw_fallback = raw_fallback

    def compile(
        self,
        region: MemoryRegion,
        pair_by_id: Mapping[str, EvidencePair],
        *,
        cache_salt: str | None = None,
    ) -> tuple[CompiledView, CallResult]:
        call = self.client.call(
            self.prompt_builder(region, pair_by_id),
            max_tokens=self.max_tokens,
            response_format=(
                {"type": "json_object"} if self.json_key is not None else None
            ),
            cache_salt=cache_salt,
        )
        parsed = parse_single_memory_output(
            call.text,
            finish_reason=call.finish_reason,
            json_key=self.json_key,
        )
        if parsed.success:
            text, status = parsed.text, parsed.status
        elif self.raw_fallback:
            text = " ".join(
                pair_by_id[pair_id].text.strip() for pair_id in region.pair_ids
            )
            status = "fallback_raw_region_unparseable"
        else:
            raise RuntimeError(
                f"unparseable compiler output for {region.region_id}; "
                f"finish_reason={call.finish_reason}"
            )
        return (
            _view(
                region=region,
                name=self.name,
                version=self.version,
                call=call,
                items=[RetrievalItem(text, list(region.pair_ids))],
                parse_status=status,
            ),
            call,
        )


class AsyncSingleMemoryCompiler:
    """Compile one target region from an all-new-region shared prefix."""

    def __init__(
        self,
        client: ChatClient,
        prompt_builder: AsyncPromptBuilder,
        *,
        name: str,
        version: str,
        max_tokens: int,
        json_key: str | None = None,
        raw_fallback: bool = True,
    ) -> None:
        self.client = client
        self.prompt_builder = prompt_builder
        self.name = name
        self.version = version
        self.max_tokens = max_tokens
        self.json_key = json_key
        self.raw_fallback = raw_fallback

    def compile(
        self,
        new_regions: Sequence[MemoryRegion],
        section_number: int,
        pair_by_id: Mapping[str, EvidencePair],
        *,
        cache_salt: str,
    ) -> tuple[CompiledView, CallResult]:
        region = new_regions[section_number - 1]
        call = self.client.call(
            self.prompt_builder(new_regions, section_number, pair_by_id),
            max_tokens=self.max_tokens,
            response_format=(
                {"type": "json_object"} if self.json_key is not None else None
            ),
            cache_salt=cache_salt,
        )
        parsed = parse_single_memory_output(
            call.text,
            finish_reason=call.finish_reason,
            json_key=self.json_key,
        )
        if parsed.success:
            text, status = parsed.text, parsed.status
        elif self.raw_fallback:
            text = " ".join(
                pair_by_id[pair_id].text.strip() for pair_id in region.pair_ids
            )
            status = (
                "fallback_raw_region_truncated_output"
                if call.finish_reason == "length"
                else "fallback_raw_region_empty_output"
            )
        else:
            raise RuntimeError(
                f"unparseable compiler output for {region.region_id}; "
                f"finish_reason={call.finish_reason}"
            )
        return (
            _view(
                region=region,
                name=self.name,
                version=self.version,
                call=call,
                items=[RetrievalItem(text, list(region.pair_ids))],
                parse_status=status,
            ),
            call,
        )
