"""Deterministic parsing and provenance validation for compiler output.

No LLM repair is performed. Recovery accepts only complete, source-aligned
items. A caller may choose whether an unrecoverable view is fatal or falls
back to exact raw pairs; either outcome remains explicitly auditable.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Iterable, Sequence


@dataclass(frozen=True)
class ParsedAtomicItem:
    text: str
    source_pair_ids: tuple[str, ...]


@dataclass(frozen=True)
class AtomicParseResult:
    items: tuple[ParsedAtomicItem, ...]
    status: str
    success: bool
    declared_empty: bool = False


@dataclass(frozen=True)
class SingleMemoryParseResult:
    text: str
    status: str
    success: bool


def _strip_wrapper(text: str) -> str:
    value = (text or "").strip()
    fenced = re.search(
        r"```(?:json)?\s*(.*?)\s*```", value, re.DOTALL | re.IGNORECASE
    )
    return fenced.group(1).strip() if fenced else value


def _leading_object(text: str) -> dict[str, Any] | None:
    value = _strip_wrapper(text)
    try:
        parsed = json.loads(value)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        start = value.find("{")
        if start < 0:
            return None
        try:
            parsed, _ = json.JSONDecoder().raw_decode(value, start)
        except json.JSONDecodeError:
            return None
        return parsed if isinstance(parsed, dict) else None


def _payload_values(payload: dict[str, Any]) -> tuple[list[Any], bool]:
    for key in ("memories", "data", "facts"):
        if key in payload:
            values = payload[key]
            return (values if isinstance(values, list) else []), values == []
    return [], False


def _complete_array_objects(text: str) -> list[dict[str, Any]]:
    match = re.search(
        r'"(?:memories|data|facts)"\s*:\s*\[', text or "", re.IGNORECASE
    )
    if match is None:
        return []
    decoder, position, result = json.JSONDecoder(), match.end(), []
    while position < len(text):
        while position < len(text) and (
            text[position].isspace() or text[position] == ","
        ):
            position += 1
        if position >= len(text) or text[position] == "]":
            break
        try:
            value, position = decoder.raw_decode(text, position)
        except json.JSONDecodeError:
            break
        if isinstance(value, dict):
            result.append(value)
    return result


def _json_like_pairs(text: str) -> list[dict[str, Any]]:
    fields = re.compile(
        r'''["']text["']\s*:\s*(?P<text>.*?)\s*,\s*'''
        r'''["']source_(?:pair|fact)_ids["']\s*:\s*\[(?P<sources>.*?)\]''',
        re.DOTALL | re.IGNORECASE,
    )
    quoted = re.compile(r'''["']([^"']+)["']''')
    result = []
    for match in fields.finditer(text or ""):
        raw = match.group("text").strip()
        quote = raw[:1] if raw[:1] in {'"', "'"} else ""
        raw = raw[1:] if quote else raw
        raw = raw[:-1] if quote and raw[-1:] == quote else raw
        raw = raw.replace(r'\"', '"').replace(r"\'", "'").replace(r"\\", "\\")
        sources = quoted.findall(match.group("sources"))
        if raw.strip() and sources:
            result.append({"text": raw.strip(), "source_pair_ids": sources})
    return result


def _normalize(
    values: Iterable[Any], allowed_source_ids: Sequence[str]
) -> list[ParsedAtomicItem]:
    allowed, result, seen = set(map(str, allowed_source_ids)), [], set()
    for value in values:
        if not isinstance(value, dict):
            continue
        text = " ".join(str(value.get("text") or value.get("fact") or "").split())
        sources = (
            value.get("source_pair_ids")
            or value.get("source_fact_ids")
            or value.get("source_ids")
            or []
        )
        if value.get("source_pair_id"):
            sources = [value["source_pair_id"]]
        if not isinstance(sources, list):
            continue
        cited = tuple(dict.fromkeys(map(str, sources)))
        if not text or not cited or any(source not in allowed for source in cited):
            continue
        key = (text.casefold(), tuple(sorted(cited)))
        if key not in seen:
            seen.add(key)
            result.append(ParsedAtomicItem(text, cited))
    return result


def parse_atomic_memory_output(
    text: str,
    *,
    allowed_source_ids: Sequence[str],
    finish_reason: str | None,
) -> AtomicParseResult:
    payload = _leading_object(text)
    if payload is not None:
        values, declared_empty = _payload_values(payload)
        items = _normalize(values, allowed_source_ids)
        if declared_empty:
            return AtomicParseResult((), "ok_empty", True, True)
        if items:
            return AtomicParseResult(tuple(items), "ok", True)

    recovered, methods, seen = [], [], set()
    for method, values in (
        ("complete_items", _complete_array_objects(text)),
        ("json_like", _json_like_pairs(text)),
    ):
        normalized = _normalize(values, allowed_source_ids)
        if normalized:
            methods.append(method)
        for item in normalized:
            key = (item.text.casefold(), tuple(sorted(item.source_pair_ids)))
            if key not in seen:
                seen.add(key)
                recovered.append(item)
    if recovered:
        status = (
            "partial_length"
            if finish_reason == "length"
            else "recovered_" + "+".join(methods)
        )
        return AtomicParseResult(tuple(recovered), status, True)
    return AtomicParseResult((), "unparseable", False)


def atomic_response_format(source_ids: Sequence[str]) -> dict[str, Any]:
    """Benchmark-independent constrained schema used by async."""

    source_ids = list(source_ids)
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "atomic_memories",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {
                    "memories": {
                        "type": "array",
                        "maxItems": 32,
                        "items": {
                            "type": "object",
                            "properties": {
                                "text": {
                                    "type": "string",
                                    "minLength": 1,
                                    "maxLength": 512,
                                },
                                "source_pair_ids": {
                                    "type": "array",
                                    "minItems": 1,
                                    "maxItems": max(1, len(source_ids)),
                                    "items": {
                                        "type": "string",
                                        "enum": source_ids,
                                    },
                                },
                            },
                            "required": ["text", "source_pair_ids"],
                            "additionalProperties": False,
                        },
                    }
                },
                "required": ["memories"],
                "additionalProperties": False,
            },
        },
    }


def parse_single_memory_output(
    text: str,
    *,
    finish_reason: str | None,
    json_key: str | None,
) -> SingleMemoryParseResult:
    """Parse one regional narrative without any LLM repair.

    ``json_key=None`` accepts plain text. A JSON mode first parses a complete
    object, then deterministically recovers a complete quoted string from a
    malformed suffix. It never invents or rewrites memory content.
    """

    value = _strip_wrapper(text)
    if json_key is None:
        normalized = " ".join(value.split())
        if normalized and finish_reason != "length":
            return SingleMemoryParseResult(normalized, "ok_plain_text", True)
        return SingleMemoryParseResult("", "unparseable", False)

    payload = _leading_object(value)
    if payload is not None:
        normalized = " ".join(str(payload.get(json_key) or "").split())
        if normalized:
            return SingleMemoryParseResult(normalized, "ok", True)

    match = re.search(
        rf'["\']{re.escape(json_key)}["\']\s*:\s*"',
        value,
        re.IGNORECASE,
    )
    if match is not None:
        escaped = False
        for index in range(match.end(), len(value)):
            character = value[index]
            if escaped:
                escaped = False
                continue
            if character == "\\":
                escaped = True
                continue
            if character not in {'"', "\u201d"}:
                continue
            if not re.match(r"\s*\}", value[index + 1 :]):
                continue
            raw = value[match.end() : index]
            try:
                recovered = json.loads('"' + raw + '"')
            except json.JSONDecodeError:
                recovered = raw
            normalized = " ".join(str(recovered).split())
            if normalized:
                return SingleMemoryParseResult(
                    normalized, "ok_recovered_json_prefix", True
                )
    return SingleMemoryParseResult("", "unparseable", False)
