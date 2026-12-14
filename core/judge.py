from __future__ import annotations

import json
from dataclasses import dataclass

from prompts.judge import ACCURACY_PROMPT
from .llm import ChatClient


@dataclass(frozen=True)
class JudgeResult:
    correct: bool
    label: str
    raw: str
    usage: dict
    latency_sec: float


class LLMJudge:
    def __init__(self, client: ChatClient) -> None:
        self.client = client

    def judge(
        self, question: str, gold_answer: str, generated_answer: str
    ) -> JudgeResult:
        call = self.client.call(
            [
                {
                    "role": "user",
                    "content": ACCURACY_PROMPT.format(
                        question=question,
                        gold_answer=gold_answer,
                        generated_answer=generated_answer,
                    ),
                }
            ],
            max_tokens=None,
            response_format={"type": "json_object"},
        )
        try:
            label = str(json.loads(call.text).get("label", "WRONG")).upper()
        except (json.JSONDecodeError, AttributeError):
            label = "WRONG"
        return JudgeResult(
            correct=label == "CORRECT",
            label=label,
            raw=call.text,
            usage=call.usage,
            latency_sec=call.latency_sec,
        )
