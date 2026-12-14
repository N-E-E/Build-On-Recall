"""Dataset-independent deterministic answer metrics."""

from __future__ import annotations

import re
import string
from collections import Counter
from typing import Sequence


CHOICE_IN_QUESTION = re.compile(
    r"(?is)A\s*[:：.]\s*.+?B\s*[:：.]\s*.+?C\s*[:：.]\s*.+?D\s*[:：.]"
)


def is_multiple_choice(question: str, answer: str) -> bool:
    return bool(
        re.fullmatch(r"[A-E]", str(answer).strip(), re.I)
        and CHOICE_IN_QUESTION.search(question)
    )


def extract_choice(text: str) -> str | None:
    value = str(text or "").strip()
    for pattern in (
        r'''(?i)["']answer["']\s*:\s*["']?([A-E])''',
        r"(?i)\banswer\s*[:：]\s*([A-E])",
        r"答案\s*(?:是|为|[:：])?\s*([A-E])",
        r"(?i)^\s*([A-E])(?:\s|[.、，。:：)]|$)",
    ):
        match = re.search(pattern, value)
        if match:
            return match.group(1).upper()
    return None


CHARACTER_PUNCTUATION = set(string.punctuation) | set(
    "，。！？；：、（）【】《》“”‘’—…"
)


def normalized_character_tokens(value: str) -> list[str]:
    """Lowercase characters with whitespace and English/Chinese punctuation removed."""

    return [
        character
        for character in str(value or "").lower()
        if not character.isspace() and character not in CHARACTER_PUNCTUATION
    ]


def character_f1(prediction: str, answer: str) -> float:
    predicted = normalized_character_tokens(prediction)
    gold = normalized_character_tokens(answer)
    overlap = sum((Counter(predicted) & Counter(gold)).values())
    if not predicted or not gold or not overlap:
        return 0.0
    precision, recall = overlap / len(predicted), overlap / len(gold)
    return 2 * precision * recall / (precision + recall)


def normalized_word_tokens(text: str) -> list[str]:
    """Lowercase word tokens with English articles and punctuation removed."""

    value = re.sub(r"\b(a|an|the)\b", " ", str(text or "").lower())
    value = "".join(character for character in value if character not in string.punctuation)
    return value.split()


def multi_reference_qa_metrics(
    prediction: str, answers: Sequence[str]
) -> dict[str, float]:
    """Deterministic exact/substring/token-F1 metrics over answer alternatives."""

    predicted = normalized_word_tokens(prediction)
    predicted_text = " ".join(predicted)
    exact, substring, best_f1 = False, False, 0.0
    for answer in answers:
        gold = normalized_word_tokens(answer)
        gold_text = " ".join(gold)
        exact = exact or predicted_text == gold_text
        substring = substring or bool(gold_text and gold_text in predicted_text)
        overlap = sum((Counter(predicted) & Counter(gold)).values())
        if predicted and gold and overlap:
            precision, recall = overlap / len(predicted), overlap / len(gold)
            best_f1 = max(
                best_f1, 2 * precision * recall / (precision + recall)
            )
    return {
        "exact_match": float(exact),
        "substring_exact_match": float(substring),
        "token_f1": best_f1,
    }
