from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any


_BOXED_RE = re.compile(r"\\boxed\{([^{}]+)\}")
_ANSWER_RE = re.compile(r"(?:answer|final answer)\s*[:=]\s*([^\n]+)", re.IGNORECASE)


def extract_answer(text: str) -> str:
    text = str(text)
    boxed = _BOXED_RE.findall(text)
    if boxed:
        return boxed[-1].strip()
    match = _ANSWER_RE.search(text)
    if match:
        return match.group(1).strip().rstrip(".")
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return lines[-1].rstrip(".") if lines else ""


def normalize_answer(text: str) -> str:
    return re.sub(r"\s+", "", str(text).strip().lower())


def exact_answer_success(completion: str, answer: str) -> bool:
    return normalize_answer(extract_answer(completion)) == normalize_answer(answer)


def format_success(completion: str) -> bool:
    text = str(completion)
    return bool(_BOXED_RE.search(text) or _ANSWER_RE.search(text))


def make_rule_reward(
    answer_key: str = "answer",
    format_weight: float = 1.0,
    accuracy_weight: float = 2.0,
    success_fn: Callable[[str, str], bool] = exact_answer_success,
) -> Callable[..., list[float]]:
    """Create a TRL-compatible rule reward function."""

    def reward_func(completions: list[Any], **kwargs: Any) -> list[float]:
        answers = kwargs.get(answer_key)
        if answers is None:
            raise KeyError(f"missing reward field: {answer_key}")
        rewards: list[float] = []
        for completion, answer in zip(completions, answers, strict=True):
            if isinstance(completion, list):
                text = completion[-1].get("content", "") if completion else ""
            else:
                text = str(completion)
            fmt = float(format_success(text))
            acc = float(success_fn(text, str(answer)))
            rewards.append(format_weight * fmt + accuracy_weight * acc)
        return rewards

    return reward_func
