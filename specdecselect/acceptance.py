from __future__ import annotations

from math import prod
from typing import Iterable


def acceptance_rate(accepted_tokens: int, drafted_tokens: int) -> float:
    if drafted_tokens <= 0:
        return 0.0
    return accepted_tokens / drafted_tokens


def iid_expected_tokens(alpha: float, gamma: int) -> float:
    if gamma < 0:
        raise ValueError("gamma must be non-negative")
    if alpha == 1.0:
        return float(gamma + 1)
    return (1 - alpha ** (gamma + 1)) / (1 - alpha)


def empirical_expected_tokens(position_acceptance: Iterable[float]) -> float:
    probabilities = list(position_acceptance)
    expected = 1.0
    running: list[float] = []
    for probability in probabilities:
        running.append(probability)
        expected += prod(running)
    return expected


def acceptance_stability(samples: Iterable[float]) -> float:
    values = list(samples)
    if len(values) <= 1:
        return 1.0
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / len(values)
    return max(0.0, 1.0 - variance)


def per_position_acceptance(accepted_prefix_lengths: Iterable[int], gamma: int) -> list[float]:
    totals = [0] * gamma
    successes = [0] * gamma
    for accepted in accepted_prefix_lengths:
        for index in range(gamma):
            totals[index] += 1
            if accepted > index:
                successes[index] += 1
    return [success / total if total else 0.0 for success, total in zip(successes, totals)]

