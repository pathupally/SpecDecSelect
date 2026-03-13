from __future__ import annotations

from specdecselect.acceptance import iid_expected_tokens


def solve_tar(cost_ratio: float, gamma: int, *, tolerance: float = 1e-5, steps: int = 60) -> float:
    if gamma < 0:
        raise ValueError("gamma must be non-negative")
    if cost_ratio <= 1.0:
        return 0.0
    if cost_ratio > gamma + 1:
        return 1.0

    low = 0.0
    high = 1.0
    for _ in range(steps):
        mid = (low + high) / 2
        expectation = iid_expected_tokens(mid, gamma)
        if abs(expectation - cost_ratio) <= tolerance:
            return mid
        if expectation < cost_ratio:
            low = mid
        else:
            high = mid
    return (low + high) / 2

