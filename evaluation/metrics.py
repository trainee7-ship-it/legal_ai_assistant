"""Pure ranking / aggregate metrics. No I/O, no app imports."""

from __future__ import annotations

import math
from collections.abc import Sequence


def recall_at_k(relevant_flags: Sequence[bool], total_relevant: int, k: int) -> float | None:
    """Fraction of the `total_relevant` items found in the top `k`.
    `relevant_flags[i]` says whether the i-th ranked result is relevant.
    None when nothing was expected (undefined, not zero)."""
    if total_relevant <= 0:
        return None
    return min(sum(1 for f in relevant_flags[:k] if f), total_relevant) / total_relevant


def precision_at_k(relevant_flags: Sequence[bool], k: int) -> float | None:
    top = list(relevant_flags[:k])
    if not top:
        return None
    return sum(1 for f in top if f) / len(top)


def reciprocal_rank(relevant_flags: Sequence[bool]) -> float:
    for index, flag in enumerate(relevant_flags, start=1):
        if flag:
            return 1.0 / index
    return 0.0


def ndcg_at_k(relevant_flags: Sequence[bool], total_relevant: int, k: int) -> float | None:
    """Binary-gain nDCG@k. None when nothing was expected."""
    if total_relevant <= 0:
        return None
    dcg = sum(1.0 / math.log2(i + 1) for i, f in enumerate(relevant_flags[:k], start=1) if f)
    # Several chunks may satisfy one expected item (e.g. two chunks of the same
    # section); the ideal ranking must be at least as good as the observed one
    # or nDCG would exceed 1.
    ideal_count = max(total_relevant, sum(1 for f in relevant_flags[:k] if f))
    ideal = sum(1.0 / math.log2(i + 1) for i in range(1, min(ideal_count, k) + 1))
    return dcg / ideal if ideal else None


def percentile(values: Sequence[float], pct: float) -> float:
    """Nearest-rank percentile; 0.0 for an empty sequence."""
    ordered = sorted(values)
    if not ordered:
        return 0.0
    rank = max(1, math.ceil(pct / 100 * len(ordered)))
    return ordered[min(rank, len(ordered)) - 1]


def mean_defined(values: Sequence[float | None]) -> float | None:
    known = [v for v in values if v is not None]
    return round(sum(known) / len(known), 4) if known else None


def rate(flags: Sequence[bool | None]) -> float | None:
    known = [f for f in flags if f is not None]
    return round(sum(1 for f in known if f) / len(known), 4) if known else None


def wilson_interval(successes: int, total: int, z: float = 1.96) -> tuple[float, float] | None:
    """95% Wilson score interval for a pass rate. Reported next to every rate so
    a small sample is not mistaken for a precise measurement."""
    if total <= 0:
        return None
    p = successes / total
    denom = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denom
    margin = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denom
    return round(max(0.0, centre - margin), 4), round(min(1.0, centre + margin), 4)
