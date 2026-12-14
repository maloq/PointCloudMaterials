"""Optimizer schedules indexed by actual updates. No dependence on validation."""

from math import cos, pi


def cosine(peak, index, length, start=0.1, end=0.1):
    """Zero-based index, first 5% warm up and last update at the floor."""
    if not (0 <= index < length and peak > 0):
        raise ValueError("Invalid LR index or stage length")
    if length <= 2:
        return peak
    warm = min(length - 2, max(1, round(0.05 * length)))
    if index <= warm:
        return peak * (start + (1 - start) * index / warm)
    progress = (index - warm) / (length - 1 - warm)
    return peak * (end + 0.5 * (1 - end) * (1 + cos(pi * progress)))


def stage_schedule(plan, peak):
    """Group consecutive epochs with equal rollout length into a single cycle."""
    from itertools import groupby

    stages = [
        (steps, sum(n for _, n in block)) for steps, block in groupby(plan, key=lambda p: p[0])
    ]
    if len(stages) > 2:
        raise ValueError("Use one or two consecutive horizon stages")
    for j, (steps, length) in enumerate(stages):
        for i in range(length):
            if j == 0:
                yield cosine(peak, i, length, end=0.2 if len(stages) > 1 else 0.1)
            else:
                yield cosine(0.5 * peak, i, length, start=0.4)
