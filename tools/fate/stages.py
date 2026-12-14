"""Event times in frame units. No look-ahead into history to confirm future crossings."""

import numpy as np

HOLD = 5
WINDOW = 80


def first(mask, hold=HOLD):
    """First run, zero-based; -1 is right censored."""
    hits = np.flatnonzero(mask)
    if len(hits) < hold:
        return -1
    if hold == 1:
        return int(hits[0])
    idx = np.flatnonzero(hits[hold - 1 :] - hits[: 1 - hold] == hold - 1)
    return int(hits[idx[0]]) if idx.size else -1


def fate(x, start, low=0.05, high=0.10, horizon=WINDOW):
    """Both thresholds refer to five-frame onsets. Keep partial outcomes for bounds."""
    result = dict(
        complete=False,
        up=-1,
        down=-1,
        back=-1,
        hit8=np.nan,
        drop8=np.nan,
        return8=np.nan,
        first_exit="none",
        delta8=np.nan,
        stay16=np.nan,
        stay80=np.nan,
    )
    if start < 0:
        return result
    y = x[start : start + horizon + HOLD]
    up = first(y >= high)
    down = first(y < low)
    back = -1
    if down >= 0:
        j = first(y[down:] >= low)
        if j >= 0:
            back = down + j
    result.update(up=up, down=down, back=back)
    if len(y) >= 16 + HOLD:
        result.update(stay16=int(down < 0 or down > 16))
    if len(y) < horizon + HOLD:
        result.update(first_exit="partial")
        return result
    exit_type = (
        "rise" if up >= 0 and (down < 0 or up < down) else "drop" if down >= 0 else "between"
    )
    result.update(
        complete=True,
        hit8=int(up >= 0),
        drop8=int(down >= 0),
        stay80=int(down < 0),
        return8=int(back >= 0) if down >= 0 else np.nan,
        first_exit=exit_type,
        delta8=100 * (y[horizon : horizon + HOLD].mean() - y[:HOLD].mean()),
    )
    return result


def events(flow):
    """Columns are mass fractions for 2–3, >=4, >=30 and >=4 during five frames."""
    if flow.ndim != 2 or flow.shape[1] != 4 or not np.isfinite(flow).all():
        raise ValueError("Invalid phase trace")
    x = flow[:, 1]
    if (flow < 0).any() or (flow[:, 2:] > x[:, None] + 1.0e-6).any() or (x > 1.00001).any():
        raise ValueError("Inconsistent phase masses")
    result = {}
    # 30 atom equivalents over the box, not the identity of a particular cluster.
    for name, y, cut in (
        ("t1", x, 0.01),
        ("t5", x, 0.05),
        ("t10", x, 0.10),
        ("large", flow[:, 2], 30 / 2048),
        ("persistent", flow[:, 3], 30 / 2048),
    ):
        t = first(y >= cut)
        result[name] = t + 1 if t >= 0 else -1
    t = result["t5"] - 1
    result.update(fate(x, t))
    result.update(
        early4=100 * x[:80].mean(),
        early_small=100 * flow[:80, 0].mean(),
        early30=100 * flow[:80, 2].mean(),
        early_persistent=100 * flow[:80, 3].mean(),
    )
    for col, name in enumerate(("small", "mass", "big", "aged")):
        result["at5_" + name] = 100 * flow[t : t + HOLD, col].mean() if t >= 0 else np.nan
    return result
