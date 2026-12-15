"""Same-temperature sibling scores used by the local liquid audit."""

import numpy as np


def group_skill(y, p, m):
    """Leave-one-out baseline and exact expected permutation gain."""
    if len(y) < 2:
        raise ValueError("No sibling melt")
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    ref = (y.sum() - y + 0.5) / len(y)
    bs = (p - y) ** 2
    perm = ((p[None, :] - y[:, None]) ** 2).mean(1)
    return dict(bs=bs, baseline=(ref - y) ** 2, gain=perm - bs)
