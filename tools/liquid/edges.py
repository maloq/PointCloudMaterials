"""One representative per undirected periodic neighbor pair."""
from itertools import product
from functools import lru_cache
import numpy as np

AXES = ((1,0,0), (0,1,0), (0,0,1))
OFFSETS = AXES + tuple(d for d in product((-1,0,1), repeat=3)
                       if d > (0,0,0) and d not in AXES)


def neighbors(side=8):
    a = np.arange(side**3).reshape((side,)*3)
    return np.stack([np.roll(a,tuple(-v for v in d),(0,1,2)).ravel() for d in OFFSETS],-1)


@lru_cache(maxsize=32)
def device_neighbors(side, device):
    """Cache by concrete device. Allow later use for gradients after inference."""
    import torch
    with torch.inference_mode(False):
        grid = torch.arange(side**3, device=device).reshape((side,)*3)
        return torch.stack([grid.roll(tuple(-v for v in d), (0, 1, 2)).flatten()
                            for d in OFFSETS], -1)


def roots(size, src, dst):
    """Minimum-index representative of each undirected component, including isolates."""
    import torch
    p = torch.arange(size, device=src.device)
    if not len(src):
        return p
    # Hook larger roots to smaller roots and shortcut paths. Check convergence
    # periodically instead of synchronizing after every scatter on CUDA.
    while True:
        for _ in range(5):
            a, b = p[src], p[dst]
            p.scatter_reduce_(0, torch.maximum(a, b), torch.minimum(a, b), reduce="amin")
            p = p[p]
        if torch.equal(p[src], p[dst]):
            return p


def stretches(parent):
    rng = np.random.default_rng([9217, parent])
    start = 16 + 120*np.arange(8) + rng.integers(113,size=8)
    return start[:,None] + np.arange(-4,8)
