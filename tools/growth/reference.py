"""Frame-aligned external PTM references. No PTM outputs enter a world model."""
import numpy as np

N = 2048
COLUMNS = ("total", "tiny", "small", "large", "largest", "persistent", "core5")


def groups(components, recent, atoms=N):
    # PTM groups are disjoint. A core must share a component in each observed frame.
    labels = np.zeros(atoms, np.int32)
    tiny = small = large = biggest = 0
    for i, ids in enumerate(components, 1):
        n = len(ids)
        if n < 4:
            tiny += n
            continue
        biggest = max(biggest, n)
        labels[ids] = i
        if n < 30:
            small += n
        else:
            large += n
    recent.append(labels)
    persistent = core = 0
    if len(recent) == 5 and biggest:
        history = np.stack(recent, -1)
        same = history[(history > 0).all(1)]
        persistent = len(same)
        if persistent:
            _, counts = np.unique(same.view("V20").ravel(), return_counts=True)
            core = int(counts.max())
    return small + large, tiny, small, large, biggest, persistent, core
