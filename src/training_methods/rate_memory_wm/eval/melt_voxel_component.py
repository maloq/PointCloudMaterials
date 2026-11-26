"""Periodic face-connected voxel components with evaluated physical membership."""

import numpy as np
from numba import njit


def neighbor_table():
    grid = np.arange(512).reshape(8, 8, 8)
    return np.stack(
        [np.roll(grid, shift, axis).ravel() for axis in (0, 1, 2) for shift in (-1, 1)],
        1,
    )


@njit(cache=True)
def component_mask(arr, neighbors):
    masks = np.zeros((len(arr), 512), dtype=np.bool_)
    for frame in range(len(arr)):
        tags = np.full(512, -1, dtype=np.int32)
        queue = np.empty(512, dtype=np.int32)
        best = -1
        largest = -1.0
        for i in range(512):
            if tags[i] >= 0 or arr[frame, 2, i] < 0.5:
                continue
            tags[i] = i
            queue[0] = i
            end = 1
            head = 0
            total = 0.0
            while head < end:
                here = queue[head]
                head += 1
                total += arr[frame, 0, here] + arr[frame, 1, here]
                for adj in neighbors[here]:
                    if arr[frame, 2, adj] >= 0.5 and tags[adj] < 0:
                        tags[adj] = i
                        queue[end] = adj
                        end += 1
            if total > largest:
                largest = total
                best = i
        if best >= 0:
            masks[frame] = tags == best
    return masks


def connected_fields(fields):
    """Retain the periodic six-neighbor component of largest summed core+precursor.

    Input/output shape is (N,3,8,8,8), channel order core, precursor, membership.
    A voxel is occupied when its estimated membership is at least half an atom.
    """
    flat = np.ascontiguousarray(fields, dtype=np.float32).reshape(-1, 3, 512)
    return (flat * component_mask(flat, neighbor_table())[:, None]).reshape(
        -1, 3, 8, 8, 8
    )
