"""Descriptive MD kinetics. A connected PTM patch is not necessarily a critical nucleus."""

from collections import Counter
import numpy as np
from scipy.spatial.transform import Rotation
from tools.fate.stages import first, WINDOW, HOLD

ORIGIN = 16
# One and a half mean interparticle spacings in a periodic cube (reduced coordinates).
SITE = 1.5 / np.cbrt(2048)


def links(left, right):
    """Eligible edges include splits and mergers. Use one dominant continuation per track."""
    owner = {a: i for i in left for a in left[i]}
    pairs = Counter((owner[a], j) for j in right for a in right[j] if a in owner)
    good = [
        (-count, -count / (len(left[i]) + len(right[j])), i, j)
        for (i, j), count in pairs.items()
        if count >= 2 and 2 * count >= min(len(left[i]), len(right[j]))
    ]
    used = set()
    taken = set()
    for _, _, i, j in sorted(good):
        primary = i not in used and j not in taken
        if primary:
            used.add(i)
            taken.add(j)
        yield i, j, primary


def connect(offsets, ids):
    n = len(ids)
    prev = np.full(n, -1, int)
    nxt = prev.copy()
    outgoing = np.zeros(n, int)
    incoming = np.zeros(n, int)
    left = {}
    for lo, hi in zip(offsets, offsets[1:]):
        right = {i: ids[i] for i in range(lo, hi)}
        if left and right:
            for i, j, primary in links(left, right):
                outgoing[i] += 1
                incoming[j] += 1
                if primary:
                    nxt[i] = j
                    prev[j] = i
        left = right
    return prev, nxt, incoming, outgoing


def center(x):
    delta = x - x[0]
    return (x[0] + (delta - np.rint(delta)).mean(0)) % 1


def near(x, site):
    d = x - site
    return int((np.linalg.norm(d - np.rint(d), axis=-1) <= SITE).sum() >= 4)


def disorientation(a, b, phase):
    """Minimum symmetry-equivalent angle for same-type PTM orientations in degrees."""
    key = "D6" if phase == 2 else "O"
    r = Rotation.from_quat(a).inv() * Rotation.from_quat(b)
    score = np.abs(r.as_quat() @ Rotation.create_group(key).as_quat().T).max(axis=-1)
    return np.degrees(2 * np.arccos(np.clip(score, 0.0, 1.0)))


def walk(i, nxt, limit=WINDOW + HOLD):
    route = []
    while i >= 0 and len(route) < limit:
        route.append(i)
        i = nxt[i]
    return route


def track_fate(i, size, nxt, incoming, outgoing, remaining):
    path = walk(i, nxt)
    last = len(path) - 1
    k = first(size[path] >= 30)
    observed = remaining >= WINDOW + HOLD - 1
    out = dict(
        steps=last,
        stop=(
            "horizon"
            if last >= WINDOW + HOLD - 1
            else "censor"
            if last >= remaining
            else "absorbed"
            if outgoing[path[-1]]
            else "lost"
        ),
        hit30=int(k >= 0) if observed else np.nan,
        t30=k if k >= 0 else -1,
        peak=int(size[path[: WINDOW + 1]].max()),
        via_merge=int((incoming[path[: k + HOLD]] > 1).any()) if k >= 0 else np.nan,
        merge=int((incoming[path[: WINDOW + 1]] > 1).any()) if observed else np.nan,
        split=int((outgoing[path[:WINDOW]] > 1).any()) if observed else np.nan,
    )
    for lag in (4, 16, 80):
        out[f"alive{lag}"] = int(last >= lag) if remaining >= lag else np.nan
        out[f"n{lag}"] = int(size[path[lag]]) if last >= lag else np.nan
    for level in (20, 50):
        out[f"hit{level}"] = int(first(size[path] >= level) >= 0) if observed else np.nan
    out["single30"] = int(out["peak"] >= 30) if observed else np.nan
    return out


def endpoint(i, t, offsets, starts, atom, xyz, phase, quat):
    """Recovery of initial membership after loss, independent of the primary link rule."""
    sl = slice(starts[i], starts[i + 1])
    ids = atom[sl]
    site = center(xyz[sl])
    shifted = (site + 0.5) % 1
    broken = False
    vacant = False
    empty, clear, below = [], [], []
    last = None
    for lag in range(1, 17):
        lo, hi = offsets[t + lag : t + lag + 2]
        frame = slice(starts[lo], starts[hi])
        x = xyz[frame]
        local = near(x, site)
        labels = atom[frame]
        # At least half the starting atoms in one connected group.
        mask = np.isin(labels, ids, kind="table")
        same = False
        if 2 * mask.sum() >= len(ids):
            which = np.searchsorted(
                starts[lo + 1 : hi + 1], np.flatnonzero(mask) + starts[lo], side="right"
            )
            parts = np.bincount(which)
            same = 2 * parts.max() >= len(ids)
            if same:
                j = lo + int(parts.argmax())
                last = slice(starts[j], starts[j + 1])
        if lag < 16:
            broken |= not same
            vacant |= not local
            below.append(not same)
            empty.append(not mask.any())
            clear.append(not mask.any() and not local)
    gone = first(empty, 4) >= 0
    absent = first(clear, 4) >= 0
    rec = dict(
        core16=int(same),
        core_lost=int(broken),
        core_back=int(same) if broken else np.nan,
        core_gap4=int(first(below, 4) >= 0),
        gone4=int(gone),
        clear4=int(absent),
        after_clear=int(same) if absent else np.nan,
        local16=int(local),
        control16=int(near(x, shifted)),
        vacant=int(vacant),
        site_back=int(local) if vacant else np.nan,
        site_no_core=int(local and not same),
        site_disjoint=int(local and not mask.any()),
        orient_type=0,
    )
    if broken and same:
        _, a, b = np.intersect1d(ids, atom[last], return_indices=True, assume_unique=True)
        a += starts[i]
        b += last.start
        valid = np.flatnonzero(phase[a] == phase[b])
        if len(valid):
            # One matched atom per return, chosen by lowest ID independently of angle.
            k = valid[0]
            rec["orient_type"] = int(phase[a[k]])
            for key, idx in (("a", a[k]), ("b", b[k])):
                rec.update({f"{key}{j}": v for j, v in enumerate(quat[idx])})
    return rec


def analyze(data):
    offsets, size, atom, xyz, phase, quat = [
        data[k] for k in ("offsets", "size", "ids", "xyz", "phase", "quat")
    ]
    starts = np.r_[0, np.cumsum(size, dtype=int)]
    assert starts[-1] == len(atom) == len(phase) == len(quat) == len(xyz) and offsets[-1] == len(
        size
    )
    assert np.all(size >= 4)
    t = np.repeat(np.arange(len(offsets) - 1), np.diff(offsets))
    mass = data["mass"][:, 1]
    np.testing.assert_array_equal(
        np.bincount(t, weights=size, minlength=len(offsets) - 1), mass[: len(offsets) - 1]
    )
    ids = [atom[a:b].tolist() for a, b in zip(starts, starts[1:])]
    prev, nxt, inc, out = connect(offsets, ids)
    t5 = first(mass[ORIGIN + 1 :] >= 0.05 * 2048)
    end = ORIGIN + 1 + t5 if t5 >= 0 else len(mass) - 1
    assert end < len(offsets) - 1
    # Risk time through onset, or through last observed frame if no confirmed onset.
    exposed = (t > ORIGIN) & (t <= end)
    rec = dict(
        exposure=end - ORIGIN,
        birth4=int(((inc == 0) & exposed).sum()),
        detach=int(((inc > 0) & (prev < 0) & exposed).sum()),
        merge4=int(((inc > 1) & exposed).sum()),
        split4=int(((out > 1) & (t >= ORIGIN) & (t < end)).sum()),
        initial4=int((t == ORIGIN).sum()),
        initial8=int(((t == ORIGIN) & (size >= 8)).sum()),
        loss4=int(((out == 0) & (t >= ORIGIN) & (t < end)).sum()),
    )
    # Count the first 8+ crossing of each primary track. Exclude branches already above
    # the threshold in history. Direct appearances at >=30 are tabulated separately.
    peaks = size.copy()
    attempts = []
    for i in range(len(size)):
        if t[i] > end:
            break
        prior = peaks[prev[i]] if prev[i] >= 0 else 0
        peaks[i] = max(peaks[i], prior)
        if not (exposed[i] and prior < 8 <= size[i]):
            continue
        remaining = len(offsets) - 2 - t[i]
        row = dict(
            frame=t[i] - ORIGIN,
            start_size=size[i],
            index=i,
            detached=int(prev[i] < 0 and inc[i] > 0),
            birth_merge=int(inc[i] > 1),
        )
        row.update(track_fate(i, size, nxt, inc, out, remaining))
        if remaining >= 16 and size[i] < 30:
            row.update(endpoint(i, t[i], offsets, starts, atom, xyz, phase, quat))
        attempts.append(row)
    rec["entry8"] = len(attempts)
    rec["direct30"] = sum(int(r["start_size"] >= 30) for r in attempts)
    if t5 >= 0:
        lo, hi = offsets[end : end + 2]
        i = lo + int(np.argmax(size[lo:hi]))
        rec.update(n_at5=hi - lo, largest5=int(size[i]), share5=float(size[i] / mass[end]))
        route = track_fate(i, size, nxt, inc, out, len(offsets) - 2 - end)
        rec.update({"largest_" + k: v for k, v in route.items()})
    return rec, attempts
