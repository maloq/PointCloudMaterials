"""Prediction of the change in precursor fractions at fixed periodic centers."""

import sys
import numpy as np
import pandas as pd
import torch
from tools.dynamics.mapping import split_files, labels, extract, fit_stats, ridge, auc
from tools.dynamics.evaluate import restore_pair, save
from tools.dynamics.fit import ROOT, SEEDS
from fibwm import timing


def changes(a, b, x, y, w):
    # Compare spatial contrasts. Changes of the global fraction cannot yield skill here.
    w = w / w.sum()
    delta = b - a
    delta = delta - w @ delta
    pred = y - x
    pred = pred - w @ pred
    loss = w @ (delta - pred) ** 2
    zero = w @ delta**2
    return dict(
        loss=loss,
        persistence=zero,
        skill=1 - loss / max(zero, 1.0e-10),
        alignment=(w * delta) @ pred / np.sqrt(max(1.0e-15, zero * (w @ pred**2))),
    )


def probe(rows, f):
    idx = {(r["parent"], r["point"]): i for i, r in enumerate(rows)}
    samples = []
    for material in ("Ni", "Al"):
        for fold in range(4):
            beta = ridge(
                [
                    fit_stats(v["decode"], r["mass"][2], r["mass"][0])
                    for r, v in zip(rows, f)
                    if r["material"] == material and r["fold"] != fold and r["point"] == "start"
                ]
            )
            for i, r in enumerate(rows):
                if r["point"] != "lead" or r["fold"] != fold or r["material"] != material:
                    continue
                j = idx[r["parent"], "core"]
                near, far, p, q = rows[j]["aux"]
                a, b = r["mass"], rows[j]["mass"]
                first = a[2] / a[0].clip(min=1.0e-7)
                final = b[2] / b[0].clip(min=1.0e-7)
                x = f[i]["decode"] @ beta
                forecasts = f[i]["pred"] @ beta
                overlap = np.minimum(a[0], b[0])
                for name, y in [
                    ("copy", x),
                    ("ensemble", forecasts.mean(0)),
                    ("observed", f[j]["decode"] @ beta),
                    *(("rollout", v) for v in forecasts),
                ]:
                    for region, w, yes, no in [
                        ("shell", overlap * near / b[0].clip(min=1.0e-7), p, near - p),
                        ("far", overlap * far / b[0].clip(min=1.0e-7), q, far - q),
                        ("whole", overlap, b[2], b[0] - b[2]),
                    ]:
                        if w.sum() < 1:
                            continue
                        samples.append(
                            dict(
                                material=material,
                                temperature=r["temperature"],
                                parent=r["parent"],
                                region=region,
                                source=name,
                                auc=auc(y, yes, no),
                                shell_auc=auc(y, near, far),
                                **changes(first, final, x, y, w),
                                **timing(16, 16),
                            )
                        )
    return pd.DataFrame(samples)


@torch.inference_mode()
def run():
    frames = split_files()
    truth = labels(frames)
    for name in sys.argv[1:]:
        for seed in SEEDS:
            dest = ROOT / "changes" / f"{name}-{seed}.csv.gz"
            if dest.exists():
                continue
            f = extract(restore_pair(name, seed), frames)
            save(probe(truth, f).assign(mode=name, fit=seed), dest)
            print("CHANGES", name, seed, flush=True)


if __name__ == "__main__":
    torch.cuda.set_per_process_memory_fraction(0.29)
    run()
