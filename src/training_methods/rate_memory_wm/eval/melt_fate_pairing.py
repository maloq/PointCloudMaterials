"""Does a forecast from the right nucleus predict its fate better than other similar-sized nuclei?"""

import argparse
import numpy as np

from src.experiment_runner.metric_docs import write_metric_rows
from src.runtime.config import load_config
from src.runtime.paths import resolve_path
from .lj_force_match import sample_dist


def scores(pred, md):
    # Row i is the MD outcome, column j the ensemble launched from parent j.
    cross = np.abs(md[:, None, :, None, :] - pred[None, :, None, :, :]).mean(
        axis=(2, 3, 4)
    )
    return cross - 0.5 * sample_dist(pred).mean(-1)[None, :]


def compare(d, mass_rank, boot):
    n = len(d)
    same_quarter = mass_rank[:, None] == mass_rank[None, :]
    donors = same_quarter & ~np.eye(n, dtype=bool)

    # Cluster resampling retains all observations from each parent and removes self matches.
    # A parent drawn alone in its group has no comparator in that resample.
    def summary(w):
        numerator = w @ np.where(donors, d, 0).T
        denom = w @ donors.T
        valid_w = w * (denom > 0)
        wrong = (numerator / np.maximum(denom, 1) * valid_w).sum(-1) / valid_w.sum(-1)
        paired = (valid_w * np.diag(d)).sum(-1) / valid_w.sum(-1)
        return paired, wrong

    paired, wrong = summary(np.ones((1, n)))
    a, b = summary(boot)
    lo, hi = np.quantile(a - b, [0.025, 0.975])
    return dict(
        matched=paired.item(),
        other_parent=wrong.item(),
        difference=(paired - wrong).item(),
        low95=lo,
        high95=hi,
    )


def report():
    cfg = load_config("configs/training/rmwm_lj3d_spatial_diffusion.yaml")
    base = resolve_path(cfg["output"]) / "analyses"
    rows = []
    for model in ("force-matched", "coordinate-matched"):
        for band in ("small", "medium"):
            with np.load(
                base / model / "fates/technical" / (band + "-descendants.npz")
            ) as f:
                md, pred = (f[k + "_mass"].astype("f8") for k in ("MD", "model"))
            initial = md[:, 0, 0]
            np.testing.assert_allclose(pred[:, :, 0], md[:, :, 0], atol=1e-3, rtol=0)
            ranks = (
                np.argsort(np.argsort(initial, kind="stable"), kind="stable")
                * 4
                // len(initial)
            )
            draws = np.random.default_rng(271126801).multinomial(
                len(initial), np.full(len(initial), 1 / len(initial)), size=4000
            )
            p, y = (x[:, :, 1:] / x[:, :, :1] for x in (pred, md))
            for name, a, b in [
                ("fractional_mass_change", p - 1, y - 1),
                ("shrink", p < 1, y < 1),
                ("growth_1.5", p > 1.5, y > 1.5),
            ]:
                d = scores(a.astype("f8"), b.astype("f8"))
                rows.append(
                    dict(
                        model=model,
                        band=band,
                        outcome=name,
                        parents=len(initial),
                        **compare(d, ranks, draws),
                    )
                )
    write_metric_rows(
        rows, base / "fate-pairing", family="lj_fate_pairing", name="pairing"
    )


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    report()
