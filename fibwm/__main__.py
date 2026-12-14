"""python -m fibwm {prepare,train,rollout} --help"""

import argparse
from .data import prepare, read_md
from .fields import PITCH


def main():
    p = argparse.ArgumentParser(description="Spherical Tri-IB")
    sub = p.add_subparsers(dest="action", required=True)
    data = sub.add_parser("prepare")
    data.add_argument("md")
    data.add_argument("--start", type=int, default=0)
    data.add_argument("--history", type=int, default=16)
    data.add_argument("--forecast", type=int, default=16)
    data.add_argument("--windows", type=int, default=1)
    data.add_argument("--pitch", type=float, default=PITCH, help="target sphere spacing in r0")
    fit = sub.add_parser("train")
    fit.add_argument("inputs", nargs="+")
    fit.add_argument("--batch", type=int, default=4)
    fit.add_argument("--plan", nargs="+", default=["16x240"], help="steps x updates per stage")
    fit.add_argument(
        "--beta", type=float, nargs=3, metavar=("STATE", "ENV", "OP"), default=[1e-4, 1e-3, 1e-4]
    )
    fit.add_argument("--no-memory", action="store_true")
    fit.add_argument("--reference", choices=["independent", "persistence"], default="independent")
    fit.add_argument("--memory-ps", type=float, default=4.0)
    fit.add_argument("--interaction-r0", type=float, default=3.6)
    fit.add_argument("--noise-r0", type=float, default=2.8)
    fit.add_argument("--noise-mix", type=float, default=0.75)
    fit.add_argument("--lr", type=float, default=0.002)
    fit.add_argument("--distribution-weight", type=float, default=0.0)
    sim = sub.add_parser("rollout")
    sim.add_argument("weights")
    sim.add_argument("cache")
    sim.add_argument("--steps", type=int, required=True)
    sim.add_argument("--collective")
    sim.add_argument("--draws", type=int, default=1)
    sim.add_argument("--window", type=int, default=0)
    for cmd in (fit, sim):
        cmd.add_argument("--device")
        cmd.add_argument("--seed", type=int, default=42)
    for cmd in (data, fit, sim):
        cmd.add_argument("-o", "--output", required=True)
    a = p.parse_args()
    if a.action == "prepare":
        prepare(
            read_md(a.md),
            a.output,
            start=a.start,
            history=a.history,
            forecast=a.forecast,
            windows=a.windows,
            pitch=a.pitch,
        )
        return
    import torch

    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if a.action == "train":
        from .train import Config, Beta, train

        cfg = Config(
            memory=not a.no_memory,
            memory_ps=a.memory_ps,
            reference=a.reference,
            interaction_r0=a.interaction_r0,
            noise_r0=a.noise_r0,
            noise_mix=a.noise_mix,
        )
        plan = []
        for stage in a.plan:
            k, n = stage.lower().split("x")
            plan.append((int(k), int(n)))
        train(
            a.inputs,
            a.output,
            cfg=cfg,
            beta=Beta(*a.beta),
            plan=plan,
            batch=a.batch,
            lr=a.lr,
            distribution_weight=a.distribution_weight,
            seed=a.seed,
            device=device,
        )
    else:
        from .simulate import predict

        predict(
            a.weights,
            a.cache,
            a.output,
            steps=a.steps,
            draws=a.draws,
            window=a.window,
            collective_path=a.collective,
            seed=a.seed,
            device=device,
        )


if __name__ == "__main__":
    main()
