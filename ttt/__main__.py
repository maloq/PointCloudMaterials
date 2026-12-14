"""python -m ttt {fit,evaluate} --help"""

import argparse
import torch
from .evaluate import evaluate
from .meter import fit


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="action", required=True)
    train = sub.add_parser("fit")
    train.add_argument("--iterations", type=int, default=600)
    test = sub.add_parser("evaluate")
    test.add_argument("weights")
    test.add_argument("meter")
    test.add_argument("--draws", type=int, default=8)
    test.add_argument("--collective")
    for cmd in (train, test):
        cmd.add_argument("paths", nargs="+", help="fields.npz files with adjacent labels.npz")
        cmd.add_argument("-o", required=True)
        cmd.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    if args.action == "fit":
        fit(args.paths, args.o, device=args.device, iterations=args.iterations)
    else:
        evaluate(
            args.weights,
            args.meter,
            args.paths,
            args.o,
            device=args.device,
            draws=args.draws,
            collective_path=args.collective,
        )


if __name__ == "__main__":
    main()
