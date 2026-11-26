#!/usr/bin/env python3
"""Config-driven experiment launcher over pluggable runtime backends (local / slurm)."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.runtime.runner import run_config


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--backend', choices=('local', 'slurm'))
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--no-wait', action='store_true')
    args = parser.parse_args(argv)
    overrides = {}
    if args.backend:
        overrides.setdefault('runtime', {})['backend'] = args.backend
    if args.dry_run:
        overrides.setdefault('runtime', {})['dry_run'] = True
    handles, codes = run_config(args.config, overrides=overrides or None, wait=not args.no_wait)
    for h in handles:
        print(f'{h.name}: backend={h.backend} id={h.job_id} rc={codes.get(h.name, "submitted")}', flush=True)
    if any(rc != 0 for rc in codes.values()):
        sys.exit(1)


if __name__ == '__main__':
    main()
