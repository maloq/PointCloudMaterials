"""Minimal project CLI: doctor, paths, check (ruff + python syntax + config syntax)."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import yaml

from .paths import REPO, machine


def check():
    subprocess.run([sys.executable, '-m', 'ruff', 'check', 'src', 'scripts'], cwd=REPO, check=True)
    py_count = 0
    for root_name in ('src', 'scripts'):
        for p in sorted((REPO / root_name).rglob('*.py')):
            if '__pycache__' in p.parts:
                continue
            compile(p.read_text(encoding='utf-8'), str(p), 'exec')
            py_count += 1
    json_count = yaml_count = 0
    for p in sorted((REPO / 'configs').rglob('*')):
        if not p.is_file():
            continue
        if p.suffix == '.json':
            json.loads(p.read_text(encoding='utf-8'))
            json_count += 1
        elif p.suffix in ('.yaml', '.yml'):
            yaml.safe_load(p.read_text(encoding='utf-8'))
            yaml_count += 1
    result = dict(ok=True, python_files=py_count, json_configs=json_count, yaml_configs=yaml_count)
    print(json.dumps(result, indent=2))
    return result


def doctor():
    import numpy
    import torch
    info = dict(
        python=sys.version.split()[0],
        torch=torch.__version__,
        cuda=torch.cuda.is_available(),
        gpu_count=torch.cuda.device_count() if torch.cuda.is_available() else 0,
        numpy=numpy.__version__,
        roots=machine()['roots'],
    )
    print(json.dumps(info, indent=2))
    return info


def main(argv=None):
    parser = argparse.ArgumentParser(description='PointCloudMaterials project utilities')
    parser.add_argument('command', choices=('doctor', 'paths', 'check'))
    args = parser.parse_args(argv)
    if args.command == 'doctor':
        doctor()
    elif args.command == 'paths':
        print(json.dumps(machine(), indent=2))
    else:
        check()


if __name__ == '__main__':
    main()
