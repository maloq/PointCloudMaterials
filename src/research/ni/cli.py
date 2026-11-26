"""Single CLI entrypoint for all Ni workflows using the minimal src.runtime backends."""
import argparse
import sys

import torch

from src.runtime.backend import Job, get_backend
from .config import read, resolve, root
from .workflows import MODULE, build_tasks, prepare_workflow, run_stage_action

STAGES = (
    'prepare', 'launch', 'annotate', 'collect', 'assemble',
    'train', 'evaluate', 'rare', 'response', 'diagnostics', 'kinetics',
    'generate', 'score', 'compare',
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=STAGES)
    parser.add_argument('--config', required=True)
    parser.add_argument('--name')
    parser.add_argument('--deadline', type=float, default=float('inf'))
    args = parser.parse_args(argv)

    c = resolve(read(args.config))
    torch.set_num_threads(int(c['runtime']['torch_threads']))

    if args.stage == 'launch':
        prepare_workflow(c)
        backend = get_backend(c)
        rt = c['runtime']
        devices = list(rt.get('local_devices', []))
        handles = []
        for idx, task in enumerate(build_tasks(c)):
            if task.done or not task.ready:
                continue
            cmd = [sys.executable, '-u', '-m', MODULE, task.stage, '--config', args.config, '--name', task.name]
            handles.append(backend.submit(Job(
                name=f'{task.stage}-{task.name}',
                cmd=cmd,
                log_path=root(c) / 'logs' / f'{task.stage}-{task.name}.log',
                gpus=1 if rt.get('gres') else 0,
                cpus=int(rt['cpus']),
                mem=str(rt['mem']),
                time=f"{int(rt['hours']):02d}:00:00",
                partition=str(rt['partitions']),
                device=str(devices[idx % len(devices)]) if devices else None,
            )))
        codes = backend.wait(handles)
        if any(rc != 0 for rc in codes.values()):
            sys.exit(1)
        return

    done = run_stage_action(c, args.stage, name=args.name, deadline=args.deadline)
    if not done:
        sys.exit(75)


if __name__ == '__main__':
    main()
