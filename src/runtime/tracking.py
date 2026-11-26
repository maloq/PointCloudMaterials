"""Extensible metric tracking plugin interface (Null, JSONL, W&B, Composite)."""
from abc import ABC, abstractmethod
import json
from pathlib import Path


class Tracker(ABC):
    @abstractmethod
    def log(self, metrics: dict, step: int | None = None) -> None: ...

    def summary(self, data: dict) -> None:
        pass

    def close(self) -> None:
        pass

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


class NullTracker(Tracker):
    def log(self, metrics: dict, step: int | None = None) -> None:
        pass


class JsonlTracker(Tracker):
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._stream = self.path.open('a')

    def log(self, metrics: dict, step: int | None = None) -> None:
        row = dict(metrics)
        if step is not None:
            row['step'] = step
        self._stream.write(json.dumps(row, default=str) + '\n')
        self._stream.flush()

    def summary(self, data: dict) -> None:
        (self.path.with_name('summary.json')).write_text(json.dumps(data, indent=2, default=str) + '\n')

    def close(self) -> None:
        self._stream.close()


class WandbTracker(Tracker):
    def __init__(self, *, project, entity=None, name=None, group=None, config=None,
                 dir=None, mode='online', run_id=None):
        import wandb
        self._run = wandb.init(
            project=project, entity=entity, name=name, group=group,
            config=config, dir=str(dir) if dir else None, mode=mode,
            id=run_id, resume='allow' if run_id else None,
        )

    def log(self, metrics: dict, step: int | None = None) -> None:
        self._run.log(metrics, step=step)

    def summary(self, data: dict) -> None:
        self._run.summary.update(data)

    def close(self) -> None:
        self._run.finish()


class CompositeTracker(Tracker):
    def __init__(self, trackers: list[Tracker]):
        self.trackers = trackers

    def log(self, metrics: dict, step: int | None = None) -> None:
        for t in self.trackers:
            t.log(metrics, step=step)

    def summary(self, data: dict) -> None:
        for t in self.trackers:
            t.summary(data)

    def close(self) -> None:
        for t in self.trackers:
            t.close()


TRACKERS: dict[str, type[Tracker]] = {
    'none': NullTracker,
    'jsonl': JsonlTracker,
    'wandb': WandbTracker,
}


def register_tracker(name: str, cls: type[Tracker]):
    TRACKERS[name] = cls


def make_tracker(cfg: dict, *, output_dir=None, name=None, run_id=None) -> Tracker:
    """Build a tracker from `cfg['tracking']` (or legacy `cfg['wandb']`)."""
    tcfg = cfg.get('tracking')
    if tcfg is None:
        w = cfg.get('wandb', {})
        if not w or w.get('mode') == 'disabled':
            return JsonlTracker(Path(output_dir) / 'metrics.jsonl') if output_dir else NullTracker()
        trackers: list[Tracker] = []
        if output_dir:
            trackers.append(JsonlTracker(Path(output_dir) / 'metrics.jsonl'))
        trackers.append(WandbTracker(
            project=w['project'], entity=w.get('entity'), name=name,
            group=cfg.get('protocol'), config=cfg, dir=output_dir,
            mode=w.get('mode', 'online'), run_id=run_id,
        ))
        return CompositeTracker(trackers) if len(trackers) > 1 else trackers[0]

    backends = tcfg if isinstance(tcfg, list) else [tcfg]
    built = []
    for item in backends:
        kind = item.get('kind', 'none') if isinstance(item, dict) else str(item)
        if kind == 'none':
            continue
        if kind == 'jsonl':
            p = item.get('path') if isinstance(item, dict) else None
            built.append(JsonlTracker(p or (Path(output_dir) / 'metrics.jsonl')))
        elif kind == 'wandb':
            built.append(WandbTracker(
                project=item['project'], entity=item.get('entity'),
                name=name or item.get('name'), group=item.get('group', cfg.get('protocol')),
                config=cfg, dir=output_dir, mode=item.get('mode', 'online'), run_id=run_id,
            ))
        else:
            kwargs = {k: v for k, v in item.items() if k != 'kind'} if isinstance(item, dict) else {}
            built.append(TRACKERS[kind](**kwargs))
    if not built:
        return NullTracker()
    return built[0] if len(built) == 1 else CompositeTracker(built)
