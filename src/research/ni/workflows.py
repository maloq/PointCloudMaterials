"""Declarative workflow task graphs and stage dispatch for all Ni experiments."""
from dataclasses import dataclass
from pathlib import Path

from .config import cache, read, resolve_path, root, write_json


@dataclass(frozen=True)
class Task:
    name: str
    stage: str
    marker: str
    folder: Path
    ready: bool = True

    @property
    def done(self):
        return (self.folder / self.marker).exists()

    @property
    def failed(self):
        return (self.folder / f'{self.stage}-failed.json').exists()

MODULE = 'src.research.ni.cli'

FAMILIES = dict(
    kinetic='ni_kinetic_latent',
    spatial='ni_spatial_scales',
    latent_flow='ni_latent_flow',
    validation='ni_latent_validation',
    ordering='ni_ordering_flow',
    preordering='ni_preordering',
)

JOB_PREFIXES = dict(
    kinetic='ni-kinetic',
    spatial='ni-scales',
    latent_flow='ni-flow',
    validation='ni-valid',
    ordering='ni-order',
    preordering='ni-preorder',
)


def detect_workflow(c):
    if 'workflow' in c:
        return c['workflow']
    if 'sources' in c and 'reference_config' in c:
        return 'preordering'
    if 'parent_run' in c and 'teacher_config' in c:
        return 'ordering'
    if 'spatial_run' in c:
        return 'latent_flow'
    if 'base_run' in c:
        return 'spatial'
    return 'kinetic'


def metric_family(c):
    return c.get('metric_family', FAMILIES[detect_workflow(c)])


def prepare_workflow(c):
    wf = detect_workflow(c)
    if wf == 'kinetic':
        from .data.bank import prepare_native
        return prepare_native(c)
    if wf == 'spatial':
        from .data.bank import prepare_spatial
        return prepare_spatial(c)
    if wf in ('latent_flow', 'validation'):
        from .data.bank import prepare_flow
        return prepare_flow(c)
    if wf == 'ordering':
        from .data.bank import prepare_ordering
        return prepare_ordering(c)
    from .eval.preordering import prepare_preordering_reference
    return prepare_preordering_reference(c)


def build_tasks(c):
    """Return ordered list of declarative Tasks including `compare` as a first-class Task."""
    wf = detect_workflow(c)
    out = root(c)
    tech = out / 'technical'
    tasks = []

    if wf == 'kinetic':
        labels_ready = (tech / 'labels-complete.json').exists()
        tasks.append(Task('annotations', 'annotate', 'annotation-complete.json',
                          out / 'analyses/annotations/technical', ready=True))
        for arm in c['arms']:
            folder = out / 'analyses' / arm['name'] / 'technical'
            tasks.append(Task(arm['name'], 'train', 'complete.json', folder, ready=True))
            tasks.append(Task(arm['name'], 'evaluate', 'evaluation-complete.json', folder,
                              ready=(folder / 'complete.json').exists() and labels_ready))

    elif wf == 'spatial':
        p = read(tech / 'plan.json')
        for arm in c['arms']:
            if arm['scale'] == 'local':
                tasks.append(Task(arm['name'], 'train', 'complete.json',
                                  out / 'analyses' / arm['name'] / 'technical', ready=True))
        for job in p['context_jobs']:
            tasks.append(Task(job['key'], 'collect', 'collected.json',
                              tech / 'collection' / job['key'], ready=True))
        collected = all((cache(c) / 'context-sources' / j['key'] / 'complete.json').exists() for j in p['context_jobs'])
        tasks.append(Task('assembly', 'assemble', 'assembled.json', tech / 'assembly', ready=collected))
        ctx_ready = (tech / 'context-complete.json').exists()
        lbl_ready = (resolve_path(c['base_run']) / 'technical/labels-complete.json').exists()
        for arm in c['arms']:
            folder = out / 'analyses' / arm['name'] / 'technical'
            if arm['scale'] != 'local':
                tasks.append(Task(arm['name'], 'train', 'complete.json', folder, ready=ctx_ready))
        for arm in c['arms']:
            folder = out / 'analyses' / arm['name'] / 'technical'
            tasks.append(Task(arm['name'], 'evaluate', 'evaluation-complete.json', folder,
                              ready=(folder / 'complete.json').exists() and lbl_ready))

    elif wf == 'latent_flow':
        for arm in c['arms']:
            folder = out / 'analyses' / arm['name'] / 'technical'
            tasks.append(Task(arm['name'], 'train', 'complete.json', folder, ready=True))
            tasks.append(Task(arm['name'], 'evaluate', 'flow-evaluation-complete.json', folder,
                              ready=(folder / 'complete.json').exists()))

    elif wf == 'validation':
        for arm in c['arms']:
            tasks.append(Task(arm['name'], 'train', 'complete.json',
                              out / 'analyses' / arm['name'] / 'technical', ready=True))
        for arm in c.get('reference_arms', []):
            tasks.append(Task(arm['name'], 'kinetics', 'kinetics-complete.json',
                              out / 'analyses' / arm['name'] / 'technical', ready=True))
        for arm in c['arms']:
            folder = out / 'analyses' / arm['name'] / 'technical'
            trained = (folder / 'complete.json').exists()
            if arm.get('stages') == ['representation']:
                tasks.append(Task(arm['name'], 'kinetics', 'kinetics-complete.json', folder, ready=trained))
            else:
                tasks.append(Task(arm['name'], 'diagnostics', 'diagnostics-complete.json', folder, ready=trained))
                tasks.append(Task(arm['name'], 'evaluate', 'flow-evaluation-complete.json', folder, ready=trained))

    elif wf == 'ordering':
        p = read(tech / 'plan.json')
        assembled = (out / 'analyses/assemble/technical/complete.json').exists()
        for arm in c['arms']:
            if arm['treatment'] == 'local4':
                tasks.append(Task(arm['name'], 'train', 'complete.json',
                                  out / 'analyses' / arm['name'] / 'technical', ready=True))
        for job in p['jobs']:
            tasks.append(Task(f"collect-{job['key']}", 'collect', 'complete.json',
                              out / 'analyses' / f"collect-{job['key']}" / 'technical', ready=True))
        collected = all((out / 'analyses' / f"collect-{j['key']}" / 'technical/complete.json').exists() for j in p['jobs'])
        tasks.append(Task('assemble', 'assemble', 'complete.json',
                          out / 'analyses/assemble/technical', ready=collected))
        for arm in c['arms']:
            if arm['treatment'] != 'local4':
                tasks.append(Task(arm['name'], 'train', 'complete.json',
                                  out / 'analyses' / arm['name'] / 'technical', ready=assembled))
        for arm in c['arms']:
            folder = out / 'analyses' / arm['name'] / 'technical'
            trained = (folder / 'complete.json').exists()
            if arm.get('teacher', 'none') != 'none':
                tasks.append(Task(arm['name'], 'response', 'response-complete.json', folder, ready=trained))
            tasks.append(Task(arm['name'], 'evaluate', 'evaluation-complete.json', folder, ready=trained))
            tasks.append(Task(arm['name'], 'rare', 'rare-complete.json', folder, ready=trained))

    elif wf == 'preordering':
        from .eval.preordering import preordering_entries
        for entry in preordering_entries(c):
            folder = out / 'analyses' / entry['tag'] / 'technical'
            tasks.append(Task(entry['tag'], 'generate', 'generate-complete.json', folder, ready=True))
            tasks.append(Task(entry['tag'], 'score', 'score-complete.json', folder,
                              ready=(folder / 'generate-complete.json').exists()))

    all_done_or_failed = all(t.done or t.failed for t in tasks)
    tasks.append(Task('comparison', 'compare', 'complete.json',
                      out / 'analyses/comparison/technical', ready=all_done_or_failed))
    return tasks


def run_stage_action(c, stage, *, name=None, deadline=float('inf')):
    """Execute one single stage action cleanly and return True (done) or False (paused)."""
    wf = detect_workflow(c)
    family = metric_family(c)

    if stage == 'prepare':
        prepare_workflow(c)
        return True

    if stage == 'annotate':
        from .data.annotations import annotate_native
        done = annotate_native(c, deadline)
        if done:
            write_json(root(c) / 'analyses/annotations/technical/annotation-complete.json', dict(state='complete'))
        return done

    if stage == 'collect':
        if wf == 'spatial':
            from .data.bank import collect_spatial_source
            done = collect_spatial_source(c, name, deadline=deadline)
            if done:
                write_json(root(c) / 'technical/collection' / name / 'collected.json', dict(state='complete'))
            return done
        from .data.bank import collect_ordering_source
        return collect_ordering_source(c, name.removeprefix('collect-'), deadline=deadline)

    if stage == 'assemble':
        if wf == 'spatial':
            from .data.bank import assemble_spatial
            assemble_spatial(c)
            write_json(root(c) / 'technical/assembly/assembled.json', dict(state='complete'))
            return True
        from .data.bank import assemble_ordering
        return assemble_ordering(c)

    if stage == 'compare':
        from .data.bank import load_flow
        from .eval import compare_workflow
        return compare_workflow(c, workflow=wf, family=family, load_fn=load_flow if wf == 'validation' else None)

    if wf == 'preordering':
        from .eval.preordering import generate_preordering, preordering_entries, score_preordering
        entry = next(e for e in preordering_entries(c) if e['tag'] == name)
        return generate_preordering(c, entry, deadline) if stage == 'generate' else score_preordering(c, entry, deadline)

    arm = next(a for a in [*c['arms'], *c.get('reference_arms', [])] if a['name'] == name)

    from .data.bank import load_flow, load_native, load_ordering, load_spatial
    loader = dict(
        kinetic=load_native, spatial=load_spatial,
        latent_flow=load_flow, validation=load_flow, ordering=load_ordering,
    )[wf]

    if stage == 'train':
        from .train.engine import fit_arm
        mode = dict(kinetic='transition', spatial='transition', ordering='replacement').get(wf, 'sequence')
        return fit_arm(c, arm, deadline, load_fn=loader, family=family, sampling_mode=mode, run_prefix=JOB_PREFIXES[wf])

    if stage == 'evaluate':
        if wf == 'ordering':
            from .eval.trajectory import evaluate_ordering
            return evaluate_ordering(c, arm, deadline, load_fn=loader, family=family, rare=False)
        from .eval.trajectory import evaluate_native
        return evaluate_native(
            c, arm, deadline, load_fn=loader, family=family,
            include_validity=wf in ('latent_flow', 'validation'),
            include_joint_validity=wf == 'validation',
        )

    if stage == 'rare':
        from .eval.trajectory import evaluate_ordering
        return evaluate_ordering(c, arm, deadline, load_fn=loader, family=family, rare=True)

    if stage == 'response':
        from .eval.trajectory import evaluate_response
        return evaluate_response(c, arm, deadline, load_fn=loader, family=family)

    if stage == 'diagnostics':
        from .eval.trajectory import evaluate_diagnostics
        return evaluate_diagnostics(c, arm, deadline, load_fn=loader, family=family)

    if stage == 'kinetics':
        from .eval.kinetics import evaluate_kinetics
        from .train.engine import load_fitted
        if arm.get('stages') == ['representation']:
            return evaluate_kinetics(
                c, arm, deadline, load_fn=load_flow,
                fitted_fn=lambda cfg, a: load_fitted(cfg, a, load_fn=load_flow),
                family=family,
            )
        prev_cfg = read(resolve_path(c['reference_run']) / 'technical/plan.json')['config']
        orig = arm['reference_arm']
        return evaluate_kinetics(
            c, arm, deadline,
            load_fn=lambda _c, _a: load_flow(prev_cfg, orig),
            fitted_fn=lambda _c, _a: load_fitted(prev_cfg, orig, load_fn=load_flow),
            family=family,
        )

    raise ValueError(f'Unknown Ni stage: {stage}')
