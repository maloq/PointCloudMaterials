"""Unified Ni evaluation exports and workflow comparison dispatcher."""
from collections import defaultdict

from ..config import root, write_json, write_table
from .kinetics import evaluate_kinetics
from .preordering import (
    analyse_preordering,
    compare_preordering,
    generate_preordering,
    preordering_entries,
    preordering_verdicts,
    prepare_preordering_reference,
    score_preordering,
)
from .statistics import Ancestors, compare_tables, estimate, paired_source_diff, read_csv_rows, selected_rows, source_values
from .trajectory import evaluate_diagnostics, evaluate_native, evaluate_ordering, evaluate_response

NATIVE_SCOPES = ('method', 'regime', 'subset', 'metric', 'feature', 'horizon_ps', 'lag_ps')
VALIDITY_SCOPES = ('method', 'regime', 'horizon_ps', 'metric')


def compare_workflow(c, *, workflow, family, load_fn=None):
    if workflow == 'preordering':
        return compare_preordering(c, family=family)

    out = root(c) / 'analyses/comparison'
    treatment_key = dict(kinetic='kind', spatial='scale').get(workflow, 'treatment')
    tables = ['retention', 'trajectory', 'latent_spectrum']
    table_scopes = dict(retention=NATIVE_SCOPES, trajectory=NATIVE_SCOPES)
    cohorts = None

    if workflow in ('latent_flow', 'validation'):
        tables.append('validity')
        table_scopes['validity'] = VALIDITY_SCOPES
    if workflow == 'validation' and load_fn is not None:
        _, bank = load_fn(c, c['arms'][0])
        cohorts = {r['ancestor']: r['source_cohort'] for r in bank['rows']}

    compare_tables(
        c, out, family=family, treatment_key=treatment_key,
        tables=tables, table_scopes=table_scopes, cohorts=cohorts,
    )

    if workflow == 'validation':
        method_arms = list(c.get('reference_arms', [])) + [a for a in c['arms'] if a.get('stages') == ['representation']]
        for prefix, arms in (('kinetics_', method_arms), ('diagnostics', c['arms'])):
            grouped = defaultdict(list)
            for arm in arms:
                for path in (root(c) / 'analyses' / arm['name'] / 'tables').glob(f'{prefix}*.csv'):
                    if path.stem.endswith('_sources'):
                        continue
                    grouped[path.stem].extend(
                        dict(row, treatment=arm['treatment'], seed=arm['seed']) for row in read_csv_rows(path)
                    )
            for name, rows in grouped.items():
                write_table(rows, out, f'{name}_individual')

    write_json(out / 'technical/complete.json', dict(state='complete', workflow=workflow))
    return True


__all__ = [
    'Ancestors', 'compare_preordering', 'compare_tables', 'compare_workflow',
    'estimate', 'evaluate_diagnostics', 'evaluate_kinetics', 'evaluate_native',
    'evaluate_ordering', 'evaluate_response', 'generate_preordering',
    'paired_source_diff', 'preordering_entries', 'preordering_verdicts',
    'prepare_preordering_reference', 'score_preordering', 'selected_rows',
    'source_values',
]
