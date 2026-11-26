"""Ancestor-level resampling, paired treatment contrasts, and unified table comparison."""
from collections import defaultdict
import csv
import hashlib

import numpy as np

from ..config import root, write_table


def selected_rows(bank, count, seed):
    """Outcome-independent fixed panel, at most `count` rows per (ancestor, regime)."""
    groups = defaultdict(list)
    for i in bank['test_rows']:
        row = bank['rows'][i]
        groups[row['ancestor'], row['regime']].append(int(i))
    chosen = []
    for key in sorted(groups):
        ranked = sorted(
            groups[key],
            key=lambda i: hashlib.sha256(f"{seed}/{bank['rows'][i]['id']}".encode()).hexdigest(),
        )
        chosen.extend(ranked[:count])
    return np.array(chosen, dtype=np.int64)


def source_values(values, ancestors):
    values = np.asarray(values)
    ancestors = np.asarray(ancestors)
    unique = np.unique(ancestors)
    return unique, np.array([values[ancestors == key].mean(axis=0) for key in unique])


def estimate(values, ancestors, seed, bootstrap, *, ci_quantiles=(0.025, 0.975), allow_undefined=False):
    keys, means = source_values(values, ancestors)
    valid = np.isfinite(means)
    if not valid.all() and not allow_undefined:
        return dict(value=None, lo=None, hi=None, ancestors=len(keys))
    keys, means = keys[valid], means[valid]
    if not len(means):
        return dict(value=None, lo=None, hi=None, ancestors=0)
    draw = np.random.default_rng(seed).integers(len(means), size=(bootstrap, len(means)))
    lo, hi = np.quantile(means[draw].mean(1), ci_quantiles)
    return dict(value=float(means.mean()), lo=float(lo), hi=float(hi), ancestors=len(keys))


class Ancestors:
    """Whole-source bootstrap reusing identical draws across methods and seeds."""

    def __init__(self, ancestors, bootstrap, seed, *, ci_quantiles=(0.025, 0.975)):
        self.keys, self.index = np.unique(np.asarray(ancestors), return_inverse=True)
        self.ci_quantiles = tuple(ci_quantiles)
        self.draws = np.random.default_rng(seed).integers(len(self.keys), size=(bootstrap, len(self.keys)))

    def sums(self, values):
        values = np.asarray(values, dtype=np.float64)
        out = np.zeros((len(self.keys),) + values.shape[1:])
        np.add.at(out, self.index, values)
        return out

    def means(self, values):
        counts = np.bincount(self.index, minlength=len(self.keys)).reshape((-1,) + (1,) * (np.ndim(values) - 1))
        return self.sums(values) / counts

    def _interval(self, value, boot):
        if not np.isfinite(value) or not np.isfinite(boot).all():
            return dict(value=None, lo=None, hi=None, ancestors=len(self.keys))
        lo, hi = np.quantile(boot, self.ci_quantiles, axis=0)
        return dict(value=float(value), lo=float(lo), hi=float(hi), ancestors=len(self.keys))

    def mean(self, values):
        m = self.means(values)
        return self._interval(m.mean(0), m[self.draws].mean(1))

    def ratio(self, numerator, denominator):
        a, b = self.sums(numerator), self.sums(denominator)
        return self._interval(a.sum(0) / b.sum(0), a[self.draws].sum(1) / b[self.draws].sum(1))

    def skill(self, errors, reference):
        a, b = self.means(errors), self.means(reference)
        return self._interval(1.0 - a.mean(0) / b.mean(0), 1.0 - a[self.draws].mean(1) / b[self.draws].mean(1))

    def difference(self, left, right):
        return self.mean(np.asarray(left, dtype=np.float64) - np.asarray(right, dtype=np.float64))

    def correlation(self, x, y, y_square=None):
        x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
        yy = y * y if y_square is None else np.asarray(y_square, np.float64)
        s = self.sums(np.stack((np.ones_like(x), x, y, x * x, yy, x * y), -1))

        def _corr(t):
            n, sx, sy, sxx, syy, sxy = np.moveaxis(t, -1, 0)
            return (sxy / n - sx * sy / n**2) / np.sqrt((sxx / n - (sx / n)**2) * (syy / n - (sy / n)**2))

        return self._interval(_corr(s.sum(0)), _corr(s[self.draws].sum(1)))


def read_csv_rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def paired_source_diff(left, right, seeds, bootstrap, seed, *, ci_quantiles=(0.025, 0.975)):
    """Mean matched-seed difference with whole-source bootstrap uncertainty."""
    available = [s for s in seeds if s in left and s in right]
    if not available:
        return None
    sources = sorted(left[available[0]])
    values = np.asarray([[left[s][src] - right[s][src] for src in sources] for s in available], dtype=float)
    missing = int((~np.isfinite(values)).any(0).sum())
    base = dict(
        seeds=len(available),
        configured_seeds=len(seeds),
        matched_seeds=','.join(map(str, available)),
        sources=len(sources),
        nonfinite_sources=missing,
    )
    if missing:
        return dict(base, difference=None, lower95=None, upper95=None, seed_sd=None, status='undefined_source_values')
    source_mean = values.mean(0)
    draw = np.random.default_rng(seed).integers(len(sources), size=(bootstrap, len(sources)))
    lo, hi = np.quantile(source_mean[draw].mean(1), ci_quantiles)
    return dict(
        base,
        difference=float(source_mean.mean()),
        lower95=float(lo),
        upper95=float(hi),
        seed_sd=float(values.mean(1).std()),
        status='complete' if len(available) == len(seeds) else 'partial_seeds',
    )


def compare_tables(
    c,
    out,
    *,
    family,
    treatment_key,
    tables,
    table_scopes,
    cohorts=None,
):
    """Unified individual & matched-seed paired comparisons across treatments and optional cohorts."""
    arms = c['arms']
    arm_names = {(arm[treatment_key], arm['seed']): arm['name'] for arm in arms}
    ci_q = tuple(c['evaluation']['ci_quantiles'])
    boots = int(c['evaluation']['bootstrap'])
    seed = int(c['seed'])

    for table in tables:
        individual = []
        for arm in arms:
            path = root(c) / 'analyses' / arm['name'] / 'tables' / f'{table}.csv'
            if path.exists():
                individual.extend(
                    dict(row, model=arm['name'], treatment=arm[treatment_key], seed=arm['seed'])
                    for row in read_csv_rows(path)
                )
        if individual:
            write_table(individual, out, f'{table}_individual')

        if table not in table_scopes:
            continue
        fields = table_scopes[table]
        bundles = defaultdict(lambda: defaultdict(dict))
        cohort_bundles = defaultdict(lambda: defaultdict(dict))
        cohort_individual = []

        for arm in arms:
            path = root(c) / 'analyses' / arm['name'] / 'tables' / f'{table}_sources.csv'
            if not path.exists():
                continue
            by_cohort = defaultdict(dict)
            for row in read_csv_rows(path):
                key = tuple(row.get(f, '') for f in fields)
                val = float(row['value']) if row['value'] else np.nan
                bundles[arm[treatment_key], key][arm['seed']][row['ancestor']] = val
                if cohorts is not None:
                    coh = cohorts[row['ancestor']]
                    ckey = (coh, *key)
                    by_cohort[ckey][row['ancestor']] = val
                    cohort_bundles[arm[treatment_key], ckey][arm['seed']][row['ancestor']] = val
            if cohorts is not None:
                for ckey, srcs in by_cohort.items():
                    est = estimate(list(srcs.values()), list(srcs), seed, boots, ci_quantiles=ci_q)
                    cohort_individual.append(dict(
                        model=arm['name'], treatment=arm[treatment_key], seed=arm['seed'],
                        source_cohort=ckey[0], **dict(zip(fields, ckey[1:])), **est,
                    ))

        paired = []
        for left, right in c.get('comparisons', []):
            scopes = sorted(k for t, k in bundles if t == left and (right, k) in bundles)
            for key in scopes:
                res = paired_source_diff(bundles[left, key], bundles[right, key], c['model_seeds'], boots, seed, ci_quantiles=ci_q)
                if res is None:
                    continue
                failed = []
                if table == 'trajectory':
                    for s in c['model_seeds']:
                        if any(
                            (left_name := arm_names.get((t, s))) is not None
                            and (root(c) / 'analyses' / left_name / 'technical/generation-failure.json').exists()
                            for t in (left, right)
                        ):
                            failed.append(s)
                if failed:
                    res.update(difference=None, lower95=None, upper95=None, seed_sd=None, status='generation_failure')
                paired.append(dict(
                    left=left, right=right, **dict(zip(fields, key)), **res,
                    failed_seeds=','.join(map(str, failed)),
                ))
        if paired:
            write_table(paired, out, f'{table}_paired')

        if cohorts is not None:
            if cohort_individual:
                write_table(cohort_individual, out, f'{table}_by_collection')
            cohort_paired = []
            for left, right in c.get('comparisons', []):
                cscopes = sorted(k for t, k in cohort_bundles if t == left and (right, k) in cohort_bundles)
                for ckey in cscopes:
                    res = paired_source_diff(
                        cohort_bundles[left, ckey], cohort_bundles[right, ckey],
                        c['model_seeds'], boots, seed, ci_quantiles=ci_q,
                    )
                    if res is not None:
                        cohort_paired.append(dict(
                            left=left, right=right, source_cohort=ckey[0],
                            **dict(zip(fields, ckey[1:])), **res,
                        ))
            if cohort_paired:
                write_table(cohort_paired, out, f'{table}_collection_paired')
