"""Passive held-out diagnostics on compact fields, reader events and paid KL."""
import json
import math

import pandas as pd
import torch

from fibwm import STEP_PS
from tools.audit.events import group_skill


def _ranks(x):
    """Average ranks for ties, independently in each map."""
    values, order = x.sort(-1)
    start = torch.ones_like(values, dtype=torch.long)
    start[..., 1:] = (values[..., 1:] != values[..., :-1]).long()
    group = start.cumsum(-1) - 1
    index = torch.arange(x.size(-1), device=x.device, dtype=x.dtype).expand_as(x)
    means = torch.zeros_like(x).scatter_reduce_(-1, group, index, "mean", include_self=False)
    return torch.zeros_like(x).scatter_(-1, order, means.gather(-1, group))


def _top10(scores, target):
    value = scores.index_select(1, target.reshape(1))
    slots = round(.1 * scores.size(-1)) - (scores > value).sum(-1)
    return (slots / (scores == value).sum(-1)).clamp(0, 1)


def _memories(frames, initial, lags):
    """Cache only the stride-32 origins and endpoints used by at least one lag."""
    steps = frames.size(1)
    # Offsets differing by a multiple of 32 use the same centered frames.
    cache = {}

    def series(offset):
        key = offset % 32
        if key not in cache:
            x = frames[:, key::32]
            centered = x - x.mean(2, keepdim=True)
            cache[key] = centered, centered.square().sum((2, 3))
        return (v[:, offset//32:] for v in cache[key])

    for lag in lags:
        if lag == steps:
            a = initial - initial.mean(1, keepdim=True)
            aa = a.square().sum((1, 2))
            b, bb = series(steps - 1)
            product = (a * b[:, 0]).sum((1, 2))
        else:
            b, bb = series(lag)
            a, aa = series(0)
            product = (a[:, :b.size(1)] * b).sum((1, 2, 3))
            aa = aa[:, :b.size(1)].sum(1)
        yield product / (aa.sqrt() * bb.sum(1).sqrt()).clamp_min(1e-10)


def _memory(q, lag):
    return next(_memories(q[:, 1:], q[:, 0], [lag]))


def _bitrate(sim, bits, *, initial=None, increments=None):
    # Include the observed prefix in activity even when sigma excludes it.
    n = bits.size(-1)
    if increments is None:
        increments = sim.diff(dim=1)
    activity = increments.square().sum(-1)
    if initial is not None:
        first = (sim[:, :1] - initial).square().sum(-1)
        activity = torch.cat((first, activity), 1)
    ranked = bits.gather(-1, activity.argsort(-1))
    p = bits / bits.sum(-1, keepdim=True).clamp_min(1e-20)
    entropy = -torch.special.xlogy(p, p).sum(-1) / math.log(n)
    return dict(active_top10_step_bits=ranked[..., -round(.1*n):].mean(),
                quiet_bottom50_step_bits=ranked[..., :n//2].mean(),
                normalized_entropy=entropy.mean(), step_bits=bits.mean())


def _field_geography(md, sim):
    lag = min(16, len(md) - 1)
    magnitude = sim[:, lag-1].norm(dim=-1)
    maps = torch.stack((md[lag].norm(dim=-1), md[0].norm(dim=-1),
                        magnitude[0], magnitude.mean(0)))
    ranks = _ranks(maps)
    ranks = ranks - ranks.mean(-1, keepdim=True)
    rho = torch.nn.functional.cosine_similarity(ranks[:1], ranks[1:], dim=-1)
    return maps[1], dict(persistence_copy=rho[0], single_draw=rho[1], ensemble_mean=rho[2])


def _event_geography(initial, graph, hits, alive):
    # Local onset times are one-based starts. Confirmations occur four steps later.
    t = hits["graph"]["core30"]
    peak = graph[..., 4].gather(1, (t+3).clamp(0, graph.size(1)-1)[:, None]).flatten().long()
    valid = (t > 0) & (peak >= 0)
    density = torch.zeros_like(initial).scatter_add_(0, peak.clamp_min(0), valid.float())
    actual = hits["MD"]["core30"]
    frame = (actual+3).clamp(0, len(alive)-1).reshape(1)
    target = alive.index_select(0, frame).argmax()
    scores = _top10(torch.stack((density, initial)), target)
    scores = torch.where(actual > 0, scores, torch.nan)
    return dict(graph_core30_top10=scores[0], initial_Q6_top10=scores[1])


def _geography(q, graph, hits, alive):
    initial, fields = _field_geography(q[0], q[1:, 1:])
    return {**fields, **_event_geography(initial, graph, hits, alive)}


def measure_shared(row, md, sim, bits):
    """Compute field diagnostics once per parent, keeping scalar results on device."""
    steps = sim.size(1)
    values = {}
    lag_list = [lag for lag in (1, 4, 16, 80, 160, 320) if lag <= steps]
    correlations = _memories(md[None, 1:], md[None, 0], lag_list)
    for lag, c in zip(lag_list, correlations):
        values["temporal_memory", "C6_md", lag, ""] = c[0]
    sd_md = md[int(steps > 1):].diff(dim=0).std(unbiased=False)
    sd_sim = sim.new_zeros(())
    # Bound temporary increments and centered fields independently of draw count.
    chunk = max(1, 2**26 // sim[0].numel())
    for x, rates in zip(sim.split(chunk), bits.split(chunk)):
        weight = len(x) / len(sim)
        for lag, c in zip(lag_list, _memories(x, md[None, 0], lag_list)):
            key = ("temporal_memory", "C6_sim", lag, "")
            values[key] = values.get(key, 0.) + weight * c.mean()
        increments = x.diff(dim=1)
        delta = increments if steps > 1 else x - md[0]
        sd_sim += weight * delta.flatten(1).std(1, unbiased=False).mean()
        for metric, value in _bitrate(x, rates, initial=md[0], increments=increments).items():
            key = ("spatial_bitrate", metric, steps, "")
            values[key] = values.get(key, 0.) + weight * value
        del delta, increments
    values["temporal_memory", "sigma_md", 1, ""] = sd_md
    values["temporal_memory", "sigma_sim", 1, ""] = sd_sim
    values["temporal_memory", "sigma_ratio", 1, ""] = torch.where(sd_md > 0, sd_sim / sd_md, torch.nan)
    initial, fields = _field_geography(md, sim)
    for metric, value in fields.items():
        values["spatial_geography", metric, min(16, steps), ""] = value
    return values, initial


def measure_mode(row, md, sim, graph, hits, alive, shared_state):
    shared, initial = shared_state
    values = shared.copy()
    steps = sim.size(1)
    horizons = sorted({240, 960, steps} if steps >= 960 else {max(1, steps//4), steps})
    for n in horizons:
        for event in ("5%", "core30"):
            for name, times in hits.items():
                t = times[event]
                rate = ((t > 0) & (t+4 <= n)).float().mean()
                values["onset_24ps_vs_96ps", name, n, event] = rate
    for metric, value in _event_geography(initial, graph, hits, alive).items():
        values["spatial_geography", metric, steps, ""] = value
    return values


def records(row, keys, numbers):
    return [dict(parent=row["parent"], material=row["material"], T=row["T"],
                 section=section, metric=key, steps=n, event=event, value=value)
            for (section, key, n, event), value in zip(keys, numbers, strict=True)]


def measure(row, md, sim, graph, hits, alive, bits):
    shared = measure_shared(row, md, sim, bits)
    values = measure_mode(row, md, sim, graph, hits, alive, shared)
    return records(row, values, torch.stack(list(values.values())).tolist())


def write(out, records, summary):
    frame = pd.DataFrame(records)
    onset = frame[frame.section == "onset_24ps_vs_96ps"].pivot(
        index=["material", "T", "steps", "event", "parent"], columns="metric", values="value")
    skill = []
    for (_, _, n, event), group in onset.groupby(level=["material", "T", "steps", "event"]):
        for reader in ("graph", "structural"):
            if len(group) > 1:
                scores = group_skill(group.MD.to_numpy(), group[reader].to_numpy(), summary["draws"])
            else:
                scores = dict.fromkeys(("bs", "baseline", "gain"), [float("nan")])
            for key, label in (("bs", "brier"), ("baseline", "loo_brier"), ("gain", "permutation_gain")):
                skill.extend(dict(section="same_T_discrimination", metric=f"{reader}_{label}",
                                  steps=n, event=event, value=v) for v in scores[key])
    table = pd.concat((frame, pd.DataFrame(skill))).groupby(
        ["section", "event", "steps", "metric"], as_index=False).agg(
            value=("value", "mean"), parents=("value", "count"))
    table["ps"] = table.steps * STEP_PS
    out.mkdir(exist_ok=True)
    frame.assign(ps=frame.steps*STEP_PS, **summary).to_csv(out/"by_parent.csv", index=False)
    table.assign(**summary).to_csv(out/"audit_table.csv", index=False)
    report = dict(summary, parents=frame.parent.nunique(), event_clock="confirmation",
                  activity="simulated compact q6 increment norm per step and draw")
    for section, rows in table.groupby("section"):
        report[section] = json.loads(rows.drop(columns="section").to_json(orient="records"))
    (out/"audit_summary.json").write_text(json.dumps(report, indent=2, allow_nan=False))
