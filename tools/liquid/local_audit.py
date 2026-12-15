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
    value = scores[:, target, None]
    slots = round(.1 * scores.size(-1)) - (scores > value).sum(-1)
    return (slots / (scores == value).sum(-1)).clamp(0, 1)


def _memory(q, lag):
    # As in audit.fieldscore, center every frame and pool products over sites,
    # components and temporal origins (stride 32). Use the prefix for lag == T.
    start = int(lag < q.size(1) - 1)
    a, b = q[:, start:-lag:32], q[:, start+lag::32]
    a = (a - a.mean(2, keepdim=True)).flatten(1)
    b = (b - b.mean(2, keepdim=True)).flatten(1)
    return (a * b).sum(1) / (a.norm(dim=1) * b.norm(dim=1)).clamp_min(1e-10)


def _bitrate(sim, bits):
    # Define activity by the realized same-site compact vector increment per draw.
    n = bits.size(-1)
    activity = sim.diff(dim=1).square().sum(-1)
    ranked = bits.gather(-1, activity.argsort(-1))
    p = bits / bits.sum(-1, keepdim=True).clamp_min(1e-20)
    entropy = -torch.special.xlogy(p, p).sum(-1) / math.log(n)
    return dict(active_top10_step_bits=ranked[..., -round(.1*n):].mean(),
                quiet_bottom50_step_bits=ranked[..., :n//2].mean(),
                normalized_entropy=entropy.mean(), step_bits=bits.mean())


def _geography(q, graph, hits, alive):
    md, sim = q[0], q[1:]
    lag = min(16, len(md) - 1)
    magnitude = sim[:, lag].norm(dim=-1)
    maps = torch.stack((md[lag].norm(dim=-1), md[0].norm(dim=-1),
                        magnitude[0], magnitude.mean(0)))
    ranks = _ranks(maps)
    ranks = ranks - ranks.mean(-1, keepdim=True)
    rho = torch.nn.functional.cosine_similarity(ranks[:1], ranks[1:], dim=-1)
    # Local onset times are one-based starts. Confirmations occur four steps later.
    t = hits["graph"]["core30"]
    peak = graph[..., 4].gather(1, (t+3).clamp(0, graph.size(1)-1)[:, None]).flatten().long()
    valid = (t > 0) & (peak >= 0)
    density = torch.zeros_like(maps[0]).scatter_add_(0, peak.clamp_min(0), valid.float())
    actual = hits["MD"]["core30"]
    target = alive[(actual+3).clamp(0, len(alive)-1)].argmax()
    scores = _top10(torch.stack((density, maps[1])), target)
    scores = torch.where(actual > 0, scores, torch.nan)
    return dict(persistence_copy=rho[0], single_draw=rho[1], ensemble_mean=rho[2],
                graph_core30_top10=scores[0], initial_Q6_top10=scores[1])


def measure(row, md, sim, graph, hits, alive, bits):
    """Only compact q6 and actual per-site costs are retained from free simulation."""
    steps = sim.size(1)
    q = torch.cat((md[:1].expand(len(sim)+1, -1, -1, -1),
                   torch.cat((md[None, 1:], sim), 0)), 1)
    values = {}

    def add(section, key, n, value, event=""):
        values[section, key, n, event] = value

    horizons = sorted({240, 960, steps} if steps >= 960 else {max(1, steps//4), steps})
    for n in horizons:
        for event in ("5%", "core30"):
            for name, times in hits.items():
                t = times[event]
                rate = ((t > 0) & (t+4 <= n)).float().mean()
                add("onset_24ps_vs_96ps", name, n, rate, event)
    # Compare within-rollout increments. Only the one-step smoke case needs t=0.
    sd = q[:, int(steps > 1):].diff(dim=1).flatten(1).std(1, unbiased=False)
    add("temporal_memory", "sigma_md", 1, sd[0])
    add("temporal_memory", "sigma_sim", 1, sd[1:].mean())
    add("temporal_memory", "sigma_ratio", 1,
        torch.where(sd[0] > 0, sd[1:].mean() / sd[0], torch.nan))
    for lag in (1, 4, 16, 80, 160, 320):
        if lag <= steps:
            c = _memory(q, lag)
            add("temporal_memory", "C6_md", lag, c[0])
            add("temporal_memory", "C6_sim", lag, c[1:].mean())
    for key, value in _geography(q, graph, hits, alive).items():
        add("spatial_geography", key, steps if key.endswith("top10") else min(16, steps), value)
    for key, value in _bitrate(q[1:], bits).items():
        add("spatial_bitrate", key, steps, value)
    # One small host transfer per parent for aggregation and sibling comparisons.
    return [dict(parent=row["parent"], material=row["material"], T=row["T"],
                 section=section, metric=key, steps=n, event=event, value=value)
            for (section, key, n, event), value in zip(values, torch.stack(list(values.values())).tolist())]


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
