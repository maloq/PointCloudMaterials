"""Shared order geometry. Edge steers have nine components per directed bond."""
from typing import NamedTuple
import torch
from torch import Tensor
from atomwm.triton_messages import (FusedGeometry, FusedWeightedGather, FusedOrderMessages,
                                    _messages_ref)
from atomwm.triton_order import (FusedOrderFeatures, FusedPairEntropy, HAS_TRITON,
                                 _node_tensors_fwd_ref, _edge_coupling_fwd_ref,
                                 _pair_entropy_fwd_ref)
from .neighbors import CUTOFF, gather, image, spacing, checked_graph


def geometry_and_weights(q, idx, fast=True):
    if fast:
        dr, r, w = FusedGeometry.apply(q.float(), idx)
    else:
        dr = image(gather(q, idx) - q[:, :, None]) / spacing(q.size(1))
        r = (dr.square().sum(-1, keepdim=True) + 1e-12).sqrt()
        valid = idx != torch.arange(q.size(1), device=q.device)[None, :, None]
        a = ((CUTOFF - r) * 4).clamp(0, 1)
        w = valid[..., None] * a.square() * (3 - 2*a)
    return dr, r, w, w / (w.sum(-2, keepdim=True) + 1e-6)


def weighted_gather(x, idx, w_norm, fast=True):
    if fast:
        return FusedWeightedGather.apply(x, idx, w_norm)
    return (gather(x, idx) * w_norm).sum(-2)


def csro(types, idx, r, w_norm, fast=True):
    if types is None:
        return None, r.new_zeros(*idx.shape[:2], 3)
    unlike = gather(types.unsqueeze(-1), idx) != types[:, :, None, None]
    if not idx.is_cuda and not unlike.any():
        return None, r.new_zeros(*idx.shape[:2], 3)
    uw = w_norm * unlike
    f = uw.sum(-2)
    bar = weighted_gather(f, idx, w_norm, fast)
    delta = (uw * r).sum(-2) / (f + 1e-4) - (w_norm * r).sum(-2)
    return unlike, torch.cat((f, bar, torch.where(f > 0, delta, 0.)), -1)


class OrderFeatures(NamedTuple):
    local_inv: Tensor
    geom_order: Tensor
    steers: Tensor | None
    raw_order44: Tensor | None
    edge_inv: Tensor | None
    node_inv: Tensor


def order_features_and_entropy(q, v, d, idx, dr, r, w, w_norm, fast=True, *,
                               grid=None, only_node=False, return_raw=True):
    if grid is None:
        grid = torch.linspace(.55, 1.28, 24, device=q.device)
    fused = fast and HAS_TRITON and q.is_cuda
    raw = _node_tensors_fwd_ref(dr, r, w) if return_raw or not fused else None
    if fused:
        edge, steer, node = FusedOrderFeatures.apply(dr, r, w, idx, only_node)
        entropy = FusedPairEntropy.apply(r, w, grid)
    else:
        edge, steer, node = _edge_coupling_fwd_ref(dr, r, w, idx, raw)
        entropy = _pair_entropy_fwd_ref(r, w, grid)
    bar = weighted_gather(entropy, idx, w_norm, fast)
    order = torch.cat((entropy, bar, node[..., 3:6], node[..., 7:8], node[..., 12:]), -1)
    dv = gather(v, idx) - v[:, :, None]
    rel = (w_norm * dv.square().sum(-1, keepdim=True)).sum(-2).add(1e-8).sqrt()
    speed, dist = (x.norm(dim=-1, keepdim=True) for x in (v, d))
    local = torch.cat((w.sum(-2), (r*w_norm).sum(-2), speed, rel, dist,
                       weighted_gather(dist, idx, w_norm, fast), order), -1)
    return OrderFeatures(local, order, steer, raw, edge, torch.cat((node, entropy, bar), -1))


def local_invariants(q, v, d, types=None, fast=True, capacity=64):
    idx = checked_graph(q, fast, capacity)
    geo = geometry_and_weights(q, idx, fast)
    obs = order_features_and_entropy(q, v, d, idx, *geo, fast, only_node=True, return_raw=False)
    return torch.cat((obs.local_inv, csro(types, idx, geo[1], geo[3], fast)[1]), -1)


def order_messages(filt, norm, scale, dr, r, w, idx, v, sent, transport, obs, fast):
    first, _, last = filt.read
    args = (obs.edge_inv, obs.steers, scale, norm.weight, norm.bias, filt.centers,
            filt.precision, first.weight, first.bias, last.weight, last.bias)
    if fast:
        return FusedOrderMessages.apply(dr, r, w, idx, v, sent, transport, *args, skip_zero_w=True)
    nodes = torch.cat((v, sent, transport.flatten(-2)), -1)
    return _messages_ref(dr, r, w, idx, nodes, *args)
