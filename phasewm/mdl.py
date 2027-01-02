"""Sparse integer law descriptions, hidden modulation and terminal synthesis."""
import math
import torch
from torch import nn
from torch.nn import functional as F


def bounded_code(z, z_max=2., step=.05, *, shrink=False):
    """Straight-through lattice projection inside an L2 ball."""
    if shrink:
        # Soft threshold at one RMS, retaining at least half the strongest component.
        rms = z.norm(dim=-1, keepdim=True)/math.sqrt(z.size(-1))
        threshold = torch.minimum(rms, .5*z.abs().amax(-1, True))
        sparse = z.sign()*(z.abs()-threshold).relu()
        z = sparse.detach()+(z-z.detach())
    x = z*(z_max/z.norm(dim=-1, keepdim=True).clamp_min(z_max))
    q = (x/step).round()*step
    q = torch.where(q.norm(dim=-1, keepdim=True) > z_max, (x/step).trunc()*step, q)
    return q.detach()+(x-x.detach())


class BasisLinear(nn.Module):
    """Synthesize one affine map per trajectory, independent of edge or grid count."""
    def __init__(self, in_features, out_features, code_dim):
        super().__init__()
        self.in_features, self.out_features, self.code_dim = in_features, out_features, code_dim
        scale = 1/math.sqrt(in_features)
        self.weight = nn.Parameter(torch.empty(out_features, in_features, code_dim).uniform_(-scale, scale))
        self.bias = nn.Parameter(torch.empty(out_features, code_dim).uniform_(-scale, scale))

    def forward(self, x, z=None):
        if z is None:
            return x.new_zeros(*x.shape[:-1], self.out_features)
        z = z.expand(len(x), self.code_dim)
        weight = F.linear(z, self.weight.flatten(0, 1)).view(len(x), self.out_features, self.in_features)
        bias = F.linear(z, self.bias)
        y = torch.baddbmm(bias[:, None], x.reshape(len(x), -1, self.in_features), weight.transpose(1, 2))
        return y.view(*x.shape[:-1], self.out_features)


class ModulatedLinear(nn.Linear):
    def __init__(self, in_features, out_features, code_dim=16, rank=4, gain=1.):
        super().__init__(in_features, out_features)
        self.code_dim, self.gain = code_dim, gain
        if code_dim:
            self.a = nn.Parameter(torch.randn(out_features, rank))
            self.b = nn.Parameter(torch.randn(rank, in_features))
            self.m = nn.Parameter(torch.randn(rank, code_dim))

    def factors(self):
        a, b, m = (x/x.norm().clamp_min(1.) for x in (self.a, self.b, self.m))
        return a*self.gain, b, m

    def forward(self, x, z=None):
        out = super().forward(x)
        if z is None or not self.code_dim:
            return out
        a, b, m = self.factors()
        scale = F.linear(z, m)
        while scale.ndim < x.ndim:
            scale = scale.unsqueeze(-2)
        return out+F.linear(F.linear(x, b)*scale, a)

    @torch.no_grad()
    def absorb_code_(self, shift):
        """Standalone affine layer only. Complete models shift their shared origin."""
        if self.code_dim:
            a, b, m = self.factors()
            self.weight.add_((a*(m @ shift.flatten())) @ b)
        return self


def vector_bits(q):
    """Gamma-coded support size, enumerated support, then signed nonzero magnitudes."""
    def gamma(n):
        return 2*n.log2().floor()+1

    a = q.double().abs()
    m = (a > 0).sum(-1)
    d = q.size(-1)
    support = a.new_tensor([math.log2(math.comb(d, i)) for i in range(d+1)])
    signed = (1+gamma(a.clamp_min(1)))*(a > 0)
    return gamma(m.double()+1)+support[m]+signed.sum(-1)


@torch.no_grad()
def hypothesis_mdl_bits(codes, step, num_simulations=None):
    """Structural bits for a quantized dictionary and all trajectory assignments."""
    table = (codes/step).round().unique(dim=0)
    count = len(codes) if num_simulations is None else num_simulations
    dictionary = float(vector_bits(table).sum())
    assignments = count*math.log2(max(1, len(table)))
    return dict(dict_bits=dictionary, assign_bits=assignments,
                hypothesis_bits=dictionary+assignments, K_eff=len(table))


@torch.no_grad()
def total_mdl_bits(model, codes, num_simulations=None, weight_step=.005, persistent_bits=0.):
    """Empirical weight entropy plus dictionaries, signed codes and assignments."""
    parts = dict(theta_0=[], E_law=[], E_env=[])
    for name, p in model.named_parameters():
        key = name.split('.')[0]
        parts[key if key in parts else 'theta_0'].append(p.flatten())
    result = {}
    for key, group in parts.items():
        w = torch.cat(group) if group else torch.empty(0)
        counts = (w/weight_step).round().unique(return_counts=True)[1].double()
        result[key+'_bits'] = 32*len(counts)+float((counts*(len(w)/counts).log2()).sum())
    # The absorbed mean can be half a quantization step. Encode in the
    # original lattice to avoid merging distinct rows through ties-to-even.
    law = hypothesis_mdl_bits(codes+model.code_origin, model.cfg.code_step, num_simulations)
    result.update(code_bits=law["dict_bits"] if model.cfg.multi_law else 0.,
                  origin_bits=32*model.cfg.z_law_dim if model.cfg.multi_law else 0.,
                  assign_bits=law["assign_bits"], persistent_bits=float(persistent_bits))
    return dict(result, total_bits=sum(result.values()), K_eff=law["K_eff"])
