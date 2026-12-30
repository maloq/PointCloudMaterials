"""Linear in the effective code, including after a change of code origin."""
import torch
from torch import nn
from torch.nn import functional as F


class ModulatedLinear(nn.Linear):
    def __init__(self, in_features, out_features, code_dim=16, rank=4, bias=True):
        super().__init__(in_features, out_features, bias)
        self.A_raw = nn.Parameter(torch.randn(out_features, rank)/out_features**.5)
        self.B_raw = nn.Parameter(torch.randn(rank, in_features)/in_features**.5)
        self.M_raw = nn.Parameter(torch.randn(rank, code_dim)/code_dim**.5)

    def factors(self):
        # The Frobenius norm upper bounds the spectral norm, also for aligned columns.
        return tuple(x/x.norm().clamp_min(1.) for x in (self.A_raw, self.B_raw, self.M_raw))

    def forward(self, x, z=None):
        out = F.linear(x, self.weight, self.bias)
        if z is None:
            return out
        a, b, m = self.factors()
        scale = F.linear(z, m)
        while scale.ndim < x.ndim:
            scale = scale.unsqueeze(-2)
        return out + F.linear(F.linear(x, b)*scale, a)

    @torch.no_grad()
    def absorb_code_(self, z_bar):
        a, b, m = self.factors()
        self.weight.add_((a*F.linear(z_bar.flatten(), m)) @ b)
        return self
