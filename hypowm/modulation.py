import torch
from torch import nn
from torch.nn import functional as F


class ModulatedLinear(nn.Linear):
    def __init__(self, in_features, out_features, code_dim=16, rank=4, bias=True, gain=1.):
        super().__init__(in_features, out_features, bias)
        self.gain = gain
        self.A_raw = nn.Parameter(torch.randn(out_features, rank) / out_features**.5)
        self.B_raw = nn.Parameter(torch.randn(rank, in_features) / in_features**.5)
        self.M_raw = nn.Parameter(torch.randn(rank, code_dim) / code_dim**.5)

    def factors(self):
        def bound(x, axis):
            return x / x.norm(dim=axis, keepdim=True).clamp_min(1.)
        return self.gain * bound(self.A_raw, 0), bound(self.B_raw, 1), bound(self.M_raw, 1)

    def forward(self, x, z=None):
        y = F.linear(x, self.weight, self.bias)
        if z is None:
            return y
        a, b, m = self.factors()
        scale = F.linear(z, m)
        while scale.ndim < x.ndim:
            scale = scale.unsqueeze(-2)
        return y + F.linear(F.linear(x, b) * scale, a)

    @torch.no_grad()
    def absorb_code_(self, z_bar):
        a, b, m = self.factors()
        self.weight.add_((a * F.linear(z_bar.flatten(), m)[None]) @ b)
        return self
