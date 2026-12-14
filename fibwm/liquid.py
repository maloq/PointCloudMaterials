"""Optional equivariant couplings and readouts for the single paid latent field."""
from functools import lru_cache
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

LAGS = (1, 4, 8, 15)
CAGE_DIM = 2 * (3 * 4 + 1 + 2 * 2 + 2)  # two radial scales


def history_features(x, *, cage):
    """All scalar and irrep blocks at both scales, using observed endpoints only."""
    from .codes import DIMS
    if x.size(1) < 16:
        raise ValueError("History descriptors require 16 fields")
    x = x[:, -16:]
    features = []
    for block in x.split((1,) * 4 + DIMS, -1):
        if cage:
            grid = block[:, -1].unflatten(1, (round(x.size(2) ** (1 / 3)),) * 3)
            near = sum(grid.roll(d, axis) for axis in (1, 2, 3) for d in (-1, 1)) / 6
            features.extend(((grid * near).mean((1, 2, 3, 5)),
                             (grid - near).square().mean((1, 2, 3, 5)).log1p(),
                             block.var(1, unbiased=False).mean((1, 3)).log1p()))
        else:
            for k in LAGS:
                a, b = block[:, :-k], block[:, k:]
                features.extend(((a * b).mean((1, 2, 4)),
                                 (a - b).square().mean((1, 2, 4)).log1p()))
    return torch.cat(features, -1)


def cage_features(x):
    """Motion and initial order from the last 16 observed fields only."""
    side = round(x.size(2) ** (1 / 3))
    if x.size(1) < 16 or side ** 3 != x.size(2):
        raise ValueError("Cage features require 16 history fields on a cubic grid")
    x = x[:, -16:]
    values = []
    for u in (x[..., :4], x[..., 19:28], x[..., 28:41], x[..., 41:44]):
        def change(k):
            return (u[:, k:] - u[:, :-k]).square().mean((1, 2, 4)).log1p()

        base = change(1)
        values.extend(change(k) - base for k in LAGS[1:])
    dx = x[:, 1:, ..., 41:44]
    values.append((dx.sum(1).norm(dim=-1) / (dx.norm(dim=-1).sum(1) + 1e-5)).mean(1))

    grid = x[:, -1].unflatten(1, (side,) * 3)
    for q in (grid[..., 19:28], grid[..., 28:41]):
        # Average over all directed nearest-neighbor bonds, including wraparound.
        for field in (F.normalize(q, dim=-1, eps=1e-5), q):
            near = sum(field.roll(d, axis) for axis in (1, 2, 3) for d in (-1, 1)) / 6
            values.append((field * near).sum(-1).mean((1, 2, 3)))
    size = x[:, -1, ..., 28:41].norm(dim=-1)
    values.extend((size.amax(1), size.std(1, unbiased=False)))
    return torch.cat(values, -1)


def order_views(z, geo, *, wide=False):
    """Both copies of (l=4, l=6) and their scalar contractions per site."""
    q = z[..., 8:].unflatten(-1, (2, 40))[..., 15:37]
    if wide:
        fields = [q, *(v.view_as(q) for v in geo.shells(q.flatten(-2)))]
    else:
        fields = [q, geo.inner_neighbors(q.flatten(-2)).view_as(q)]
    products = [v.square() for v in fields] + [q * v for v in fields[1:]]
    invariants = torch.cat([block.mean(-1) for p in products for block in p.split((9, 13), -1)], -1)
    return fields, invariants


def lag_features(x):
    """Correlations and changes over all past endpoint pairs. No future, PTM or clock."""
    if x.size(1) <= max(LAGS):
        raise ValueError("Lagged environment requires 16 history fields")
    values = []
    for k in LAGS:
        a, b = x[:, :-k], x[:, k:]
        for block in (slice(19, 28), slice(28, 41)):
            u, v = a[..., block], b[..., block]
            values.append(F.cosine_similarity(u, v, dim=-1, eps=1e-5).mean((1, 2)))
            values.append((u.norm(dim=-1)-v.norm(dim=-1)).square().mean((1, 2)).log1p())
        values.append((a[..., 41:44]*b[..., 41:44]).mean((1, 2, 4)))
    return torch.cat(values, -1)


def density_kernel(geo):
    """Fixed across the full rollout and all decoder recomputations."""
    from .fields import SIGMA
    p = geo.pitch.float()
    # Approximate the broader observation on the grid. The compact radial
    # (1-r^2)^2 kernel contributes pitch^2/9 variance per Cartesian axis.
    g = geo.side
    a = torch.arange(g,device=p.device)
    a = torch.minimum(a,g-a).float().square()
    d2 = a[:,None,None]+a[None,:,None]+a[None,None,:]
    var = (SIGMA**2/p.square()-1/9).clamp_min(1e-4)
    w = torch.exp(-.5*d2/var[:,None,None,None])
    return torch.fft.rfftn(w/w.sum((1,2,3),keepdim=True),dim=(1,2,3)).real[...,None]


def density_pair(rho, geo, atoms):
    """Fixed box. N = sum(rho)*pitch**3 at either scale, including after noise."""
    volume = geo.pitch.float().view(-1, *([1]*(rho.ndim-2))).pow(3)
    if torch.is_tensor(atoms):
        atoms = atoms.reshape_as(volume)
    target = atoms / volume
    compact = rho[...,0,:].float() + 1e-7
    compact = compact * (target / compact.sum(-2,keepdim=True))
    kernel = geo.density_kernel if geo.density_kernel is not None else density_kernel(geo)
    wide = geo.apply(compact,kernel).clamp_min(0)
    wide = wide * (target / wide.sum(-2,keepdim=True))
    return torch.stack((compact,wide),-2)


def physical_moments(x, geo=None, atoms=None):
    """Intensive observables, expressed in the same r0 units as fields.project."""
    if atoms is None and geo is not None:
        atoms = geo.atoms
    coord, rho, msd, var = x[..., :4].split(1, -1)
    first2 = x[..., 41:44].square().sum(-1, keepdim=True) / 9
    # Positive conditional variance around the predicted mean displacement.
    floor = first2.log1p()
    log_msd = floor + F.softplus(msd - floor, beta=2000)
    rho = F.softplus(rho,beta=20)
    if torch.is_tensor(atoms) or atoms:
        rho = density_pair(rho,geo,atoms)
    return torch.cat((F.softplus(coord+3, beta=20)-3, rho,
                      log_msd, F.softplus(var,beta=200), x[..., 4:]), -1)


@lru_cache(maxsize=1)
def gaunt():
    """Integrate products of three real harmonics exactly up to quadrature roundoff.

    Matches the Condon-Shortley real basis in pair_harmonics. Products
    4x4, 4x6, 6x6 are projected on both 4 and 6. Weights are fixed.
    """
    from scipy.special import lpmv
    t,w=np.polynomial.legendre.leggauss(12)
    phi=np.arange(40)*2*np.pi/40
    weights=np.repeat(w*2*np.pi/40,40)
    def y(l,m):
        k=abs(m)
        c=math.sqrt((2*l+1)*math.factorial(l-k)/(4*np.pi*math.factorial(l+k)))
        wave=np.ones_like(phi) if not m else np.sqrt(2)*(np.cos(k*phi) if m>0 else np.sin(k*phi))
        return (c*lpmv(k,l,t)[:,None]*wave).ravel()
    harmonics=np.stack([y(l,m) for l in (4,6) for m in range(-l,l+1)],1)
    np.testing.assert_allclose((harmonics.T*weights)@harmonics,np.eye(22),atol=2e-12)
    triple=np.einsum("ni,nj,nk,n->ijk",harmonics,harmonics,harmonics,weights,optimize=True)
    triple[np.abs(triple)<1e-12]=0
    return torch.from_numpy(triple.astype("float32"))


def directed_views(z, side, pitch=None):
    # Periodic first and traceless second derivatives in r0 units.
    # Cartesian axes map to the real l=1 convention (-y,z,-x).
    x=z.unflatten(1,(side,side,side))
    def diff(s,i):
        return .5*(s.roll(-1,i)-s.roll(1,i))
    s=x[...,0]
    dx,dy,dz=(diff(s,i) for i in (1,2,3))
    vec=torch.stack((-dy,dz,-dx),-1)
    div=-diff(x[...,10],1)-diff(x[...,8],2)+diff(x[...,9],3)
    xx,yy,zz=(s.roll(-1,i)+s.roll(1,i)-2*s for i in (1,2,3))
    r=math.sqrt(3.)
    quad=torch.stack((r*diff(dx,2),-r*diff(dy,3),zz-(xx+yy)/2,
                      -r*diff(dx,3),r*(xx-yy)/2),-1)
    if pitch is not None:
        h=pitch.view(-1,1,1,1)
        div,vec,quad=div/h,vec/h[...,None],quad/h[...,None].square()
    return torch.cat((div.unsqueeze(-1),vec,quad),-1).flatten(1,3)


def order_gradients(z, side, pitch):
    """Differentiate all m components of both l=4,6 fields before contraction."""
    q=z[...,8:].unflatten(-1,(2,40))[...,15:37]
    grid=q.unflatten(1,(side,)*3)
    def derivative(i):
        return (grid.roll(-1,i)-grid.roll(1,i)).flatten(1,3)*.5
    grad=torch.stack((-derivative(2),derivative(3),-derivative(1)),-1)
    grad=grad/pitch.view(-1,1,1,1,1)
    norms,flows=[],[]
    for block,d in zip(q.split((9,13),-1),grad.split((9,13),-2)):
        norms.append(d.square().sum(-1).mean(-1))
        flows.append((block.unsqueeze(-1)*d).mean(-2))
    return torch.cat(norms,-1),torch.cat(flows,-2)


class Couplings(nn.Module):
    """No additional memory. All effects enter the proposal BEFORE joint KL projection."""
    def __init__(self,cfg):
        super().__init__()
        if cfg.products:
            self.register_buffer("triple",gaunt().reshape(22*22,22),persistent=False)
            self.weight=nn.Parameter(torch.full((2,3,2),.04))
            self.cubic=nn.Linear(4,8,bias=False)
        if cfg.directed:
            self.stencil=nn.Parameter(torch.full((5,),.04))
            self.order_scalar=nn.Linear(4,8,bias=False)
            self.order_vector=nn.Parameter(torch.full((2,4),.04))

        if cfg.bistable:
            self.environment = cfg.environment
            self.bistable = nn.Sequential(
                nn.Linear(8 + 5 * 4 + cfg.environment, cfg.width), nn.SiLU(),
                nn.Linear(cfg.width, 8 + 4 * 3),
            )
            nn.init.zeros_(self.bistable[-1].weight)
            nn.init.zeros_(self.bistable[-1].bias)

    def forward(self,z,geo,env=None):
        s,a,b=z.split((8,40,40),-1)
        if hasattr(self,"triple"):
            q=torch.stack((a[...,15:37],b[...,15:37]),-2)
            u,v=q.split((9,13),-1)
            u=F.normalize(u,dim=-1,eps=.5)
            v=F.normalize(v,dim=-1,eps=.5)
            # Separate contractions preserve distinct weights on 44, 46 and 66.
            t=self.triple.view(22,22,22)
            def prod(x,y,k):
                outer=(x.unsqueeze(-1)*y.unsqueeze(-2)).flatten(-2)
                return outer @ k.reshape(-1,22)
            values=torch.stack((prod(u,u,t[:9,:9]),prod(u,v,t[:9,9:]),
                                prod(v,v,t[9:,9:])), -2)
            left,right=values.split((9,13),-1)
            cubic=torch.stack(((left[...,0,:]*u).sum(-1),(right[...,2,:]*v).sum(-1)),-1)
            s=self.cubic(cubic.flatten(-2))
            left=(left*self.weight[...,0,None]).sum(-2)
            right=(right*self.weight[...,1,None]).sum(-2)
            a,b=F.pad(torch.cat((left,right),-1),(15,3)).unbind(-2)
        else:
            s,a,b=map(torch.zeros_like,(s,a,b))
        if hasattr(self,"stencil"):
            div,vec,quad=directed_views(z,geo.side,geo.pitch).split((1,3,5),-1)
            magnitude,flow=order_gradients(z,geo.side,geo.pitch)
            s=s+self.order_scalar(magnitude.log1p())
            va,vb=(self.order_vector @ flow).unbind(-2)
            a=a+F.pad(va,(0,37))
            b=b+F.pad(vb,(0,37))
            w=self.stencil
            s=s+F.pad(w[0]*div,(0,7))
            a=a+F.pad(torch.cat((w[1]*vec,w[2]*quad),-1),(0,32))
            b=b+F.pad(torch.cat((w[3]*vec,w[4]*quad),-1),(0,32))
        if hasattr(self, "bistable"):
            fields, inv = order_views(z, geo, wide=True)
            if env is None:
                env = z.new_zeros(len(z), self.environment)
            context = env[:, None].expand(-1, z.size(1), -1)
            raw = self.bistable(torch.cat((z[..., :8], inv, context), -1))
            s = s + raw[..., :8]
            gates = 0.25 * raw[..., 8:].unflatten(-1, (2, 2, 3)).tanh()
            # One coefficient per copy, degree and shell, shared across m.
            views = torch.stack(fields, -1).split((9, 13), -2)
            parts = [(v * g.unsqueeze(-2)).sum(-1) for v, g in zip(views, gates.unbind(-2))]
            da, db = F.pad(torch.cat(parts, -1), (15, 3)).unbind(-2)
            a, b = a + da, b + db
        return torch.cat((s,a,b),-1)
