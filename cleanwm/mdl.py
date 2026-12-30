"""Two-part description length with shared quantized parameter dictionaries."""
import math
import torch


def quantize_ste(z, step=.05):
    return z + ((z/step).round()*step-z).detach()


def bounded_code(z, z_max=2., step=.05):
    z = z*(z_max/z.norm(dim=-1, keepdim=True).clamp_min(z_max))
    q = quantize_ste(z, step)
    # Rounding near the sphere can overshoot. Round inward on those rows.
    inward = (z/step).trunc()*step
    return q + torch.where(q.norm(dim=-1, keepdim=True) > z_max, inward-q, 0.).detach()


def code_bits(z, step=.05):
    symbols = (z.detach()/step).round().abs().long().flatten()
    nz = symbols[symbols != 0]
    n, k = len(symbols), len(nz)
    return 1. + math.log2(n+1) + math.log2(math.comb(n, k)) + float((1+2*nz.double().log2().floor()).sum()) + k


def _bits(params, step):
    if not params:
        return 0.
    symbols = (torch.cat([p.flatten() for p in params])/step).round()
    counts = symbols.unique(return_counts=True)[1].double()
    return 32.*len(counts) + float((counts*(len(symbols)/counts).log2()).sum())


@torch.no_grad()
def total_mdl_bits(model, codes, num_simulations=None, code_step=None, weight_step=.005,
                   persistent_bits=0.):
    """Charge independent stored latents. Deterministic memory rebuilt from a prefix costs zero."""
    parts = dict(theta_0=[], E_law=[], E_env=[])
    for name, p in model.named_parameters():
        key = name.split('.')[0]
        parts[key if key in parts else 'theta_0'].append(p)
    result = {key+'_bits': _bits(params, weight_step) for key, params in parts.items()}
    step = code_step or model.cfg.code_step
    if isinstance(codes, torch.Tensor):
        table = codes
    else:
        rows = list(codes)
        table = torch.stack(rows) if rows else torch.empty(0, model.cfg.z_law_dim)
    table = table.reshape(-1, model.cfg.z_law_dim)
    unique = (table/step).round().unique(dim=0)*step
    count = len(table) if num_simulations is None else num_simulations
    result.update(code_bits=sum(code_bits(z, step) for z in unique),
                  assign_bits=count*math.log2(max(1, len(unique))), persistent_bits=float(persistent_bits))
    return dict(result, total_bits=sum(result.values()), K_eff=len(unique))
