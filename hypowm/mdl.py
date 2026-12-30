"""Description lengths in bits. Count a shared symbol table across all core tensors."""
import math
import torch


def quantize_ste(z, step=.05):
    q = torch.round(z / step) * step
    return z + (q - z).detach()


def code_bits(z, step=.05):
    q = torch.round(z.detach().cpu() / step).long().flatten()
    d = q.numel()
    nz = q[q != 0]
    r = nz.numel()
    if not r:
        return 1.
    return (1. + math.log2(d+1) + math.log2(math.comb(d, r))
            + sum(1. + 2.*math.log2(abs(int(v))+1) for v in nz))


@torch.no_grad()
def core_bits(model, weight_step=.005):
    params = [p.flatten() for p in model.parameters()]
    if not params:
        return 0.
    q = (torch.cat(params).float()/weight_step).round()
    counts = q.unique(return_counts=True)[1].double()
    return 32.*counts.numel() + float((counts * (q.numel()/counts).log2()).sum())


@torch.no_grad()
def prune_core_(model, threshold):
    for p in model.parameters():
        p.masked_fill_(p.abs() < threshold, 0)
    return model


def library_mdl_bits(model, unique_codes, num_simulations, code_step=.05, weight_step=.005):
    core = core_bits(model, weight_step)
    codes = sum(code_bits(z, code_step) for z in unique_codes)
    k = len(unique_codes)
    assign = num_simulations * math.log2(max(1, k))
    return dict(core_bits=core, code_bits=codes, assign_bits=assign,
                total_bits=core+codes+assign, K_eff=k)
