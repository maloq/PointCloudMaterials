"""Tensor-only local MACE backbone; layout belongs to the spatial runtime.

No causal/velocity/denoising model is constructed to obtain spatial blocks.
The scalar export is independent of internal mul_ir versus ir_mul storage.
"""
import numpy as np
import torch
from torch import nn
from e3nn import o3
from mace import modules
from .base import Encoder
from .mace_backend import mace_backend_config
from .registry import register_encoder


@register_encoder("SpatialMACE")
class SpatialMACE(Encoder):
    input_layout = "bn3"
    output_contract = "invariant"

    def __init__(self, *, d0=1.0, n_ref=12.0, radius=8.0, channels=128, code_dim=128,
                 cutoff=5., backend='cueq', layout=None, conv_fusion=None, num_interactions=2,
                 max_ell=2, correlation=2):
        super().__init__()
        self.channels, self.radius, self.cutoff = channels, radius, cutoff
        self.invariant_dim = 2 * channels
        self.num_interactions = num_interactions
        self.max_ell,self.correlation=max_ell,correlation
        self.layout = ('ir_mul' if backend == 'cueq' else 'mul_ir') if layout is None else layout
        self.conv_fusion = backend == 'cueq' if conv_fusion is None else conv_fusion
        config = mace_backend_config(backend, layout=self.layout, conv_fusion=self.conv_fusion)
        irreps = o3.Irreps([(channels,(ell,(-1)**ell)) for ell in range(max_ell+1)])
        backbone = modules.MACE(r_max=cutoff, num_bessel=6, num_polynomial_cutoff=5,
            max_ell=max_ell, interaction_cls=modules.RealAgnosticResidualInteractionBlock,
            interaction_cls_first=modules.RealAgnosticInteractionBlock, num_interactions=num_interactions,
            num_elements=1, hidden_irreps=irreps, MLP_irreps=o3.Irreps(f'{channels}x0e'),
            atomic_energies=np.zeros(1), avg_num_neighbors=12., atomic_numbers=[13],
            correlation=correlation, gate=torch.nn.functional.silu, radial_MLP=[32],
            keep_last_layer_irreps=True, cueq_config=config).float()
        for name in ('node_embedding', 'radial_embedding', 'spherical_harmonics', 'interactions', 'products'):
            setattr(self, name, getattr(backbone, name))
        self.register_buffer('atomic_numbers', backbone.atomic_numbers)
        self.register_buffer('d0', torch.tensor(float(d0)))
        self.register_buffer('n_ref', torch.tensor(float(n_ref)))
        self.center_embedding = nn.Linear(1, channels, bias=False)

    def atom_features(self, graph):
        """Equivariant channels before scalar export, in the recorded layout."""
        attrs, weight = graph['attrs'], graph['weight']
        h = self.node_embedding(attrs) + self.center_embedding(graph['center'])
        for k, (interaction, product) in enumerate(zip(self.interactions, self.products, strict=True)):
            message, skip = interaction(node_attrs=attrs, node_feats=h,
                edge_attrs=graph['angular'], edge_feats=graph['radial'],
                edge_index=graph['edge'], cutoff=None, first_layer=k == 0)
            h = product(message, sc=skip, node_attrs=attrs)
            # Contract ALL irreps before extracting scalars. This is invariant
            # to layout and preserves the old tensor-dependent normalization.
            h = h / torch.sqrt(1 + h.square().mean(-1, keepdim=True)) * weight[:, None]
        return h

    def pooled_graph(self, graph):
        h = self.atom_features(graph)
        weight = graph['weight']
        scalar = h[:, :self.channels]
        pooled = scalar.new_zeros(graph['size'], self.channels).index_add(
            0, graph['group'], scalar * weight[:, None]) / self.n_ref
        return torch.cat((scalar[graph['centers']], pooled), -1)

    def export_pooled(self, pooled):
        return pooled

    def forward(self, graph):
        return self.export_pooled(self.pooled_graph(graph))


@register_encoder("CapacityMACE")
class CapacityEncoder(SpatialMACE):
    """Configurable state dimension with a trainable projected residual."""
    def __init__(self, *, code_dim=128, **config):
        super().__init__(code_dim=code_dim, **config)
        self.invariant_dim = int(code_dim)
        width, output = 2*self.channels, code_dim
        self.register_buffer('pooled_mean', torch.zeros(width))
        self.register_buffer('pooled_scale', torch.ones(width))
        self.projection = nn.Linear(width, output, bias=False)
        nn.init.orthogonal_(self.projection.weight)
        self.readout = nn.Sequential(nn.Linear(width, output), nn.SiLU(), nn.Linear(output, output))
        nn.init.normal_(self.readout[-1].weight, std=.01)
        nn.init.zeros_(self.readout[-1].bias)

    def export_pooled(self, pooled):
        normalized = (pooled-self.pooled_mean)/self.pooled_scale
        return self.projection(normalized)+self.readout(normalized)


def compile_spatial_encoder(encoder, example):
    """Compile the tensor graph only, retaining ordinary checkpoint names.

    NumPy batch planning remains outside this call. Lazy cuEq bases are warmed
    first. Fullgraph rejects silent graph breaks; compilation failures propagate.
    """
    import torch._functorch.config
    import torch.backends.opt_einsum
    torch.backends.opt_einsum.enabled = False
    torch._functorch.config.backward_pass_autocast = 'off'
    with torch.no_grad():
        encoder(example)
    encoder.to(next(encoder.parameters()).device)
    torch._dynamo.config.recompile_limit = 8
    torch._dynamo.config.fail_on_recompile_limit_hit = True
    encoder.compile(fullgraph=True, dynamic=True, options={'emulate_precision_casts': True})
