"""Optional execution acceleration for SpatialESEN."""
from __future__ import annotations

from types import MethodType
import torch


def _permutation(x: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    if torch.is_autocast_enabled("cuda"):
        x = x.to(torch.get_autocast_dtype("cuda"))
    return x.index_select(1, indices)


def _so2_forward(self, x: torch.Tensor, x_edge: torch.Tensor):
    edges = len(x_edge)
    x = _permutation(x, self._esen_to_m)
    if self.rad_func is not None:
        x_edge = self.rad_func(x_edge)
    scalar = x.narrow(1, 0, self.mappingReduced.m_size[0]).reshape(edges, -1)
    if self.rad_func is not None:
        scalar = scalar * x_edge.narrow(1, 0, self.fc_m0.in_features)
    scalar = self.fc_m0(scalar)
    extra = None
    if self.extra_m0_output_channels is not None:
        extra = scalar.narrow(-1, 0, self.extra_m0_output_channels)
        scalar = scalar.narrow(
            -1, self.extra_m0_output_channels, self.fc_m0.out_features - self.extra_m0_output_channels
        )
    out = [scalar.reshape(edges, -1, self.m_output_channels)]
    offset = self.mappingReduced.m_size[0]
    radial_offset = self.fc_m0.in_features
    for m in range(1, self.mmax + 1):
        width = self.so2_m_conv[m - 1].fc.in_features
        value = x.narrow(1, offset, 2 * self.mappingReduced.m_size[m]).reshape(edges, 2, -1)
        if self.rad_func is not None:
            value = value * x_edge.narrow(1, radial_offset, width).reshape(edges, 1, width)
        value = self.so2_m_conv[m - 1](value)
        out.append(value.reshape(edges, -1, self.m_output_channels))
        offset += 2 * self.mappingReduced.m_size[m]
        radial_offset += width
    result = _permutation(torch.cat(out, dim=1), self._esen_from_m)
    return (result, extra) if self.extra_m0_output_channels is not None else result


def index_permutations(geometry) -> None:
    from .esen_vendor.nn.so2_layers import SO2_Convolution

    for module in geometry.modules():
        if not isinstance(module, SO2_Convolution):
            continue
        matrix = module.mappingReduced.to_m
        module.register_buffer("_esen_to_m", matrix.argmax(1), persistent=False)
        module.register_buffer("_esen_from_m", matrix.argmax(0), persistent=False)
        module.forward = MethodType(_so2_forward, module)


def compile_blocks(geometry) -> None:
    import torch._functorch.config

    torch._functorch.config.backward_pass_autocast = "off"
    options = {"emulate_precision_casts": True}
    geometry.degree_embedding.compile(fullgraph=True, dynamic=True, options=options)
    for block in geometry.blocks:
        block.compile(fullgraph=True, dynamic=True, options=options)
    geometry.norm.compile(fullgraph=True, dynamic=True, options=options)


def configure(geometry, variant: str = "eager") -> None:
    if "indexed" in variant:
        index_permutations(geometry)
    if variant.startswith("compiled"):
        compile_blocks(geometry)
