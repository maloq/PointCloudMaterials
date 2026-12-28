"""Periodic spatial operators on the public geometry of an observed history."""

import math
from typing import NamedTuple
import torch

from .codes import DEGREES, DIMS, GROUPS
from .gpu_fields import harmonics


class Geometry(NamedTuple):
    side: int
    radial: torch.Tensor
    color: torch.Tensor
    inverse_color: torch.Tensor
    inner: torch.Tensor
    pitch: torch.Tensor
    atoms: int | torch.Tensor | None = None
    density_kernel: torch.Tensor | None = None
    directional: torch.Tensor | None = None

    def apply(self, x, kernel):
        """Apply the same real, periodic scalar convolution to every component."""
        return self._filter(x, self._spectrum(x), kernel)

    def _spectrum(self, x):
        grid = x.float().unflatten(-2, (self.side,) * 3)
        return torch.fft.rfftn(grid, dim=(-4, -3, -2))

    def shells(self, x):
        """One forward FFT and one batched inverse over the two masks."""
        spec = self._spectrum(x)
        masks = torch.stack((self.inner, self.radial), 1)
        shape = masks.shape[:2] + (1,) * (x.ndim - 3) + masks.shape[2:]
        return self._inverse(spec[:, None] * masks.view(shape)).unbind(1)

    def _filter(self, x, spec, kernel):
        # The spatial axis precedes the component axis, with optional time axes.
        shape = (len(x),) + (1,) * (x.ndim - 3) + kernel.shape[1:]
        return self._inverse(spec * kernel.view(shape))

    def _inverse(self, spec):
        # The forward transform accepts only FP32 here, hence complex64 spectra.
        return torch.fft.irfftn(spec, s=(self.side,) * 3, dim=(-4, -3, -2)).flatten(-4, -2)

    def neighbors(self, x):
        return self.apply(x, self.radial)

    def inner_neighbors(self, x):
        return self.apply(x, self.inner)

    def steer(self, scalar, angular):
        """One projected scalar and one multipole per degree, in both directions."""
        if self.directional is None:
            raise ValueError("Directional messages require geometry(..., steerable_shells=True)")
        spec = self._spectrum(torch.cat((scalar, angular), -1))
        # Contract over m before the inverse. No site-by-neighbor tensors or
        # dense products between multipoles are needed.
        dots = (spec[..., GROUPS:] * self.directional).split(DIMS, -1)
        div = torch.stack([v.sum(-1) for v in dots], -1)
        sources = spec[..., :GROUPS].split(1, -1)
        grad = torch.cat([s * k for s, k in zip(sources, self.directional.split(DIMS, -1))], -1)
        result = self._inverse(torch.cat((div, grad), -1))
        return result[..., :GROUPS], result[..., GROUPS:]

    def color_noise(self, x):
        return self.apply(x, self.color)

    def whiten_and_color(self, shift, noise):
        """Filter the KL displacement and the independent draw in one FFT batch."""
        pair = torch.stack((shift, noise), 1)
        masks = torch.stack((self.inverse_color, self.color), 1)
        shape = masks.shape[:2] + (1,) * (shift.ndim - 3) + masks.shape[2:]
        return self._inverse(self._spectrum(pair) * masks.view(shape)).unbind(1)

    def whiten(self, x):
        return self.apply(x, self.inverse_color)


def _directional_spectrum(side, radial):
    """W(|r|/r0) times unit-normalized real Y_l(r_hat), l=1 is (-y,z,-x)."""
    half = side // 2
    axis = torch.arange(-half, half + 1, device=radial.device, dtype=torch.float32)
    # FFT convolution indexes i-j. Use the direction from i to j.
    r = -torch.stack(torch.meshgrid(axis, axis, axis, indexing="ij"), -1)
    r[half, half, half] = 1.  # finite direction at the zero-weight origin
    basis = harmonics(r, DEGREES)
    basis = torch.cat([block * math.sqrt(4 * math.pi / dim)
                       for block, dim in zip(basis.split(DIMS, -1), DIMS)], -1)
    if side % 2 == 0:
        # Average equally short MIC images independently along each tied axis.
        # This cancels each odd component on its own Nyquist plane.
        for dim in range(3):
            left, middle, right = basis.split((1, side - 1, 1), dim)
            basis = torch.cat(((left + right) * .5, middle), dim)
    basis = basis.roll((-half,) * 3, (0, 1, 2))
    # Keep the imaginary spectra of the odd degrees.
    return torch.fft.rfftn(radial[..., None] * basis, dim=(1, 2, 3))


def geometry(side, pitch, interaction, noise_radius, mix, *, atoms=None, steerable_shells=False):
    """pitch is L/(g*r0) at initialization, one value per history.

    The noise filter F=(I+aW)/||I+aW||_row has positive spectrum since
    W is symmetric, row stochastic, has zero diagonal, and 0 <= a < 1.
    If no neighbor falls in the radius, W is zero. No trainable side input.
    """
    if side < 5 or pitch.ndim != 1 or min(interaction, noise_radius) <= 0 or not 0 <= mix < 1:
        raise ValueError("Invalid spatial operator")
    if atoms is not None:
        if torch.is_tensor(atoms):
            if atoms.shape != pitch.shape or atoms.device != pitch.device:
                raise ValueError("Expected one atom count per history on the pitch device")
        elif atoms < 0:
            raise ValueError("Expected nonnegative atom count")
    axis = torch.arange(side, device=pitch.device, dtype=torch.float32)
    axis = torch.minimum(axis, side - axis).square()
    d2 = (axis[:, None, None] + axis[None, :, None] + axis[None, None, :]) * pitch[
        :, None, None, None
    ].float().square()

    def shell(radius):
        w = (1 - d2 / (radius**2)).clamp_min(0).square() * (d2 > 0)
        return w / w.sum((1, 2, 3), keepdim=True).clamp_min(1.0e-12)

    def spectrum(w):
        return torch.fft.rfftn(w, dim=(1, 2, 3)).real.contiguous().unsqueeze(-1)

    w = shell(noise_radius)
    scale = (1 + mix**2 * w.square().sum((1, 2, 3), keepdim=True)).sqrt()
    color = (1 + mix * spectrum(w)) / scale[..., None]
    radial = shell(interaction)
    return Geometry(
        side,
        spectrum(radial),
        color,
        color.reciprocal(),
        spectrum(shell(interaction * 2 / 3)),
        pitch,
        atoms,
        directional=_directional_spectrum(side, radial) if steerable_shells else None,
    )
