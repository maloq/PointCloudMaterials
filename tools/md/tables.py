"""Single-element EAM/FS potential table reader with LAMMPS-compatible cubic splines."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class EAMTable:
    path: Path
    element: str
    mass: float
    cutoff: float
    dr: float
    drho: float
    embedding: np.ndarray
    density: np.ndarray
    pair_r: np.ndarray


def _cubic_spline(values):
    y = np.asarray(values, dtype=np.float64)
    slope = np.empty_like(y)
    slope[0] = y[1] - y[0]
    slope[1] = (y[2] - y[0]) / 2.0
    slope[-2] = (y[-1] - y[-3]) / 2.0
    slope[-1] = y[-1] - y[-2]
    slope[2:-2] = ((y[:-4] - y[4:]) + 8.0 * (y[3:-1] - y[1:-3])) / 12.0
    dy = y[1:] - y[:-1]
    return np.stack((y[:-1], slope[:-1], 3.0 * dy - 2.0 * slope[:-1] - slope[1:], slope[:-1] + slope[1:] - 2.0 * dy), axis=1)


def read_eam_fs(path) -> EAMTable:
    p = Path(path)
    lines = p.read_text(encoding='ascii').splitlines()
    element = lines[3].split()[1]
    nrho, drho, nr, dr, cut = lines[4].split()
    nrho, nr = int(nrho), int(nr)
    mass = float(lines[5].split()[1])
    vals = np.fromstring(' '.join(lines[6:]), sep=' ')
    return EAMTable(
        path=p, element=element, mass=mass, cutoff=float(cut),
        dr=float(dr), drho=float(drho),
        embedding=_cubic_spline(vals[:nrho]),
        density=_cubic_spline(vals[nrho:nrho + nr]),
        pair_r=_cubic_spline(vals[nrho + nr:]),
    )


@dataclass
class EAMAlloyTable:
    path: Path
    elements: tuple[str, ...]
    masses: tuple[float, ...]
    cutoff: float
    dr: float
    drho: float
    embedding: np.ndarray  # [S, nrho-1, 4]
    density: np.ndarray    # [S, nr-1, 4]  (rho_s(r) contributed by neighbor of species s)
    pair_r: np.ndarray     # [S, S, nr-1, 4] (symmetric r * phi_{s,t}(r))


def read_eam_alloy(path) -> EAMAlloyTable:
    """Read a multi-element LAMMPS setfl (.eam.alloy) table into cubic splines."""
    p = Path(path)
    lines = p.read_text(encoding='ascii').splitlines()
    toks3 = lines[3].split()
    n_elem = int(toks3[0])
    elements = tuple(toks3[1 : 1 + n_elem])
    nrho, drho, nr, dr, cut = lines[4].split()
    nrho, nr = int(nrho), int(nr)

    masses: list[float] = []
    embeds: list[np.ndarray] = []
    dens: list[np.ndarray] = []
    line_idx = 5

    def _consume_floats(count: int) -> np.ndarray:
        nonlocal line_idx
        buf: list[float] = []
        while len(buf) < count:
            buf.extend(float(x) for x in lines[line_idx].split())
            line_idx += 1
        return np.asarray(buf[:count], dtype=np.float64)

    for _ in range(n_elem):
        hdr = lines[line_idx].split()
        masses.append(float(hdr[1]))
        line_idx += 1
        embeds.append(_cubic_spline(_consume_floats(nrho)))
        dens.append(_cubic_spline(_consume_floats(nr)))

    pair_splines = np.empty((n_elem, n_elem, nr - 1, 4), dtype=np.float64)
    for i in range(n_elem):
        for j in range(i + 1):
            sp = _cubic_spline(_consume_floats(nr))
            pair_splines[i, j] = sp
            pair_splines[j, i] = sp

    return EAMAlloyTable(
        path=p,
        elements=elements,
        masses=tuple(masses),
        cutoff=float(cut),
        dr=float(dr),
        drho=float(drho),
        embedding=np.stack(embeds, axis=0),
        density=np.stack(dens, axis=0),
        pair_r=pair_splines,
    )
