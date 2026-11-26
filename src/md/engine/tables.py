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
