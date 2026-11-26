"""Periodic local/regional atomic observations backed directly by src.md."""
from src.md.descriptors.observables import RegionalMeasurements, measure_frame as _measure_frame
from src.md.trajectory import Trajectory


class Source:
    """Thin adapter over unified src.md.Trajectory for center-relative (Q, V) patches."""

    def __init__(self, source, nearest=80):
        self.traj = Trajectory(source)
        self.nearest = int(nearest)
        self.ids = self.traj.atom_ids

    def frame(self, index):
        f = self.traj[int(index)]
        return f.positions, f.velocities, f.box

    def patches(self, index, atom_ids, *, nearest=None):
        k = self.nearest if nearest is None else int(nearest)
        return self.traj[int(index)].knn(atom_ids, k, by_id=True)


def regional_modules(c, radii, device):
    ctx = c['context']
    return [
        RegionalMeasurements(
            r,
            radial_channels=ctx['radial_channels'],
            max_ell=ctx['max_ell'],
            shell_fractions=ctx['shell_fractions'],
            shell_width_fraction=ctx['shell_width_fraction'],
        ).to(device).eval()
        for r in radii
    ]


def measure_frame(reader, frame_idx, centers, modules, batch_size):
    return _measure_frame(reader.traj[int(frame_idx)], centers, modules, batch_size, by_id=True)
