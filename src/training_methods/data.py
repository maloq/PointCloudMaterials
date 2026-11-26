"""Point-cloud datasets, augmentations, and Lightning/PyTorch DataLoaders on top of src.md."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pytorch_lightning as pl
import torch
from torch.utils.data import DataLoader, Dataset

from src.md.trajectory import Trajectory
from src.runtime.paths import resolve_path


def crop_to_num_points(points: torch.Tensor, num_points: int | None) -> torch.Tensor:
    """Keep the nearest `num_points` points in a (B, N, 3) cloud."""
    if num_points is None or num_points >= points.shape[1]:
        return points
    d2 = points.float().square().sum(dim=-1)
    idx = d2.topk(k=int(num_points), dim=1, largest=False).indices
    return points.gather(1, idx.unsqueeze(-1).expand(-1, -1, 3))


def shift_to_neighbor(
    points: torch.Tensor,
    *,
    neighbor_k: int = 8,
    max_relative_distance: float = 0.0,
) -> torch.Tensor:
    """Recenter each cloud on a randomly sampled near-origin neighbor."""
    b, n, _ = points.shape
    coords = points.float()
    d2 = coords.square().sum(dim=-1)
    d2 = d2.masked_fill(d2 <= 1e-12, float("inf"))
    k = min(int(neighbor_k), max(1, n - 1))
    nearest = d2.topk(k=k, dim=1, largest=False).indices
    mask = torch.zeros((b, n), dtype=torch.bool, device=points.device)
    mask.scatter_(1, nearest, True)
    if max_relative_distance > 0.0:
        diag = (coords.amax(dim=1) - coords.amin(dim=1)).norm(dim=-1)
        mask |= (d2 > 1e-12) & (d2 <= (diag * max_relative_distance).square().unsqueeze(1))
    idx = torch.multinomial(mask.float(), num_samples=1).squeeze(1)
    offsets = points[torch.arange(b, device=points.device), idx]
    return points - offsets.unsqueeze(1)


def random_rotation_matrices(batch: int, device: torch.device, dtype: torch.dtype, max_deg: float = 180.0) -> torch.Tensor:
    """Sample SO(3) rotation matrices (uniform when max_deg >= 180, else axis-angle <= max_deg)."""
    if max_deg >= 180.0:
        m = torch.randn((batch, 3, 3), device=device, dtype=torch.float32)
        q, r = torch.linalg.qr(m)
        signs = torch.sign(torch.diagonal(r, dim1=-2, dim2=-1))
        signs = torch.where(signs == 0, torch.ones_like(signs), signs)
        q = q * signs.unsqueeze(-2)
        det = torch.linalg.det(q)
        q[:, :, 0] *= det.unsqueeze(-1)
        return q.to(dtype)
    axis = torch.randn((batch, 3), device=device, dtype=torch.float32)
    axis = axis / axis.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    angle = (torch.rand((batch,), device=device) * 2.0 - 1.0) * math.radians(max_deg)
    c, s = angle.cos(), angle.sin()
    kx, ky, kz = axis.unbind(-1)
    zero = torch.zeros_like(kx)
    K = torch.stack(
        [
            torch.stack([zero, -kz, ky], -1),
            torch.stack([kz, zero, -kx], -1),
            torch.stack([-ky, kx, zero], -1),
        ],
        dim=-2,
    )
    eye = torch.eye(3, device=device).expand(batch, 3, 3)
    return (eye + s[:, None, None] * K + (1.0 - c)[:, None, None] * (K @ K)).to(dtype)


def augment_point_cloud(points: torch.Tensor, cfg: dict[str, Any] | None = None) -> torch.Tensor:
    """Apply config-driven 3D geometric augmentations to a (B, N, 3) tensor."""
    if not cfg:
        return points
    x = points.clone()
    b, n, _ = x.shape

    if cfg.get("neighbor_view", False):
        x = shift_to_neighbor(
            x,
            neighbor_k=int(cfg.get("neighbor_k", 8)),
            max_relative_distance=float(cfg.get("neighbor_max_relative_distance", 0.0)),
        )

    view_points = cfg.get("view_points")
    if view_points is not None:
        x = crop_to_num_points(x, int(view_points))
        n = x.shape[1]

    rot_mode = str(cfg.get("rotation_mode", "none")).lower()
    if rot_mode != "none":
        max_deg = 180.0 if rot_mode in ("so3", "random", "full") else float(cfg.get("rotation_deg", 15.0))
        rot = random_rotation_matrices(b, x.device, x.dtype, max_deg=max_deg)
        x = x @ rot.transpose(1, 2)

    mirror_prob = float(cfg.get("mirror_prob", 0.0))
    if mirror_prob > 0.0:
        flip = torch.rand((b, 1, 1), device=x.device) < mirror_prob
        x = torch.where(flip, x * torch.tensor([-1.0, 1.0, 1.0], device=x.device, dtype=x.dtype), x)

    strain_std = float(cfg.get("strain_std", 0.0))
    if strain_std > 0.0:
        eps = torch.randn((b, 3, 3), device=x.device, dtype=x.dtype) * strain_std
        eps = 0.5 * (eps + eps.transpose(1, 2))
        if cfg.get("strain_volume_preserve", True):
            trace = eps.diagonal(dim1=-2, dim2=-1).mean(-1, keepdim=True)
            eps = eps - trace.unsqueeze(-1) * torch.eye(3, device=x.device, dtype=x.dtype)
        x = x @ (torch.eye(3, device=x.device, dtype=x.dtype) + eps).transpose(1, 2)

    jitter_std = float(cfg.get("jitter_std", 0.0))
    if jitter_std > 0.0:
        center = x.norm(dim=-1, keepdim=True) < 1e-6
        x = x + torch.randn_like(x) * jitter_std * (~center).to(x.dtype)

    drop_ratio = float(cfg.get("drop_ratio", 0.0))
    if drop_ratio > 0.0:
        keep = torch.rand((b, n), device=x.device) >= drop_ratio
        keep[:, 0] = True  # preserve center
        x = x * keep.unsqueeze(-1)

    return x


def extract_patches_from_trajectory(
    trajectory_path: str | Path,
    *,
    num_points: int = 80,
    sequence_length: int = 1,
    frame_stride: int = 1,
    frame_indices: list[int] | None = None,
    atoms_per_frame: int = 256,
    scale: float = 1.0,
    seed: int = 0,
) -> dict[str, np.ndarray]:
    """Extract centered local kNN patches (or temporal sequences) directly from any src.md Trajectory."""
    traj = Trajectory(resolve_path(trajectory_path))
    rng = np.random.default_rng(seed)
    seq = max(1, int(sequence_length))
    half = seq // 2

    if frame_indices is None:
        start, stop = half, len(traj) - (seq - 1 - half)
        frames = list(range(start, max(start, stop), max(1, int(frame_stride))))
    else:
        frames = [int(f) for f in frame_indices if half <= int(f) < len(traj) - (seq - 1 - half)]

    patches = []
    frame_ids = []
    atom_ids = []

    for f_idx in frames:
        center_frame = traj[f_idx]
        n_atoms = len(center_frame.positions)
        k_pick = min(int(atoms_per_frame), n_atoms)
        chosen = rng.choice(n_atoms, size=k_pick, replace=False)
        if seq == 1:
            vecs, _ = center_frame.knn(chosen, num_points)
            patches.append(vecs[..., :3].astype(np.float32) / float(scale))
        else:
            seq_vecs = []
            for dt in range(-half, seq - half):
                fr = traj[f_idx + dt]
                vecs, _ = fr.knn(chosen, num_points)
                seq_vecs.append(vecs[..., :3].astype(np.float32) / float(scale))
            patches.append(np.stack(seq_vecs, axis=1))  # (A, T, N, 3)
        frame_ids.append(np.full(k_pick, f_idx, dtype=np.int64))
        atom_ids.append(chosen.astype(np.int64))

    return {
        "points": np.concatenate(patches, axis=0),
        "frame_index": np.concatenate(frame_ids, axis=0),
        "atom_index": np.concatenate(atom_ids, axis=0),
    }


class LocalPatchDataset(Dataset):
    """Dict-based PyTorch dataset wrapping in-memory arrays or loaded .npz / Trajectory patches."""

    def __init__(self, arrays: dict[str, np.ndarray], indices: np.ndarray | None = None):
        self.arrays = arrays
        self.indices = np.arange(len(next(iter(arrays.values())))) if indices is None else np.asarray(indices)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        row = int(self.indices[idx])
        return {k: torch.as_tensor(v[row]) for k, v in self.arrays.items()}


def load_dataset_arrays(cfg: dict[str, Any]) -> dict[str, np.ndarray]:
    """Load dataset arrays from an `.npz` file or extract local patches from a `Trajectory`."""
    if cfg.get("npz_path"):
        with np.load(resolve_path(cfg["npz_path"]), allow_pickle=False) as data:
            return {k: np.asarray(data[k]) for k in data.files}
    if cfg.get("trajectory_path"):
        return extract_patches_from_trajectory(
            cfg["trajectory_path"],
            num_points=int(cfg.get("num_points", 80)),
            sequence_length=int(cfg.get("sequence_length", 1)),
            frame_stride=int(cfg.get("frame_stride", 1)),
            frame_indices=cfg.get("frame_indices"),
            atoms_per_frame=int(cfg.get("atoms_per_frame", 256)),
            scale=float(cfg.get("coordinate_scale", 1.0)),
            seed=int(cfg.get("seed", 0)),
        )
    raise ValueError("Data config must specify either `npz_path` or `trajectory_path`.")


def split_indices(
    n: int,
    *,
    val_fraction: float = 0.1,
    test_fraction: float = 0.1,
    seed: int = 0,
    split_array: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    if split_array is not None:
        arr = np.asarray(split_array)
        if arr.dtype.kind in ("U", "S", "O"):
            return {name: np.flatnonzero(arr == name) for name in ("train", "val", "test")}
        return {"train": np.flatnonzero(arr == 0), "val": np.flatnonzero(arr == 1), "test": np.flatnonzero(arr == 2)}
    perm = np.random.default_rng(seed).permutation(n)
    n_test = int(round(n * test_fraction))
    n_val = int(round(n * val_fraction))
    return {
        "test": perm[:n_test],
        "val": perm[n_test : n_test + n_val],
        "train": perm[n_test + n_val :],
    }


def _to_dict(cfg: Any) -> dict[str, Any]:
    if isinstance(cfg, dict):
        return cfg
    try:
        from omegaconf import OmegaConf

        return OmegaConf.to_container(cfg, resolve=True)
    except Exception:
        return dict(cfg)


class PointCloudDataModule(pl.LightningDataModule):
    """Unified Lightning DataModule for Contrastive and Temporal SSL."""

    def __init__(self, cfg: Any, arrays: dict[str, np.ndarray] | None = None):
        super().__init__()
        self.cfg = _to_dict(cfg)
        self._arrays = arrays
        self.train_ds: LocalPatchDataset | None = None
        self.val_ds: LocalPatchDataset | None = None
        self.test_ds: LocalPatchDataset | None = None

    def setup(self, stage: str | None = None) -> None:
        if self.train_ds is not None:
            return
        arrays = self._arrays if self._arrays is not None else load_dataset_arrays(self.cfg)
        n = len(next(iter(arrays.values())))
        splits = split_indices(
            n,
            val_fraction=float(self.cfg.get("val_fraction", 0.1)),
            test_fraction=float(self.cfg.get("test_fraction", 0.1)),
            seed=int(self.cfg.get("seed", 0)),
            split_array=arrays.get("split"),
        )
        data_arrays = {k: v for k, v in arrays.items() if k != "split"}
        self.train_ds = LocalPatchDataset(data_arrays, splits["train"])
        self.val_ds = LocalPatchDataset(data_arrays, splits["val"]) if len(splits["val"]) else self.train_ds
        self.test_ds = LocalPatchDataset(data_arrays, splits["test"]) if len(splits["test"]) else self.val_ds

    def _loader(self, ds: Dataset, *, shuffle: bool) -> DataLoader:
        return DataLoader(
            ds,
            batch_size=int(self.cfg.get("batch_size", 64)),
            shuffle=shuffle,
            num_workers=int(self.cfg.get("num_workers", 0)),
            pin_memory=bool(self.cfg.get("pin_memory", torch.cuda.is_available())),
            drop_last=shuffle and len(ds) >= int(self.cfg.get("batch_size", 64)),
        )

    def train_dataloader(self) -> DataLoader:
        return self._loader(self.train_ds, shuffle=True)

    def val_dataloader(self) -> DataLoader:
        return self._loader(self.val_ds, shuffle=False)

    def test_dataloader(self) -> DataLoader:
        return self._loader(self.test_ds, shuffle=False)


def build_dataloaders(
    cfg: dict[str, Any],
    arrays: dict[str, np.ndarray] | None = None,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Create (train, val, test) PyTorch DataLoaders from a data config dict."""
    dm = PointCloudDataModule(cfg, arrays=arrays)
    dm.setup()
    return dm.train_dataloader(), dm.val_dataloader(), dm.test_dataloader()
