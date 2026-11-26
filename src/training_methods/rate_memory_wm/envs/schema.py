"""Unified Swarm Dataset container, Zarr/NPZ/HDF5 I/O, and train/test-only DataLoaders."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from src.runtime.paths import resolve_path


def canonicalize_train_test_split(
    n: int,
    *,
    split_array: np.ndarray | None = None,
    test_fraction: float = 0.2,
    seed: int = 0,
) -> dict[str, np.ndarray]:
    """Enforce repository train/test-only split policy: map all non-train roles to 'test'."""
    if split_array is not None:
        arr = np.asarray(split_array)
        if arr.dtype.kind in ("U", "S", "O"):
            s = np.asarray([str(x).strip().lower() for x in arr])
            train_idx = np.flatnonzero(s == "train")
            test_idx = np.flatnonzero(s != "train")
            return {"train": train_idx, "test": test_idx}
        train_idx = np.flatnonzero(arr == 0)
        test_idx = np.flatnonzero(arr != 0)
        return {"train": train_idx, "test": test_idx}

    perm = np.random.default_rng(int(seed)).permutation(n)
    n_test = max(1, int(round(n * float(test_fraction))))
    return {
        "test": np.sort(perm[:n_test]),
        "train": np.sort(perm[n_test:]),
    }


def save_swarm_dataset(path: str | Path, arrays: dict[str, np.ndarray], metadata: dict[str, Any] | None = None) -> Path:
    """Save unified swarm dataset to Zarr directory (`.zarr`), HDF5 (`.h5`), or compressed `.npz`."""
    out = Path(path)
    meta = dict(metadata or {})
    if out.suffix == ".zarr":
        import zarr

        out.parent.mkdir(parents=True, exist_ok=True)
        store = zarr.open_group(str(out), mode="w")
        for k, v in arrays.items():
            arr = np.asarray(v)
            chunks = (min(16, max(1, len(arr))),) + arr.shape[1:]
            store.create_dataset(k, data=arr, chunks=chunks, overwrite=True)
        store.attrs["metadata"] = meta
        return out

    if out.suffix in (".h5", ".hdf5"):
        import h5py

        out.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(out, "w") as f:
            for k, v in arrays.items():
                f.create_dataset(k, data=np.asarray(v), compression="gzip", compression_opts=4)
            f.attrs["metadata_json"] = json.dumps(meta, default=str)
        return out

    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **arrays)
    out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2, default=str) + "\n")
    return out


def load_swarm_dataset(path: str | Path) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Load unified swarm dataset from `.zarr`, `.h5`/`.hdf5`, or `.npz`."""
    p = resolve_path(path)
    if p.suffix == ".zarr" or (p.is_dir() and (p / ".zgroup").exists()):
        import zarr

        store = zarr.open_group(str(p), mode="r")
        arrays = {k: np.asarray(store[k][:]) for k in store.array_keys()}
        meta = dict(store.attrs.get("metadata", {}))
        return arrays, meta

    if p.suffix in (".h5", ".hdf5"):
        import h5py

        with h5py.File(p, "r") as f:
            arrays = {k: np.asarray(f[k][:]) for k in f.keys()}
            raw_meta = f.attrs.get("metadata_json", "{}")
            meta = json.loads(raw_meta) if isinstance(raw_meta, str) else {}
        return arrays, meta

    with np.load(p, allow_pickle=False) as data:
        arrays = {k: np.asarray(data[k]) for k in data.files}
    meta_file = p.with_suffix(".meta.json")
    meta = json.loads(meta_file.read_text()) if meta_file.is_file() else {}
    return arrays, meta


# Audit-only fields that must NEVER be transferred as model inputs during training
AUDIT_ONLY_KEYS = frozenset({"temperature_audit", "source_id", "split", "anchor_regime"})


class SwarmTorchDataset(Dataset):
    """PyTorch Dataset exposing unified swarm tensors with train-fitted field normalization."""

    def __init__(
        self,
        arrays: dict[str, np.ndarray],
        indices: np.ndarray,
        *,
        field_mean: np.ndarray | None = None,
        field_std: np.ndarray | None = None,
    ):
        self.indices = np.asarray(indices, dtype=np.int64)
        self.tensors: dict[str, np.ndarray] = {
            k: v for k, v in arrays.items() if k not in AUDIT_ONLY_KEYS and np.asarray(v).dtype.kind in ("f", "i", "u", "b")
        }
        self.field_mean = field_mean
        self.field_std = field_std

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        row = int(self.indices[idx])
        item: dict[str, torch.Tensor] = {}
        for k, arr in self.tensors.items():
            val = np.asarray(arr[row])
            if self.field_mean is not None and self.field_std is not None and k in ("fields_curr", "fields_swarm_fut"):
                val = (val.astype(np.float32) - self.field_mean) / self.field_std
            item[k] = torch.as_tensor(val)
        return item


def build_swarm_dataloaders(
    data_cfg: dict[str, Any],
    *,
    arrays: dict[str, np.ndarray] | None = None,
) -> tuple[DataLoader, DataLoader, dict[str, Any]]:
    """Construct strictly disjoint train and test DataLoaders with train-only field standardization."""
    meta: dict[str, Any] = {}
    if arrays is None:
        if data_cfg.get("swarm_path"):
            arrays, meta = load_swarm_dataset(data_cfg["swarm_path"])
        elif data_cfg.get("generator"):
            from .adapters import generate_from_config

            arrays, meta = generate_from_config(data_cfg)
        else:
            raise ValueError("Swarm data config requires either `swarm_path` or `generator`.")

    n_total = len(next(iter(arrays.values())))
    splits = canonicalize_train_test_split(
        n_total,
        split_array=arrays.get("split"),
        test_fraction=float(data_cfg.get("test_fraction", 0.2)),
        seed=int(data_cfg.get("seed", 0)),
    )
    train_idx, test_idx = splits["train"], splits["test"]

    # Fit physical-field standardization strictly on train anchors
    field_mean, field_std = None, None
    if "fields_curr" in arrays and bool(data_cfg.get("normalize_fields", True)):
        tr_fields = arrays["fields_curr"][train_idx].astype(np.float64)
        reduce_axes = tuple(range(tr_fields.ndim - 1))
        field_mean = tr_fields.mean(axis=reduce_axes).astype(np.float32)
        field_std = np.maximum(tr_fields.std(axis=reduce_axes), 1e-5).astype(np.float32)

    train_ds = SwarmTorchDataset(arrays, train_idx, field_mean=field_mean, field_std=field_std)
    test_ds = SwarmTorchDataset(arrays, test_idx, field_mean=field_mean, field_std=field_std)

    bs = int(data_cfg.get("batch_size", 64))
    workers = int(data_cfg.get("num_workers", 0))
    train_loader = DataLoader(train_ds, batch_size=min(bs, max(1, len(train_ds))), shuffle=True, num_workers=workers)
    test_loader = DataLoader(test_ds, batch_size=min(bs, max(1, len(test_ds))), shuffle=False, num_workers=workers)

    info = {
        "n_total": n_total,
        "n_train": int(len(train_idx)),
        "n_test": int(len(test_idx)),
        "train_indices": train_idx,
        "test_indices": test_idx,
        "field_mean": field_mean.tolist() if field_mean is not None else None,
        "field_std": field_std.tolist() if field_std is not None else None,
        "metadata": meta,
    }
    return train_loader, test_loader, info
