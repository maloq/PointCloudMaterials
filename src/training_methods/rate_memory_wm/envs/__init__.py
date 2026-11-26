"""Unified Swarm Environments & Adapters: Toy Multiscale, 3D Lennard-Jones, EAM-Ni/LAMMPS, and Ala2."""
from .adapters import adapt_lammps_trajectories, generate_ala2_solvent_dataset, generate_from_config
from .lj3d import LJ3DSwarmConfig, build_fcc_supercell, generate_lj3d_swarm_dataset, lj_forces_and_energies
from .order_params import (
    compute_grid_physical_fields,
    compute_steinhardt_lechner_dellago,
    largest_cluster_masses,
)
from .schema import (
    SwarmTorchDataset,
    build_swarm_dataloaders,
    canonicalize_train_test_split,
    load_swarm_dataset,
    save_swarm_dataset,
)
from .toy_multiscale import ToyMultiscaleConfig, generate_toy_multiscale_dataset, slow_potential_2d

__all__ = [
    "LJ3DSwarmConfig",
    "SwarmTorchDataset",
    "ToyMultiscaleConfig",
    "adapt_lammps_trajectories",
    "build_fcc_supercell",
    "build_swarm_dataloaders",
    "canonicalize_train_test_split",
    "compute_grid_physical_fields",
    "compute_steinhardt_lechner_dellago",
    "generate_ala2_solvent_dataset",
    "generate_from_config",
    "generate_lj3d_swarm_dataset",
    "generate_toy_multiscale_dataset",
    "largest_cluster_masses",
    "lj_forces_and_energies",
    "load_swarm_dataset",
    "save_swarm_dataset",
    "slow_potential_2d",
]
