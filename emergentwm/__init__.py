"""EmergentWM v1.0 — collective fields from periodic atomic trajectories."""
from .spatial import (image, radius_graph, structural_descriptors, grid_cells, deposit_tsc,
                      deposit_raw, gather_tsc, observe_frame, metric_laplacian, metric_grad_sq,
                      radial_spectral)
from .projector import CollectiveProjector, nuisance_coordinates
from .spde import (STRIDE, DT_PS, MEMORY_PS, HYPOTHESIS_LADDER, EmergentState, ExplicitSPDE,
                   build_library, mdl_equation_bits)
from .fitting import FieldPath, fit_spde, multiscale_kernel_score
from .md_bridge import (ControlCalibration, GUIDANCE_ARMS, cage_diffusivity, probe_softness,
                        guided_md_descent, rotate_velocities, precursor_surgery)

__version__ = "1.0"
