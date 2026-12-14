"""MD-only phase observations, reused for controls and held-out comparisons."""

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from ovito.data import DataCollection, SimulationCell
from ovito.modifiers import PolyhedralTemplateMatchingModifier as PTM


class Observation:
    def __init__(self, mat, types, component_minimum=None):
        self.mat = mat
        self.component_minimum = component_minimum
        self.oxygen = types == 2
        self.n = len(types)
        self.data = DataCollection()
        self.data.objects.append(SimulationCell(pbc=(True, True, True)))
        self.data.create_particles(count=int(self.oxygen.sum()) if mat == "Al2O3" else self.n)
        self.ptm = PTM(rmsd_cutoff=0.1)
        if mat == "Carbon":
            for idx in (
                PTM.Type.CUBIC_DIAMOND,
                PTM.Type.HEX_DIAMOND,
                PTM.Type.GRAPHENE,
            ):
                self.ptm.structures[idx].enabled = True

    def __call__(self, q, box):
        box = np.asarray(box, float)
        x = np.mod(q.astype(float), box)
        sites = x[self.oxygen] if self.mat == "Al2O3" else x
        self.data.cell_[:, :3] = np.diag(box)
        self.data.particles_.create_property("Position", data=sites)
        self.data.apply(self.ptm)
        st = np.asarray(self.data.particles["Structure Type"])
        if self.mat == "Al2O3":
            # HCP oxygen framework and octahedral cations supported by that framework.
            hcp = st == 2
            al = x[~self.oxygen]
            ds, ii = cKDTree(sites, boxsize=box).query(al, k=7)
            octa = (ds[:, 5] < 2.35) & (ds[:, 6] >= 2.35) & (hcp[ii[:, :6]].sum(axis=1) >= 4)
            linked = np.zeros(len(sites), bool)
            linked[ii[octa, :6].ravel()] = True
            ordered = np.zeros(self.n, bool)
            ordered[self.oxygen] = hcp & linked
            ordered[~self.oxygen] = octa
            cutoff = 3.35
        elif self.mat == "Carbon":
            ordered = np.isin(st, [6, 7, 8])
            cutoff = 1.85
        else:
            ordered = np.isin(st, [1, 2, 3])
            cutoff = {"Ni": 3.2, "Fe": 3.45, "Al": 3.70, "LJ": 1.4}[self.mat]
        selected = x[ordered]
        if self.component_minimum is not None:
            self.components = []
        self.largest = len(selected) if len(selected) <= 1 else None
        histogram = np.bincount(st, minlength=9)[:9]
        if len(selected) <= 1:
            return 0, histogram
        ed = cKDTree(selected, boxsize=box).query_pairs(cutoff, output_type="ndarray")
        graph = coo_matrix(
            (np.ones(len(ed)), (ed[:, 0], ed[:, 1])),
            shape=(len(selected), len(selected)),
        )
        _, lab = connected_components(graph, directed=False)
        counts = np.bincount(lab)
        if self.component_minimum is not None:
            indices = np.flatnonzero(ordered)
            self.components = [
                indices[lab == k] for k in np.flatnonzero(counts >= self.component_minimum)
            ]
        self.largest = int(counts.max())
        return int(counts[counts >= 4].sum()), histogram
