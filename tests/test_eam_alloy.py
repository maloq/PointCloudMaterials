"""Independent double-precision checks of setfl interpolation, forces and dynamics."""
import hashlib
import shutil
import sys

import numpy as np
import pytest

from tools.md import fast_eam_gpu as eam
from tools.md import generate
from tools.md.tables import read_eam_alloy


@pytest.fixture(scope="module")
def table():
    path, _ = eam.POTENTIALS["AlNi"]
    return read_eam_alloy(path)


def test_setfl(table):
    digest = "e0c4b32cbf05f8044540fb5ebe220171aa4f2915d98040e6cbce1a1f8e2f582b"
    assert hashlib.sha256(table.path.read_bytes()).hexdigest() == digest
    assert eam.POTENTIALS["AlNi"] == (table.path, digest)
    assert table.elements == ("Ni", "Al")
    assert table.masses == (58.71, 26.982)
    assert table.cutoff == pytest.approx(6.28721)
    assert table.embedding.shape == table.density.shape == (2, 9999, 4)
    assert table.pair_r.shape == (2, 2, 9999, 4)
    for array in (table.embedding, table.density, table.pair_r):
        assert np.isfinite(array).all() and np.isfinite(array.astype("f4")).all()
    np.testing.assert_array_equal(table.pair_r[0, 1], table.pair_r[1, 0])
    assert not np.array_equal(table.density[0], table.density[1])


def _spline(coefficients, x, spacing):
    u = x / spacing
    k = min(int(u), len(coefficients)-1)
    t = min(u-k, 1.)
    a, b, c, d = coefficients[k]
    return a + b*t + c*t**2 + d*t**3, (b + 2*c*t + 3*d*t**2) / spacing


def _reference(table, q, types, box):
    """Count each unordered pair once, then apply equal and opposite forces."""
    rho = np.zeros(len(q))
    pairs = []
    energy = 0.
    for i, ti in enumerate(types):
        for j in range(i):
            tj = types[j]
            delta = q[i] - q[j]
            delta -= box*np.rint(delta/box)
            r = np.linalg.norm(delta)
            if r >= table.cutoff:
                continue
            ri, di = _spline(table.density[ti], r, table.dr)
            rj, dj = _spline(table.density[tj], r, table.dr)
            rho[i] += rj
            rho[j] += ri
            z, dz = _spline(table.pair_r[ti, tj], r, table.dr)
            energy += z/r
            pairs.append((i, j, delta/r, di, dj, dz/r - z/r**2))
    fp = np.empty_like(rho)
    for i, ti in enumerate(types):
        f, fp[i] = _spline(table.embedding[ti], rho[i], table.drho)
        energy += f
    forces = np.zeros_like(q)
    for i, j, direction, di, dj, dphi in pairs:
        force = -direction*(dphi + fp[i]*dj + fp[j]*di)
        forces[i] += force
        forces[j] -= force
    return energy, forces


def _cluster():
    q = np.array([[0., 0., 0.], [2.57, .1, -.08], [1.1, 2.31, .06],
                  [1.37, .88, 2.14], [-1.27, 1.03, 1.98], [3.7, 2.25, 1.1]])
    return q + 8, np.array([0, 1, 1, 0, 1, 0], np.int32), np.full(3, 16.)


def test_force_is_negative_gradient(table):
    q, types, box = _cluster()
    _, force = _reference(table, q, types, box)
    numerical = np.empty_like(q)
    h = 1.e-5
    for k in np.ndindex(q.shape):
        d = np.zeros_like(q)
        d[k] = h
        numerical[k] = (_reference(table, q-d, types, box)[0] -
                        _reference(table, q+d, types, box)[0]) / (2*h)
    assert np.abs(force - numerical).max() < 1.e-6
    np.testing.assert_allclose(force.sum(0), 0, atol=1.e-12)


@pytest.mark.parametrize("atoms,name,a,cells", [(2048, "fcc", 3.64, 8), (8192, "b2", 2.88, 16)])
def test_alloy_bulk_and_npz(tmp_path, atoms, name, a, cells):
    q, box, lattice, types = generate.init_bulk("AlNi", atoms)
    assert lattice == name and q.shape == (atoms, 3)
    np.testing.assert_allclose(box, np.full(3, a*cells))
    assert ((q >= 0) & (q < box)).all() and len(np.unique(q, axis=0)) == atoms
    delta = q - box*np.rint(q/box)
    neighbors = (np.linalg.norm(delta, axis=1) < 6.28721 + .6).sum() - 1
    assert neighbors == (112 if name == "b2" else 134)
    np.testing.assert_array_equal(types, np.tile([0, 1], atoms//2))
    if name == "b2":
        np.testing.assert_allclose(q/a, np.rint(q/a - types[:, None]*.5) + types[:, None]*.5)
    path = tmp_path/"alloy.npz"
    positions = np.stack([q, q]).astype("f2")
    generate.save_npz(path, q_f16=positions, v_f16=np.zeros_like(positions),
                      box_f32=np.tile(box, (2, 1)).astype("f4"), th_f64=np.zeros((2, 3)),
                      pxyz_f64=np.zeros((2, 3)), md_step=np.array([0, 100]), max_err=0.02,
                      meta=dict(material="AlNi"), types=types)
    with np.load(path) as a:
        assert a["types"].dtype == np.uint8
        np.testing.assert_array_equal(a["types"], types+1)
        np.testing.assert_allclose(np.diff(a["md_step"])*.001, .1)


def test_thermal_velocities(table):
    types = np.array([[0, 1, 1, 0], [1, 0, 1, 0]])
    v = eam.thermal_velocities("AlNi", 4, 2500., seed=43, batches=2, types=types)
    mass = np.asarray(table.masses)[types][..., None]
    raw = np.random.default_rng(43).standard_normal(v.shape)*np.sqrt(eam.KB_EV*2500*eam.ACCEL_CONV/mass)
    np.testing.assert_allclose(v, raw - (mass*raw).sum(1, keepdims=True)/mass.sum(1, keepdims=True))
    np.testing.assert_allclose((v*mass).sum(1), 0, atol=1.e-12)
    for invalid in (None, [-1, 1, 1, 0], [0, 1, 256, 0], [0., 1., 1., 0.], [0, 1]):
        with pytest.raises(ValueError, match="types"):
            eam.thermal_velocities("AlNi", 4, 300., seed=1, types=invalid)
    single = eam.thermal_velocities("Al", 4, 300., seed=1)
    np.testing.assert_array_equal(single, eam.thermal_velocities("Al", 4, 300., seed=1, types=[0]*4))


@pytest.fixture(scope="module")
def native():
    if not sys.platform.startswith("linux") or not shutil.which("g++"):
        pytest.skip("Native CUDA bridge requires Linux and g++")
    if not pytest.importorskip("torch").cuda.is_available():
        pytest.skip("CUDA unavailable")
    try:
        eam._library()
    except OSError as exc:
        pytest.skip(f"CUDA/NVRTC library unavailable: {exc}")


@pytest.mark.parametrize("lanes", [4, 8, 16, 32])
def test_gpu_alloy_forces_and_masses(native, table, lanes):
    q, types, box = _cluster()
    ids = np.stack([types, 1-types])
    v = np.random.default_rng(34).normal(size=(2, len(q), 3))
    mass = np.asarray(table.masses)[ids][..., None]
    with eam.FastEAMBatchedGPU("AlNi", len(q), batches=2, lanes=lanes) as md:
        md.set_state(q, v, box, ids)
        forces, pe, _ = md.eval_forces()
        for b, t in enumerate(ids):
            energy, force = _reference(table, q, t, box)
            assert abs(pe[b]-energy) < 1.e-4
            assert np.abs(forces[b]-force).max() < 1.e-4
        state = md.get_state()
        np.testing.assert_allclose((mass*state["v"]).sum(1), 0, atol=1.e-12)
        np.testing.assert_allclose(state["ke"], (.5*mass*state["v"]**2).sum((1, 2))/eam.ACCEL_CONV)
        dt = .001
        md.step_block(1, dt=dt)
        after = md.get_state()
        factor = .5*dt*eam.ACCEL_CONV/mass
        np.testing.assert_allclose(after["q"], q+dt*(state["v"]+factor*forces), rtol=0, atol=1.e-12)
        np.testing.assert_allclose(after["v"], state["v"]+factor*(forces+md.eval_forces()[0]), atol=1.e-12)


def test_gpu_alloy_nve(native):
    q, types, box = _cluster()
    v = eam.thermal_velocities("AlNi", len(q), 300., seed=55, types=types)
    with eam.FastEAMBatchedGPU("AlNi", len(q)) as md:
        md.set_state(q, v, box, types)
        start = md.get_state()
        for _ in range(10):
            md.step_block(100, mode=eam.MODE_NVE, dt=.001)
            state = md.get_state()
            drift = (state["pe"] + state["ke"]) - (start["pe"] + start["ke"])
            assert abs(drift[0])/len(q) < 1.e-4


def test_gpu_single_element(native):
    q, _, box = _cluster()
    v = eam.thermal_velocities("Al", len(q), 300., seed=1)
    with eam.FastEAMBatchedGPU("Al", len(q)) as md:
        assert md.n_species == 1
        md.set_state(q, v, box)
        reference = md.eval_forces()
        md.set_state(q, v, box, np.zeros(len(q), np.uint8))
        for expected, actual in zip(reference, md.eval_forces(), strict=True):
            np.testing.assert_array_equal(expected, actual)
        f, pe, _ = reference
        table = md.data
        d = np.linalg.norm(q[:, None] - q, axis=-1)
        rho = np.array([sum(_spline(table.density, r, table.dr)[0] for r in row if r)
                        for row in d])
        energy = sum(_spline(table.embedding, x, table.drho)[0] for x in rho)
        energy += sum(_spline(table.pair_r, r, table.dr)[0]/r for r in d[np.triu_indices(len(q), 1)])
        assert abs(pe[0]-energy) < 1.e-4
        md.step_block(1)
        np.testing.assert_allclose(md.get_state()["q"], q+.001*v+.5e-6*eam.ACCEL_CONV*f/table.mass,
                                   rtol=0, atol=1.e-12)
