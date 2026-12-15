"""Al2O3 analytical, periodic-image, CUDA force and integration checks."""
import numpy as np
import pytest

from tools.md.fast_vashishta_gpu import (
    ACCEL_CONV, EV_A3_TO_BAR, KB_EV, MASSES, MODE_NPT_ISO, MODE_NVE, MODE_NVT,
    FastVashishtaBatchedGPU, _has_cuda_nvrtc, _pair, _splines, bulk_corundum,
    init_bulk_al2o3, thermal_velocities_al2o3, vashishta_reference,
)

cuda = pytest.mark.skipif(not _has_cuda_nvrtc(), reason="CUDA device or NVRTC unavailable")


def density(box, types):
    return MASSES[types].sum() * 1.66053906660 / box.prod()


def test_corundum():
    q, box, types = bulk_corundum(1, 1, 1)
    assert q.shape == (60, 3)
    np.testing.assert_array_equal(np.bincount(types), [24, 36])
    np.testing.assert_allclose(box, [4.7589, np.sqrt(3)*4.7589, 12.991])
    np.testing.assert_allclose(q[[0, 2]] / box, [[0, 0, .352], [.306, 0, .25]])
    f, e, w = vashishta_reference(q, box, types)
    print(f"input E/N={e/60:.12f}, rho={density(box, types):.12f}, max|F|={abs(f).max():.12g}")
    assert abs(density(box, types)-3.99) < .01
    # The supplied experimental coordinates are not a stationary point of
    # this potential. Check them independently against a minimum-image box.
    assert e/60 == pytest.approx(-6.330671968685, abs=1.e-10)
    assert abs(f).max() == pytest.approx(.882910866728, abs=1.e-9)
    np.testing.assert_allclose(f.sum(0), 0, atol=1.e-12)
    ff, ee, ww = vashishta_reference(*bulk_corundum(3, 2, 2))
    np.testing.assert_allclose(ff, np.tile(f, (12, 1)), atol=1.e-11)
    np.testing.assert_allclose(ww/12, w, atol=1.e-10)
    assert abs(ee/12 - e) < 1.e-10

    # Relax all coordinates and the three log lengths at zero applied stress.
    # No fitted internal parameters or energy offset enter this calculation.
    for _ in range(100):
        scale = np.exp(.02*np.diag(w)/len(q))
        q = (q + .02*f)*scale
        box *= scale
        f, e, w = vashishta_reference(q, box, types)
    print(f"relaxed E/N={e/60:.12f}, rho={density(box, types):.12f}, max|F|={abs(f).max():.12g}")
    assert abs(e/60 - (-6.3502)) < .01
    assert np.linalg.norm(f, axis=1).max() < 1.e-8
    assert abs(w).max() < 1.e-7


def test_reference_differences():
    # A distorted cluster straddles the boundary. Both Al and O centers
    # have multiple unlike neighbors. The long pair cutoff is active too.
    box = np.array([14., 15., 16.])
    q = np.array([[0, 0, 0], [3.2, 0, 0], [1.6, .9, 0], [1.6, -1., 0],
                  [-.4, .4, 1.8], [3.7, .1, -1.7], [-2.4, -1., .1],
                  [1.4, 4.9, 2.], [4.8, 2.3, .2], [-3., -2.7, 0.]])
    types = np.array([0, 0, 1, 1, 1, 1, 0, 0, 1, 1])
    q = (q + np.random.default_rng(42).normal(0, .065, q.shape)) % box
    f, _, w = vashishta_reference(q, box, types)
    np.testing.assert_allclose(f.sum(0), 0., atol=1.e-12)
    h = 2.e-6
    numerical = np.empty_like(q)
    for index in np.ndindex(q.shape):
        dx = np.zeros_like(q)
        dx[index] = h
        plus = vashishta_reference(q+dx, box, types)[1]
        minus = vashishta_reference(q-dx, box, types)[1]
        numerical[index] = (minus-plus)/(2*h)
    # Relative volume perturbation h gives -V*dE/dV directly.
    lo, hi = np.cbrt([1-h, 1+h])
    e_lo = vashishta_reference(q*lo, box*lo, types)[1]
    e_hi = vashishta_reference(q*hi, box*hi, types)[1]
    df = abs(f-numerical).max()
    dw = abs(np.trace(w)/3 - (e_lo-e_hi)/(2*h))
    print(f"max force FD error={df:.12g}, virial FD error={dw:.12g}")
    assert df < 1.e-6
    assert dw < 1.e-5
    # Unwrap into an isolated copy for general (including shear) strains.
    cluster = q-box*np.rint(q/box)
    isolated = np.full(3, 32.)
    for a, b in np.ndindex(3, 3):
        dx = np.zeros_like(q)
        dx[:, b] = h*cluster[:, a]
        plus = vashishta_reference(cluster+dx, isolated, types)[1]
        minus = vashishta_reference(cluster-dx, isolated, types)[1]
        assert abs(w[a, b] - (minus-plus)/(2*h)) < 1.e-5


def test_shift_and_cubic_derivatives():
    coeff = _splines()
    assert coeff.dtype == np.float64
    for kind in range(3):
        np.testing.assert_allclose(_pair(6., kind), [0., 0.], atol=1.e-15)
        for t in (.21, .5, .79):
            r = 1. + (np.arange(coeff.shape[1])+t)/4096.
            a, b, c, d = coeff[kind].T
            u, du = _pair(r, kind)
            assert abs(((d*t+c)*t+b)*t+a-u).max() < 1.e-9
            assert abs(((3*d*t+2*c)*t+b)*4096.-du).max() < 1.e-5


def test_initialization():
    q, box, types = init_bulk_al2o3(720)
    assert len(q) == 720 and box.min() > 12.
    with pytest.raises(ValueError):
        init_bulk_al2o3(719)
    ids = np.stack((types, types[::-1]))
    v = thermal_velocities_al2o3(ids, 3000., batches=2, seed=3)
    np.testing.assert_allclose((v*MASSES[ids, None]).sum(1), 0., atol=1.e-9)
    assert not np.array_equal(v[0], v[1])


@cuda
@pytest.mark.parametrize("dims,lanes", [((1, 1, 1), 8), ((3, 2, 2), 32)])
def test_cuda_reference(dims, lanes):
    q, box, types = bulk_corundum(*dims)
    rng = np.random.default_rng(4)
    ids = np.stack((types, types[::-1]))
    boxes = np.stack((box, box*[1.02, .99, 1.01]))
    xyz = np.stack((q, q[::-1]*boxes[1]/box)) + rng.normal(0, .07, (2, *q.shape))
    v = thermal_velocities_al2o3(ids, 3000., batches=2, seed=6) + [2., -4., 8.]
    with FastVashishtaBatchedGPU(len(q), batches=2, lanes=lanes) as md:
        md.set_state(xyz, v, boxes, ids)
        for steps in (0, 50):
            if steps:
                md.step_block(steps, mode=MODE_NVE)
            state = md.get_state()
            f, e, w, atom_e, atom_w = md.eval_forces(per_atom=True)
            np.testing.assert_allclose(e, atom_e.sum(1), atol=1.e-9, rtol=0)
            np.testing.assert_allclose(w, atom_w.sum(1), atol=1.e-9, rtol=0)
            np.testing.assert_allclose((MASSES[ids, None]*state["v"]).sum(1), 0., atol=1.e-8)
            twice_k = (MASSES[ids, None]*state["v"]**2).sum(1)/ACCEL_CONV
            np.testing.assert_allclose(state["ke"], twice_k.sum(1)/2)
            np.testing.assert_allclose(state["temp"], twice_k.sum(1)/(md.dof*KB_EV))
            p = (twice_k + w.diagonal(axis1=1, axis2=2))*EV_A3_TO_BAR/boxes.prod(1)[:, None]
            np.testing.assert_allclose(state["press_xyz"], p, atol=1.e-7)
            for b in range(2):
                ref = vashishta_reference(state["q"][b], boxes[b], ids[b])
                for actual, expected in zip((f[b], e[b], w[b]), ref):
                    np.testing.assert_allclose(actual, expected, atol=1.e-5, rtol=0)
        assert np.all(state["rebuilds"] > 1)


@cuda
def test_verlet_crosses_short_cutoff_without_rebuild():
    # A previously excluded oxygen moves inside 2.90 A across a periodic
    # boundary. At the end the other Al center also has two oxygen bonds.
    box = np.array([14., 15., 16.])
    q = np.array([[.2, 0., 0.], [1.9, .8, 0.], [11.29, 0., 0.],
                  [11.1, 1.9, .1], [12.9, 2.1, .2]])
    ids = np.array([0, 1, 1, 0, 1])
    v = np.zeros_like(q)
    v[2, 0] = 160.
    dt = .001
    kick = .5*dt*ACCEL_CONV/MASSES[ids, None]
    f0, _, _ = vashishta_reference(q, box, ids)
    half = v + kick*f0
    q1 = (q + dt*half) % box
    f1, e1, w1 = vashishta_reference(q1, box, ids)
    with FastVashishtaBatchedGPU(len(ids), lanes=4, remove_com=False) as md:
        md.set_state(q, v, box, ids)
        md.step_block(1, mode=MODE_NVE, dt=dt)
        frame = md.get_state()
        assert frame["rebuilds"][0] == 1
        np.testing.assert_allclose(frame["q"][0], q1, rtol=0, atol=1.e-9)
        np.testing.assert_allclose(frame["v"][0], half+kick*f1, rtol=0, atol=1.e-8)
        for actual, expected in zip(md.eval_forces(), (f1, e1, w1)):
            np.testing.assert_allclose(actual[0], expected, rtol=0, atol=1.e-5)


@cuda
def test_cuda_error_reset():
    q, box, types = bulk_corundum(1, 1, 1)
    with FastVashishtaBatchedGPU(len(q)) as md:
        with pytest.raises(RuntimeError, match="overlap"):
            md.set_state(q*0, q*0, box, types)
        with pytest.raises(RuntimeError, match="set_state"):
            md.get_state()
        md.set_state(q, q*0, box, types)
        assert np.isfinite(md.eval_forces()[0]).all()
    with pytest.raises(RuntimeError, match="closed"):
        md.get_state()


@pytest.fixture(scope="module")
def melt():
    # Expand to liquid density, melt at 6000 K, then equilibrate at 3000 K.
    q, box, types = bulk_corundum(3, 2, 2)
    q *= 1.10
    box *= 1.10
    v = thermal_velocities_al2o3(types, 6000., batches=2, seed=10)
    with FastVashishtaBatchedGPU(len(q), batches=2, seed=11) as md:
        md.set_state(q, v, box, types)
        for temp in (6000., 3000.):
            md.step_block(1500, mode=MODE_NVT, temp_start=temp, tau_t=.05)
        state = md.get_state()
        disp = state["q"] - q
        disp -= box*np.rint(disp/box)
        assert np.all((disp**2).sum(-1).mean(1) > 5.)
        assert np.all(abs(state["temp"]-3000.) < 400.)
        return state, types


@cuda
def test_nve_melt(melt):
    state, types = melt
    with FastVashishtaBatchedGPU(len(types), batches=2) as md:
        md.set_state(state["q"], state["v"], state["box"], types)
        initial = md.get_state()
        e0 = initial["pe"] + initial["ke"]
        errors = []
        for _ in range(10):  # 1000 steps, 1 ps, sampled every 0.1 ps
            md.step_block(100, mode=MODE_NVE, dt=.001)
            frame = md.get_state()
            errors.append(abs(frame["pe"]+frame["ke"]-e0)/len(types))
        print(f"peak sampled NVE drift={np.max(errors):.12g} eV/atom")
        assert np.max(errors) < 5.e-4


@cuda
@pytest.mark.parametrize("mode", [MODE_NVT, MODE_NPT_ISO])
def test_baths(melt, mode):
    state, types = melt
    target, pressure = 2500., 30000.
    with FastVashishtaBatchedGPU(len(types), batches=2, seed=17) as md:
        md.set_state(state["q"], state["v"], state["box"], types)
        params = dict(mode=mode, temp_start=target, tau_t=.05, tau_p=.25,
                      p_target=pressure, compressibility=3.e-6)
        md.step_block(1500, **params)
        temperatures, pressures = [], []
        for _ in range(30):
            md.step_block(100, **params)
            frame = md.get_state()
            assert all(np.isfinite(a).all() for a in frame.values())
            temperatures.append(frame["temp"])
            pressures.append(frame["press_xyz"].mean(1))
        assert np.all(abs(np.mean(temperatures, axis=0)-target) < 125.)
        if mode == MODE_NPT_ISO:
            ratios = frame["box"]/state["box"]
            np.testing.assert_allclose(np.ptp(ratios, axis=1), 0., atol=1.e-11)
            assert np.all(ratios[:, 0] < .995)
            print(f"NPT mean T={np.mean(temperatures):.2f} K, P={np.mean(pressures):.2f} bar")
            assert abs(np.mean(pressures)-pressure) < 7500.
        else:
            np.testing.assert_array_equal(frame["box"], state["box"])
