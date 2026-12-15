"""Carbon bond order, periodic strain derivatives and CUDA integration."""

import math

import numpy as np
import pytest

from tools.md.fast_tersoff_gpu import (
    ACCEL_CONV, EV_A3_TO_BAR, KB_EV, MASS, MODE_NPT_ISO, MODE_NPZAT, MODE_NVE, MODE_NVT,
    FastTersoffBatchedGPU, _has_cuda_nvrtc, bulk_diamond, init_bulk_carbon, potential,
    tersoff_reference, thermal_velocities_carbon,
)


variants = pytest.mark.parametrize("variant", ["tersoff1989", "erhart2005"])
cuda = pytest.mark.skipif(not _has_cuda_nvrtc(), reason="requires CUDA GPU, NVRTC and C++ toolchain")


def _disordered(seed=36):
    # Random sequential packing, including bonds and triangles across faces.
    rng = np.random.default_rng(seed)
    box = np.array([6.1, 6.6, 7.4])
    q = [rng.random(3)*box]
    while len(q) < 47:
        x = rng.random(3)*box
        d = x-q
        d -= box*np.rint(d/box)
        if np.min(np.sum(d*d, axis=1)) > 1.1**2:
            q.append(x)
    return np.array(q), box


@pytest.mark.parametrize("variant,a,expected", [
    ("tersoff1989", 3.566, -7.370513466517009),
    ("erhart2005", 3.567, -7.373185704216381),
])
def test_diamond(variant, a, expected):
    q, box = bulk_diamond(2, a)
    f, e, w = tersoff_reference(q, box, variant)
    p = potential(variant)
    r = a*math.sqrt(3)/4
    g = 1 + p.c**2/p.d**2 - p.c**2/(p.d**2+(p.h+1/3)**2)
    b = (1 + (p.beta*3*p.gamma*g)**p.n)**(-.5/p.n)
    analytical = 2*(p.A*math.exp(-p.lambda1*r)-b*p.B*math.exp(-p.lambda2*r))
    assert abs(e/len(q)-analytical) < 1e-12
    assert abs(e/len(q)-expected) < 1e-12
    assert abs(e/len(q)+7.37) < .01
    assert np.abs(f).max() < 1e-12
    np.testing.assert_allclose(w, np.eye(3)*w.trace()/3, atol=1e-12, rtol=0)


@pytest.mark.parametrize("n", [2048, 8192, 8*6**3, 8*10**3])
def test_init(n):
    q, box = init_bulk_carbon(n)
    assert q.shape == (n, 3) and np.all(q >= 0) and np.all(q < box)
    assert np.prod(box) == pytest.approx(n*3.567**3/8)
    assert max(box)/min(box) <= math.sqrt(2)+1e-14
    for i in [0, 1, n//2, n-1]:
        d = q-q[i]
        d -= box*np.rint(d/box)
        r = np.linalg.norm(d, axis=1)
        np.testing.assert_allclose(r[(r < 2.15) & (r > 0)], np.full(4, 3.567*math.sqrt(3)/4))
    v = thermal_velocities_carbon(n, 4000, batches=3, seed=13)
    np.testing.assert_allclose(v.mean(axis=1), 0., atol=1e-12)
    assert abs(MASS*np.mean(v*v)/(ACCEL_CONV*KB_EV*4000)-1) < .04


@variants
def test_periodic_force_and_virial(variant):
    q, box = _disordered()
    force, energy, w = tersoff_reference(q, box, variant)
    np.testing.assert_allclose(force.sum(axis=0), 0., atol=2e-12)
    np.testing.assert_array_equal(w, w.T)
    h = 1.e-6
    numerical = np.empty_like(q)

    def pe(x, L):
        return tersoff_reference(x, L, variant)[1]

    for index in np.ndindex(q.shape):
        delta = np.zeros_like(q)
        delta[index] = h
        numerical[index] = (pe(q-delta, box)-pe(q+delta, box))/(2*h)
    assert np.max(np.abs(numerical-force)) < 1.e-6
    for axis in range(3):
        delta = np.eye(3)[axis]*h
        diff = (pe(q*(1-delta), box*(1-delta))-pe(q*(1+delta), box*(1+delta)))/(2*h)
        assert abs(diff-w[axis, axis]) < 1.e-5
    # A relative change in volume scales all lengths by its cube root.
    lo, hi = (1-h)**(1/3), (1+h)**(1/3)
    diff = (pe(q*lo, box*lo)-pe(q*hi, box*hi))/(2*h)
    assert abs(diff-w.trace()/3) < 1.e-5
    shifted = q + np.random.default_rng(42).integers(-2, 3, q.shape)*box
    for a, b in zip(tersoff_reference(shifted, box, variant), (force, energy, w)):
        np.testing.assert_allclose(a, b, atol=1e-10, rtol=0)


@variants
def test_shear_virial(variant):
    # Keep a cluster away from periodic images to shear it within a fixed box.
    q, _ = _disordered()
    box = np.full(3, 20.)
    _, _, w = tersoff_reference(q, box, variant)
    for i, j in [(0, 1), (0, 2), (1, 2)]:
        delta = np.zeros_like(q)
        delta[:, i] = 1.e-6*q[:, j]
        minus = tersoff_reference(q-delta, box, variant)[1]
        plus = tersoff_reference(q+delta, box, variant)[1]
        assert abs((minus-plus)/2.e-6-w[i, j]) < 1.e-5


@variants
def test_isolated_bond_and_cutoff(variant):
    p = potential(variant)
    for r in [1.52, p.R, p.cutoff, 2.5]:
        f, e, w = tersoff_reference([[0, 0, 0], [r, 0, 0]], [8, 8, 8], variant)
        rep = p.A*math.exp(-p.lambda1*r)
        att = -p.B*math.exp(-p.lambda2*r)
        fc = 1. if r < p.R else .5 if r == p.R else 0.
        df = -math.pi/(4*p.D) if r == p.R else 0.
        grad = df*(rep+att)-fc*(p.lambda1*rep+p.lambda2*att)
        assert abs(e-fc*(rep+att)) < 1e-13
        np.testing.assert_allclose(f, [[grad, 0, 0], [-grad, 0, 0]], atol=1e-12, rtol=0)
        np.testing.assert_allclose(w, np.diag([-r*grad, 0, 0]), atol=1e-12, rtol=0)


def test_validation():
    with pytest.raises(ValueError, match="unknown"):
        FastTersoffBatchedGPU(16, variant="unknown")
    with pytest.raises(ValueError, match="multiple of four"):
        init_bulk_carbon(2049)
    with pytest.raises(ValueError, match="overlapping"):
        tersoff_reference([[0, 0, 0], [0, 0, 8]], [8]*3)


@cuda
@variants
def test_gpu_periodic_forces(variant):
    q, box = _disordered()
    q2, _ = _disordered(57)
    positions = np.stack([q, q2-box])
    boxes = np.stack([box, box*[.96, 1., 1.02]])
    v = thermal_velocities_carbon(len(q), 700, 2)
    with FastTersoffBatchedGPU(len(q), 2, variant=variant) as md:
        md.set_state(positions, v, boxes)
        for t in (0, 30):
            if t:
                md.step_block(t, MODE_NVE, dt=.0001)
            f, e, w = md.eval_forces()
            state = md.get_state()
            np.testing.assert_array_equal(state["step"], [t, t])
            np.testing.assert_array_equal(state["pe"], e)
            for b in range(2):
                x = state["q"][b] if t else positions[b]
                ref = tersoff_reference(x, boxes[b], variant)
                for actual, expected in zip((f[b], e[b], w[b]), ref):
                    np.testing.assert_allclose(actual, expected, rtol=0, atol=1.e-10)
            twice_k = MASS/ACCEL_CONV*np.sum(state["v"]**2, axis=1)
            pressure = (twice_k+w.diagonal(axis1=1, axis2=2))*EV_A3_TO_BAR/boxes.prod(axis=1)[:, None]
            np.testing.assert_allclose(state["press_xyz"], pressure, rtol=1e-12, atol=1e-8)
    with pytest.raises(RuntimeError, match="closed"):
        md.get_state()


@cuda
def test_gpu_nve_clock_and_kicks():
    q, box = _disordered()
    v = thermal_velocities_carbon(len(q), 1600, seed=91)[0]
    with FastTersoffBatchedGPU(len(q), remove_com=False) as md:
        md.set_state(q, v, box)
        # Compare fused kicks across a block and across block boundaries.
        for steps, substeps, clock in [(3, None, 3), (2, 1, 5), (1, 1, 6)]:
            dt = .0005
            md.step_block(steps, MODE_NVE, dt=dt, nve_substeps=substeps)
            count = substeps or 2
            kick = .5*dt/count*ACCEL_CONV/MASS
            for _ in range(steps*count):
                v += kick*tersoff_reference(q, box)[0]
                q = (q + dt/count*v) % box
                v += kick*tersoff_reference(q, box)[0]
            state = md.get_state()
            np.testing.assert_allclose(state["q"][0], q, atol=1e-12, rtol=0)
            np.testing.assert_allclose(state["v"][0], v, atol=1e-10, rtol=0)
            assert state["step"][0] == clock


@cuda
def test_gpu_overflow_and_reset():
    q, box = bulk_diamond(2)
    with FastTersoffBatchedGPU(len(q)) as md:
        with pytest.raises(RuntimeError, match="short neighbor"):
            md.set_state(1.+q*.1, 0., box)
        with pytest.raises(RuntimeError, match="set_state"):
            md.eval_forces()
        md.set_state(q, 0., box)
        assert md.get_state()["rebuilds"][0] == 1
        assert np.max(np.abs(md.eval_forces()[0])) < 1.e-10


@cuda
@variants
def test_gpu_liquid_nve(variant):
    # Melt at reduced density, cool and equilibrate before measuring the
    # endpoint drift. A large box reduces finite-size Verlet oscillations.
    q, box = bulk_diamond(16, a=4.)
    n = len(q)
    with FastTersoffBatchedGPU(n, variant=variant, seed=81) as md:
        md.set_state(q, thermal_velocities_carbon(n, 10000, seed=72), box)
        md.step_block(3000, MODE_NVT, temp_start=10000, tau_t=.02)
        md.step_block(2000, MODE_NVT, temp_start=10000, temp_end=4000, tau_t=.02)
        md.step_block(3000, MODE_NVT, temp_start=4000, tau_t=.02)
        before = md.get_state()
        assert abs(before["temp"][0]-4000) < 200
        d = before["q"][0]-q
        d -= box*np.rint(d/box)
        assert np.mean(np.sum(d*d, axis=1)) > 2.
        md.step_block(1000, MODE_NVE, dt=.0005, nve_substeps=2)
        after = md.get_state()
        assert after["step"][0] == 9000
        assert after["rebuilds"][0] > before["rebuilds"][0]
        drift = (after["pe"]+after["ke"]-before["pe"]-before["ke"])/n
        assert abs(drift[0]) < 5.e-4


@cuda
@variants
def test_gpu_baths(variant):
    q, box = bulk_diamond(4, a=3.54)
    with FastTersoffBatchedGPU(len(q), 4, variant=variant, seed=17) as md:
        md.set_state(q, thermal_velocities_carbon(len(q), 300, 4, seed=32), box)
        for offset in (0, 500):
            md.step_block(500, MODE_NVT, temp_start=300, temp_end=1200,
                          ramp_offset=offset, total_ramp_steps=1000)
        md.step_block(1500, MODE_NVT, temp_start=1200)
        fixed = md.get_state()
        np.testing.assert_array_equal(fixed["box"], np.tile(box, (4, 1)))
        assert abs(fixed["temp"].mean()-1200) < 100
        target = 20000.
        md.step_block(3000, MODE_NPT_ISO, temp_start=1200, pressure=target, tau_p=.1, beta=3.e-7)
        samples = []
        for _ in range(10):
            md.step_block(100, MODE_NPT_ISO, temp_start=1200, pressure=target, tau_p=.1, beta=3.e-7)
            state = md.get_state()
            assert all(np.isfinite(a).all() for a in state.values())
            samples.append([state["temp"].mean(), state["press_xyz"].mean()])
        temp, pressure = np.mean(samples, axis=0)
        assert abs(temp-1200) < 100
        assert abs(pressure-target) < 8000
        assert abs(pressure-target) < abs(fixed["press_xyz"].mean()-target)
        assert np.all(state["box"] > box)
        np.testing.assert_allclose(np.ptp(state["box"], axis=1), 0., atol=1e-12)
        md.step_block(100, MODE_NPZAT, temp_start=1200)
        final = md.get_state()
        np.testing.assert_array_equal(final["box"][:, :2], state["box"][:, :2])
        assert np.all(final["box"][:, 2] != state["box"][:, 2])
        _, pe, w = tersoff_reference(final["q"][0], final["box"][0], variant)
        assert abs(pe-final["pe"][0]) < 1.e-10
        np.testing.assert_allclose(w, md.eval_forces()[2][0], atol=1e-10, rtol=0)
