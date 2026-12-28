"""Checks for instantaneous velocity fields, the control and train-only MD branches."""
import json
import math

import numpy as np
import pandas as pd
import pytest
import torch

from fibwm import gpu_fields, velocity
from fibwm.train import objective, restore
from tools.liquid import local_70_30 as local
from tools.liquid.velocity_forks import branches, train_state


def test_velocity_moments():
    v = torch.randn(4, 17, 3, generator=torch.Generator().manual_seed(7), dtype=torch.double)
    p = velocity.products(v)
    torch.testing.assert_close(p, velocity.products(7*v + torch.tensor([.1, -3., .2])))
    # Nonuniform weights emulate overlapping spheres. Check the real Y_lm sign convention.
    w = torch.arange(1, 18, dtype=v.dtype)
    w /= w.sum()
    mean = lambda x: (x * w[None, :, None]).sum(1)
    m = velocity.moments(mean(p))
    u = p[..., :3] - mean(p[..., :3])[:, None]
    speed2 = u.square().sum(-1, keepdim=True)
    torch.testing.assert_close(m[:, 3:4], mean(speed2))
    t = speed2 * math.sqrt(4*math.pi/5) * gpu_fields.harmonics(u, (2,))
    torch.testing.assert_close(m[:, 4:], mean(t))
    neg = velocity.moments(mean(velocity.products(-v)))
    torch.testing.assert_close(neg[:, :3], -m[:, :3])
    torch.testing.assert_close(neg[:, 3:], m[:, 3:])
    with pytest.raises(ValueError, match="kinetic"):
        velocity.products(torch.ones_like(v))


@pytest.mark.parametrize("mode,indices", [
    ("vector", [4,5,6,41,42,43]), ("variance", [0,1,2,3]),
    ("tensor", [7,8,9,10,11]), ("full", [*range(12),41,42,43])])
def test_velocity_lift(mode, indices):
    x = torch.zeros(1, 16, 8, 2, 44)
    v = torch.ones(*x.shape[:-1], 9)
    lift = velocity.VelocityLift(mode)
    y = lift(x, v)
    torch.testing.assert_close(y, x)
    y.sum().backward()
    for par in lift.parameters():
        assert (par.grad != 0).all()
        with torch.no_grad():
            par.fill_(1)
    assert lift(x,v)[0,0,0,0].nonzero().flatten().tolist() == indices


def test_velocity_history_and_control():
    v = torch.arange(1*32*27*2*9).view(1,32,27,2,9)
    prefix = local.velocity_prefix(v, 3, "full", 73).clone()
    shifted = local.velocity_prefix(v, 3, "shift", 73)
    v[:, 19:] = -1
    torch.testing.assert_close(prefix, local.velocity_prefix(v, 3, "full", 73))
    torch.testing.assert_close(shifted, local.velocity_prefix(v, 3, "shift", 73))
    assert not torch.equal(prefix, shifted)
    idx = shifted[0,:,0,0].argsort()
    torch.testing.assert_close(prefix, shifted[:,idx])
    with pytest.raises(ValueError, match="observed prefix"):
        objective(None, torch.zeros(1,32,27,2,44), torch.ones(1), 16, history_velocity=v)


def test_velocity_forks(tmp_path):
    with pytest.raises(ValueError, match="training parent"):
        train_state(tmp_path, {"split":"test"})
    rng = np.random.default_rng(42)
    q = rng.uniform(-.1, 1.1, (160,3))
    v = rng.normal(size=q.shape)
    same, local_v, global_v = np.split(branches(q, v, np.ones(3), 2, 4, rng), 3)
    np.testing.assert_array_equal(same, np.broadcast_to(v, same.shape))
    cell = np.floor(2*(q % 1)).astype(int) @ [1,2,4]
    for i in range(8):
        mask = cell == i
        for branch in local_v:
            np.testing.assert_allclose(branch[mask].mean(0), v[mask].mean(0))
            np.testing.assert_allclose(np.cov(branch[mask].T), np.cov(v[mask].T))
    assert not np.allclose(global_v[:,mask].mean(1), v[mask].mean(0))


def test_velocity_workflow(tmp_path):
    raw, out = tmp_path/"raw", tmp_path/"out"
    raw.mkdir()
    rng = np.random.default_rng(888)
    basis = np.array([[0,0,0],[.5,.5,0],[.5,0,.5],[0,.5,.5]])
    x = (np.indices((5,)*3).reshape(3,-1).T[:,None]+basis).reshape(-1,3)
    for i in (7,8):
        q = (x[None]+rng.normal(0,.01,(34,len(x),3))).astype("f4")
        np.savez(raw/f"{i}.npz", positions_A=q, velocities_A_ps=rng.normal(size=q.shape),
                 box_A=np.full((34,3),5.), md_step=np.arange(34)*100,
                 metadata=json.dumps(dict(seed=i,material="Ni",T=600,hold_index=1,dt=.001)))
    local.main(["run","--raw",str(raw),"--out",str(out),"--arm","v42_full",
                "--updates","2","--reader-updates","1","--device","cpu","--draws","2",
                "--batch","1","--forecast","16"])
    model, ck = restore(out/"v42_full.pt")
    assert model.cfg.velocity=="full" and all(w.abs().sum()>0 for w in model.velocity_lift.mix.values())
    assert ck["step_ps"]==.1 and ck["trained_steps"]==16 and ck["loss_all_steps"]
    assert {s["seed"] for s in ck["sources"]}=={7}
    assert set(pd.read_csv(out/"parents.csv").parent)=={8}
