from unittest import TestCase
import torch

from fibwm.model import Config, WorldModel
from fibwm.train import Beta, objective
from fibwm.liquid import directed_views, physical_moments, gaunt


def build(**kw):
    return WorldModel(Config(unified=True, memory=False, reference="persistence",
                             allocation="channel",cap_only=True,**kw))


class LiquidTests(TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(804)
        self.x=torch.randn(1,32,125,2,44)
        self.pitch=torch.tensor([1.54])

    def test_capacity_identity_and_bound(self):
        for white in (False,True):
            m=build(innovation=white,conditional_prior=True)
            st=m.initialize(self.x[:,:16],self.pitch)[0]
            a=m.operator.allocation
            center,ls=m.operator.reference(st.z,st.env)
            feat=m.operator.parameters_at(*st)[2]
            grant,_=a.grants(feat,None)
            for factor in (0.,.0001,100.):
                u=(torch.randn_like(st.z)*factor).requires_grad_()
                v=(torch.randn_like(grant)*factor).requires_grad_()
                y,r,_=a.project(u,v,grant,None,st.geometry,center,ls,ls,False)
                if factor<=.0001:
                    torch.testing.assert_close(y,center+st.geometry.color_noise(u*ls.exp()),atol=1e-6,rtol=1e-5)
                self.assertLess(float(r.total.detach().max()),16.001)
                grads=torch.autograd.grad(y.mean()+r.total.mean(),(u,v),retain_graph=True)
                self.assertTrue(all(torch.isfinite(q).all() for q in grads))

    def test_recomputed_loss_and_gradient(self):
        m=build(innovation=True,lagged_env=True,conditional_prior=True,physical=True)
        def run(k):
            torch.manual_seed(44)
            m.zero_grad(set_to_none=True)
            loss=objective(m,self.x,self.pitch,16,Beta(operator=0.),correlation_weight=.3,
                           checkpoint_steps=k)
            loss[0].backward()
            return loss.detach(), torch.cat([p.grad.flatten() for p in m.parameters()]),torch.get_rng_state()
        a,g,r=run(0)
        b,h,s=run(7)
        torch.testing.assert_close(a,b,rtol=2e-5,atol=1e-6)
        torch.testing.assert_close(g,h,rtol=3e-4,atol=3e-6)
        self.assertTrue(torch.equal(r,s))
        self.assertGreater(float(m.encoder.lags.weight.grad.norm()),0.)
        self.assertGreater(float(m.operator.speed.weight.grad.norm()),0.)

    def test_extensions(self):
        for white in (False,True):
            m=build(innovation=white,conditional_prior=True,lagged_env=True,directed=True,
                    physical=True,products=True,micro_noise=True)
            f=objective(m,self.x[:,:19],self.pitch,16,Beta(operator=0.))
            f[0].backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters()))
            self.assertLessEqual(float(f[5].detach()),16.001)
        y=physical_moments(self.x)
        self.assertTrue((y[...,2].expm1()+1e-5 >= y[...,41:].square().sum(-1)/9).all())
        self.assertTrue((y[...,1:4]>=0).all())
        torch.testing.assert_close(directed_views(torch.ones(1,125,88),5),torch.zeros(1,125,9))
        x=torch.randn(1,125,88)
        shift=lambda a:a.view(1,5,5,5,-1).roll(1,2).flatten(1,3)
        torch.testing.assert_close(directed_views(shift(x),5),shift(directed_views(x,5)))
        torch.testing.assert_close(gaunt().transpose(0,2),gaunt())

    def test_fixed_price_and_adaptive_reference(self):
        for white in (True,False):
            m=build(innovation=white,conditional_prior=True)
            st=m.initialize(self.x[:,:16],self.pitch)[0]
            _,cost=m.step(st)
            price=m.operator.fixed_price(*st)
            torch.testing.assert_close(price,cost.total,rtol=3e-5,atol=2e-5)
            with torch.no_grad():
                m.operator.speed.bias.fill_(-2.)
            _,cost=m.step(st)
            price=m.operator.fixed_price(*st)
            self.assertGreater(float(price.mean()),16)
            self.assertLess(float(cost.total.detach().max()),16.001)

    def test_periodic_meter(self):
        import numpy as np
        from tools.liquid.meter import components,neighbors,loss,Meter
        from tools.liquid.pack import local_targets
        from fibwm.geometry import geometry
        a=np.zeros((1,512,16),np.float32)
        a[0,[0,7,3],:3]=[12,8,1]
        a[0,7,5]=1
        values=components(a,neighbors())
        np.testing.assert_array_equal(values[0,:3],[36,24,16])
        xyz=np.array([[0,0,0],[0,0,7],[0,0,3]],float)
        lab=local_targets(xyz,np.array([8.,8.,8.]),[np.array([3,3,7])]*5)
        self.assertEqual(int(lab[7,2]),4)
        self.assertEqual(int(lab[:,1].sum()),3)
        net=Meter()
        geo=geometry(8,torch.tensor([1.54]),3.6,2.8,.75)
        ins=net.inputs(torch.randn(1,6,512,2,44),geo)
        loss(net,ins,torch.tensor(lab[None,None]).float().repeat(1,2,1,1)).backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in net.parameters()))

    def test_strict_origins_use_only_the_past(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        import numpy as np
        from tools.liquid import curriculum
        with TemporaryDirectory() as root, patch.object(curriculum,"P",Path(root)):
            (Path(root)/"fields").mkdir()
            (Path(root)/"packets").mkdir()
            specs=[dict(seed=i) for i in range(6)]
            for i in range(6):
                r=dict(split="train",parent=i,pre8=i%3==2,strict=i%3!=0,material=("Ni","Al")[i//3],T=500)
                (Path(root)/"fields"/f"{i}.json").write_text(json.dumps(r))
                # Both positive and censored continuations must remain eligible.
                a=np.zeros((1177,7),dtype=int)
                if i%3==1:a[217:,0]=500
                np.savez(Path(root)/"packets"/f"{i}.npz",targets=a)
            precursor=curriculum.Sampler([],specs,444,precursor=True)
            self.assertEqual(set(precursor.indices(150,80,"origin",True)),{(0,0),(1,0),(3,0),(4,0)})
            s=curriculum.Sampler([],specs,444,strict_origin=True)
            s.begin_stage("origin",4)
            self.assertEqual(set(s.indices(4,960,"origin",True)),{(1,0),(2,0),(4,0),(5,0)})
            self.assertEqual(set(s.indices(150,80,"origin",True)),{(1,0),(2,0),(4,0),(5,0)})
            self.assertEqual({i for i,t in s.indices(150,16,"local",True)},set(range(6)))

    def test_matched_curriculum(self):
        from tools.liquid.curriculum import schedule
        budgets=set()
        for h in (80,240,480,960):
            stages=schedule(h)
            self.assertEqual(max(n for n,_,_,_ in stages),h)
            budgets.add(sum(u for n,u,b,_ in stages))
            self.assertTrue(all(u>=200 for n,u,b,k in stages if k=="origin"))
        self.assertEqual(len(budgets),1)
