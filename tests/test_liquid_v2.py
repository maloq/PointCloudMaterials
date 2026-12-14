from unittest import TestCase
from collections import Counter
import numpy as np
import torch
from fibwm.liquid import order_gradients,physical_moments,directed_views
from fibwm.geometry import geometry
from fibwm.train import decode_training,objective
from fibwm.model import WorldModel
from tools.liquid.full import jobs,COMBINED
from tools.liquid.pilot import config
from tools.liquid.melts import CASES,ORIGINAL
from tools.liquid.meter import components,neighbors
from tools.liquid.edges import OFFSETS
from tools.liquid.pack import local_targets
from tools.liquid.evaluate import onset


class V2(TestCase):
    def setUp(self):
        torch.manual_seed(319)
        torch.set_num_threads(1)
        self.pitch=torch.tensor([1.51,1.56])
        self.geo=geometry(5,self.pitch,3.6,2.8,.75)

    def test_micro_and_full_gradient(self):
        m=WorldModel(config(**COMBINED))
        z=torch.randn(2,7,125,88)
        a=decode_training(m,z,self.geo)
        b=decode_training(m,z,self.geo)
        torch.testing.assert_close(a[:,0],b[:,0])
        self.assertFalse(torch.equal(a[:,1:],b[:,1:]))
        self.assertTrue(torch.equal(a[:,0],m.decode_latent(z[:,:1],self.geo,noise=False)[:,0]))
        x=torch.randn(1,21,125,2,44)
        def run(k):
            torch.manual_seed(381)
            m.zero_grad()
            metrics=objective(m,x,self.pitch[:1],16,checkpoint_steps=k)
            metrics[0].backward()
            return metrics.detach(),torch.cat([p.grad.flatten() for p in m.parameters()])
        a,g=run(0)
        b,h=run(3)
        torch.testing.assert_close(a,b,rtol=3e-5,atol=2e-6)
        torch.testing.assert_close(g,h,rtol=3e-4,atol=4e-6)

    def test_pitch_and_both_shells(self):
        z=torch.randn(1,125,88).repeat(2,1,1)
        pitch=torch.tensor([1.,2.])
        a,b=directed_views(z,5,pitch)
        torch.testing.assert_close(a[:,:4],2*b[:,:4])
        torch.testing.assert_close(a[:,4:],4*b[:,4:])
        z.requires_grad_()
        power,flux=order_gradients(z,5,pitch)
        torch.testing.assert_close(power[0],4*power[1])
        torch.testing.assert_close(flux[0],2*flux[1])
        power.sum().backward()
        for start in (23,63):
            self.assertTrue((z.grad[...,start:start+22].abs().sum((0,1))>0).all())

    def test_density(self):
        x=torch.zeros(2,3,125,2,44)
        x[:,:,0,0,1]=3
        y=physical_moments(x,self.geo,2048)
        mass=y[...,1].sum(-2)*self.pitch[:,None,None].pow(3)
        torch.testing.assert_close(mass,torch.full_like(mass,2048))
        self.assertTrue((y[...,1]>=0).all())
        self.assertTrue((y[:,:,0,1,1]<y[:,:,0,0,1]).all())
        self.assertTrue((y[:,:,7,1,1]>y[:,:,7,0,1]).all())

    def test_innovation_compensates_ou(self):
        m=WorldModel(config(innovation=True,cap_only=True))
        for p in m.operator.update.parameters():p.data.zero_()
        z=torch.zeros(2,125,88)
        z[...,0]=3.
        env=torch.zeros(2,8)
        u=m.operator.parameters_at(z,env,self.geo)[0]
        c,s=m.operator.reference(z,env)
        torch.testing.assert_close(c+self.geo.color_noise(s.exp()*u),z)
        z[...,0]=12.
        u=m.operator.parameters_at(z,env,self.geo)[0]
        c,s=m.operator.reference(z,env)
        self.assertLess(float((c+self.geo.color_noise(s.exp()*u)).detach().max()),4.001)

    def test_graph_diagonals_and_confirmation(self):
        nbr=neighbors()
        self.assertEqual(len(set(nbr[0])|set(np.where(nbr==0)[0])),26)
        sites=np.array([[7,7,7],[0,0,0],[1,1,0]])
        y=local_targets(sites,np.full(3,8.),[np.array([2,2,2])]*5)
        g=np.zeros((1,512,16),np.float32)
        g[0,:,:2]=y[:,:2]
        g[0,:,2]=y[:,0]>0
        g[0,:,3:]=(y[:,2,None]>>np.arange(len(OFFSETS)))&1
        self.assertEqual(components(g,nbr)[0,2],3)
        self.assertEqual(onset(np.array([0,31,0,0,0,0]),30),-1)
        self.assertEqual(onset(np.array([0,30,30,30,30,30]),30),2)

    def test_dense_grid_and_percentages(self):
        from tools.liquid.dense import plan,events,GRID
        rows=plan()
        count=Counter((r["material"],r["T"],r["n"]) for r in rows)
        self.assertEqual(len(count),122)
        self.assertEqual(set(count.values()),{8})
        self.assertEqual(sum(r["reuse"] for r in rows),164)
        self.assertTrue(all(max(np.diff(ts))<=50 for ts in GRID.values()))
        y=np.zeros((960,7),dtype=np.int16)
        y[:5,0]=103
        y[5:10,0]=410
        y[4,6]=30
        y[10:15,0]=8192
        self.assertEqual(events(y,2048)["p5"],.1)
        self.assertEqual(events(y,8192)["p5"],.6)
        self.assertEqual(events(y,8192)["core30"],.1)
        self.assertEqual(events(y,8192)["p50"],1.1)
        self.assertIsNone(events(y,8192)["largest30"])

    def test_panel_and_jobs(self):
        self.assertEqual(CASES[:80],ORIGINAL)
        self.assertEqual(len({r[3] for r in CASES}),252)
        c=Counter((m,t) for m,t,_,_,split in CASES if split=="test")
        self.assertEqual((len(c),set(c.values())),(17,{8}))
        self.assertEqual(sum(r[-1]=="train" for r in CASES),116)
        self.assertIn(("combined96",960,COMBINED),jobs())
        self.assertFalse(any(cfg.get("innovation") for _,_,cfg in jobs()))
