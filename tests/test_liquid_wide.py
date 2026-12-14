"""Regression tests for the Ni/Al TTT temperature sweep."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np


class WideTTTTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        old = Path.cwd()
        self.addCleanup(os.chdir,old)
        os.chdir(self.temp.name)
        for folder in ("groups","audit"):
            Path("fate",folder).mkdir(parents=True)
        self.r = dict(parent=21,path="test.npz",material="Ni",T=850)

    def archive(self, *, change_identity=False, truncated=False, broken_clock=False):
        ticks = np.arange(977)*100 + 20000
        if broken_clock:
            ticks[17:] += 100
        md = dict(parent=21,material="Ni",temperature=850,ticks=ticks,
                  md_step_ps=.001,step_ps=.1)
        np.savez("fate/audit/21.npz",**md,blind=False)
        n = 100 if truncated else len(ticks)
        # One component spans the end of the history and six forecast frames.
        # The first eligible five-frame window begins at the first forecast frame.
        sizes=np.full(10,110)
        ids=np.tile(np.arange(110),(10,1))
        if change_identity:
            ids[::2] += 200
        mass=np.zeros((len(ticks),4),int)
        mass[13:23,1]=110
        np.savez("fate/groups/test.npz",**md,n_atoms=2048,checked=True,mass=mass,
                 offsets=np.clip(np.arange(n+1)-13,0,10),size=sizes,ids=ids.ravel())

    def test_core_requires_five_future_frames_with_shared_atoms(self):
        from tools.liquid.wide import truth
        self.archive()
        y=truth(self.r)
        self.assertEqual((y["5%"],y["core30"],y["10%"]),(1,1,-1))
        self.archive(change_identity=True)
        y=truth(self.r)
        self.assertEqual((y["5%"],y["largest30"],y["core30"]),(1,1,-1))

    def test_truncated_records_do_not_turn_into_nucleation_failures(self):
        from tools.liquid.wide import truth
        self.archive(truncated=True)
        self.assertEqual(truth(self.r)["core30"],1)
        self.archive(truncated=True,change_identity=True)
        with self.assertRaisesRegex(ValueError,"further MD labels"):
            truth(self.r)

    def test_detect_missed_frame_between_prefix_and_forecast(self):
        from tools.liquid.wide import truth
        self.archive(broken_clock=True)
        with self.assertRaises(ValueError):
            truth(self.r)

    def test_graph_uses_real_kelvin_positions_without_gaps(self):
        from tools.liquid.plot import draw,plt
        x=np.array([125,400,460,650,850,1075,1175,1400])
        v=np.arange(len(x),dtype=float)
        fig,ax=plt.subplots()
        self.addCleanup(plt.close,fig)
        draw(ax,(x,v,v+1,v+2),"Ni",True)
        self.assertEqual(len(ax.lines),3)
        for i,line in enumerate(ax.lines):
            np.testing.assert_array_equal(line.get_xdata(),x)
            np.testing.assert_array_equal(line.get_ydata(),v+i)
        self.assertEqual(ax.get_xscale(),"linear")
