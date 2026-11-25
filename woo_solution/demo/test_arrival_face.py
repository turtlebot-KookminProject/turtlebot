import math
from types import SimpleNamespace as NS
import unittest
import numpy as np
from osp_tb4.core import VisibilityPlanner
from arrival_face import choose, select
from demo_autopilot import DemoAutopilot

class ArrivalTests(unittest.TestCase):
    def pick(self,points,normals,**kw):
        args=dict(cell=.15,radius=2.3,speed=.7,budget=4.,edge=22.,fx_size=51.)
        return choose(np.array(points),np.array(normals),(0.,0.,0.),**(args|kw))
    def test_patch(self):
        a=self.pick([(0,1),(.16,1),(.31,1),(0,-1)],[(0,1)]*4)
        self.assertEqual(a[2],3);self.assertAlmostEqual(a[1][0],.47/3)
    def test_gates(self):
        for p,n,kw in [((0,3),(0,1),{}),((0,1),(1,0),{}),((0,1),(0,1),{'budget':2.}),((1,0),(1,0),{}),((0,1),(0,1),{'edge':52.})]:
            self.assertIsNone(self.pick([p],[n],**kw))
    def test_active_memory(self):
        g=np.zeros((100,100),np.int8); g[64,35:65]=100
        vis=VisibilityPlanner(); wide=VisibilityPlanner(); rule=NS(min_edge_px=0,size=.15)
        n=NS(grid_info=lambda:(g,.05,(-2.5,-2.5,0.)),camera_k=np.diag([1018,1018,1]),seen_size_m=.05,size_min=.15,arrival_range=0.,scan_w=.7,arrival_budget=4.,raised=None,visibility=vis,incidence=rule)
        n.tiers=NS(tier=1,inc=rule,planner=lambda close:wide if n.tiers.tier==1 else close)
        pose=(0,0,0); self.assertIsNotNone(select(n,pose)); wide.observe_points(np.array([(x,.725) for x in np.arange(-1,1,.04)])); self.assertIsNone(select(n,pose)); n.tiers.tier=2; self.assertIsNotNone(select(n,pose))
    def test_pending_marker(self):
        n=NS(now=lambda:20,finished=False,rec=None,force_scan=False,started=0,arrival_budget=4,scan_dwell=.8,limit=600,target_count=3,tracks={7:{'confirmed':False,'stamps':[19]}})
        self.assertTrue(DemoAutopilot._arrival_priority(n))
    def test_off_result_identity(self):
        from unittest.mock import Mock,patch
        def run(enabled):
            n=Mock(); n.action_kind='coverage'; n.now.return_value=2.; n.action_start=0.; n.action_timeout=10.; n.perimeter_goal=n.rec=n.goal_start_xy=n.goal_xy=n.batch=n.furniture_goal=None
            n.finished=n.cancel_requested=n.perimeter_scan=n.face_goal=n.prog_cancelled=False; n.arrival_enabled=enabled; n.sweep_queue=[]; n.scan_policy='sector'; n.event=Mock();n.need_scan=False
            # obj below copies only explicitly set attributes, so set what result() reads: no marker pull in flight, no odom yet.
            n.pulls=Mock(active=None); n.pulls.finished.return_value=None; n.odom_wall=-1.0
            fut=Mock(); fut.result.return_value.status=4
            from demo_autopilot import Autopilot
            # Real base result; only bind it to the mock node for super().
            with patch.object(Autopilot,'result',autospec=True,side_effect=lambda obj,f:base(n,f)):
                obj=object.__new__(DemoAutopilot); obj.__dict__.update(n.__dict__); obj.now=n.now; obj.event=n.event; obj._arrival_turn=n._arrival_turn
                DemoAutopilot.result(obj,fut)
            return n.event.call_args_list,n.need_scan,n._arrival_turn.call_count
        from demo_autopilot import Autopilot
        base=Autopilot.result
        self.assertEqual(run(False),run(True)[:2]+(0,)); self.assertEqual(run(True)[2],1)

if __name__=='__main__': unittest.main(verbosity=2)
