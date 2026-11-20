import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import numpy as np
from osp_tb4.core import VisibilityPlanner
from tiered_seen import Tiers


class TierSelection(unittest.TestCase):
    def setUp(self):
        self.n = SimpleNamespace(visibility=VisibilityPlanner(max_range=3.), seen_size_m=.05,
                                 size_min=.15, size_agnostic=False, face_views=False, seen_edge=0.,
                                 moving_range=2., last_depth=17., now=lambda: 51., started=1., event=Mock())
        self.t = Tiers(self.n, 300.)

    def test_wide_first_exhausted_same_decision(self):
        n,t = self.n,self.t
        self.assertEqual(t.select(n, lambda vis: [1] if vis is t.big else [2]), [1])
        self.assertEqual(t.select(n, lambda vis: [] if vis is t.big else [2]), [2])
        self.assertEqual(t.select(n, lambda vis: [vis is n.visibility]), [True])
        self.assertEqual(t.count,[1,2]); n.event.assert_called_once_with('tiered_switch', tier=2, elapsed_s=50., reason='no_wide_viewpoint')

    def test_zero_clearance_or_tier2_exact_identity(self):
        for clearance, tier in [(0.,1),(.23,2)]:
            self.t.clearance,self.t.tier=clearance,tier
            poses=np.array([(1.,0.),(0.,2.)]); before=poses.tobytes()
            self.assertIs(self.t.safe_hops(self.n,None,poses),poses)
            self.assertEqual(before,poses.tobytes());self.n.event.assert_not_called()

    def test_all_tiers_filters_tier2_too(self):
        from raised_surfaces import RaisedLayer
        t = Tiers(self.n, 300., .23, True); t.tier = 2; self.n.raised = layer = RaisedLayer()
        layer.world_cells = lambda: np.array([(1., 0.)]); layer.version = 1
        poses = [(2., 0.), (0., 2.)]
        self.assertEqual(t.safe_hops(self.n, (0, 0), poses), [(0., 2.)])
        t2 = Tiers(self.n, 300., .23); t2.tier = 2
        self.assertIs(t2.safe_hops(self.n, (0, 0), poses), poses)

    def test_body_height_cap_ignores_desk_tops(self):
        from raised_surfaces import RaisedLayer
        layer = RaisedLayer(track_geometry=True); self.n.raised = layer
        desk = np.array([(1.0, 0.0, 0.74), (1.0, 0.02, 0.74)])   # desk top on the chord
        for _ in range(2): layer.add(desk, camera_xy=(0., 0.))
        poses = [(2., 0.)]
        capped = Tiers(self.n, 300., .23, True, max_z=.45); capped.tier = 2
        self.assertEqual(capped.safe_hops(self.n, (0, 0), poses), poses)
        plain = Tiers(self.n, 300., .23, True); plain.tier = 2
        self.assertEqual(plain.safe_hops(self.n, (0, 0), poses), [])
        front = np.array([(1.0, 0.0, 0.32), (1.0, 0.02, 0.32)])   # locker front at body height
        for _ in range(2): layer.add(front, camera_xy=(0., 0.))
        self.assertEqual(capped.safe_hops(self.n, (0, 0), poses), [])

    def test_soft_fallback_keeps_wide_phase_when_only_blocked(self):
        def blocked_for(tiers):
            def blocked(vis):
                if vis is tiers.big:
                    tiers._blocked = True      # what safe_hops records when it rejects every wide candidate
                    return []
                return [2]
            return blocked
        t = Tiers(self.n, 300., .23, soft=True)
        self.assertEqual(t.select(self.n, blocked_for(t)), [2])
        self.assertEqual(t.tier, 1)
        self.n.event.assert_called_once()
        self.assertEqual(self.n.event.call_args[0][0], 'tiered_soft_fallback')
        self.n.event.reset_mock()
        self.assertEqual(t.select(self.n, lambda vis: [] if vis is t.big else [3]), [3])   # truly exhausted
        self.assertEqual(t.tier, 2)
        hard = Tiers(self.n, 300., .23)
        self.assertEqual(hard.select(self.n, blocked_for(hard)), [2])
        self.assertEqual(hard.tier, 2)

    def test_chord_endpoint_and_order(self):
        from raised_surfaces import RaisedLayer
        self.t.clearance=.23; self.n.raised=layer=RaisedLayer()
        poses=[('mid',(2.,0.)),('away',(-2.,0.)),('end',(.8,0.)),('side',(0.,2.))]
        for _ in range(2): layer.add([(1.,0.,.5)])
        self.assertEqual(self.t.safe_hops(self.n,(0,0),poses,key=lambda p:p[1]),[poses[1],poses[3]])
        for _ in range(2): layer.add([(0.,1.,.5)])
        self.assertEqual(self.t.safe_hops(self.n,(0,0),poses,key=lambda p:p[1]),[poses[1]])

    def test_detour_and_invalid_paths(self):
        from clearance_path import validate
        start,goal=(0.,0.),(2.,0.)
        grid=np.zeros((40,40)); info=grid,.1,(-.55,-.55,0.)
        def check(path): return validate(path,start,goal,info,np.array([(1.,0.)]),.1,.23)
        detour=[start,(0.,1.),(2.,1.),goal]
        self.assertTrue(check(detour)[0]); self.assertEqual(check([start,goal])[2],'raised')
        grid[15,12]=-1; self.assertEqual(check(detour)[2],'unknown_or_occupied')
        self.assertFalse(check(None)[0]); self.assertFalse(check([(0.,1.),goal])[0])

    def test_rate_limit_and_starvation(self):
        n=self.n; t=Tiers(n,300,.23,True,starve_s=60); t.tier=2
        n.raised=SimpleNamespace(cell=.1,version=1,world_cells=lambda: np.array([(1.,0.)]))
        n.grid_info=lambda: (np.zeros((50,50)),.1,(-.55,-.55,0.))
        now=[0]; n.now=lambda:now[0]; poses=[(2.,0.),(2.1,0.),(2.2,0.)]; t.probe=Mock(return_value=None)
        self.assertEqual(t.safe_hops(n,(0.,0.),poses),[]); self.assertEqual(t.probe.call_count,2)
        now[0]=2; self.assertFalse(t.safe_hops(n,(0.,0.),poses)); self.assertEqual(t.probe.call_count,2)
        now[0]=61; self.assertEqual(t.safe_hops(n,(0.,0.),poses),poses[:1]); self.assertFalse(t.safe_hops(n,(0.,0.),poses))
        now[0]=65; t.probe.side_effect=lambda start,goal:[start,(0.,1.),(2.,1.),goal]
        self.assertEqual(t.safe_hops(n,(0.,0.),poses),poses[:1]); self.assertTrue(t.consume(poses[0])); self.assertFalse(t.consume(poses[0]))

    def test_timeout_and_periodic_stats(self):
        for dt in (0,29,30,299,300,301): self.t.tick(self.n, dt)
        self.assertEqual(self.t.switch_at,300); self.assertEqual(self.t.tier,2)
        self.assertEqual([x.args[0] for x in self.n.event.call_args_list], ['tiered_stats']*3+['tiered_switch'])

    def test_depth_projection_keeps_distinct_memory_and_throttle(self):
        n,t=self.n,self.t; close=n.visibility
        def sample(msg):
            self.assertEqual(n.last_depth,17.); n.last_depth=33.
            p=np.array([[1.,0.,.4],[2.7,0.,.4]])
            n.visibility.observe_points(p[p[:,0]<n.visibility.max_range])
        t.project(n,None,False,sample); self.assertEqual(len(t.big.seen),1)
        t.project(n,None,True,sample); self.assertEqual(len(t.big.seen),2)
        self.assertIs(n.visibility,close); self.assertFalse(close.seen); self.assertEqual(n.last_depth,17.)

    def test_option_requires_positive_size(self):
        self.n.seen_size_m=0.
        with self.assertRaises(ValueError): Tiers(self.n,300.)

    def test_off_uses_unmodified_close_candidate_path(self):
        import rclpy
        import demo_autopilot as d
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as folder, patch.object(d.v13,'coverage_goals'), patch.object(d.v13,'frontier_goals'), patch.object(VisibilityPlanner,'goals',return_value=[(1.,2.)]) as original:
            rclpy.init(args=['--ros-args','-p',f'output_dir:={folder}','-p','autostart:=false','-p','raised_view_range:=0.0','-p','seen_size_m:=0.05']); n=None
            try:
                n=d.DemoAutopilot(); self.assertIsNone(n.tiers)
                args=(np.zeros((20,20)),.1,(0,0,0),(0,0),())
                self.assertEqual(n.visibility.goals(*args),[(1.,2.)]); original.assert_called_once_with(*args)
            finally:
                if n: n.destroy_node()
                rclpy.shutdown()
