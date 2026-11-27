import unittest, math
from types import SimpleNamespace as NS
import numpy as np
from facecov import Faces,wrap
from raised_surfaces import RaisedLayer

class FaceTests(unittest.TestCase):
    def setUp(self):
        self.g=np.zeros((140,140),np.int8);self.g[:,100:103]=100
        self.n=NS(raised=None,map_version=1,camera_k=np.array([[1527.,0,960],[0,1527.,581],[0,0,1.]]),camera_width_px=1920,camera_height_px=1080,seen_size_m=.05,size_min=.15,visibility=NS(max_range=3.47))
        self.f=Faces();self.grid=(self.g,.05,(0,0,0));self.f.update(self.n,self.grid);self.xy=np.array([2.65,3.])
    def test_score_heading_and_fallback(self):
        hit=self.f.rank([[.1,.1],self.xy],self.xy);self.assertIsNotNone(hit);self.assertGreater(hit[3],2);self.assertLess(abs(hit[2]),.5);self.assertIsNone(self.f.rank([[.1,.1]],self.xy))
    def test_seen_only_depth_in_frame(self):
        p=np.array([[5.01,3.,.64]]);self.f.observe(p,self.xy,math.pi);self.assertFalse(self.f.seen);self.f.observe(p,[4.8,3.],0);self.assertFalse(self.f.seen);self.f.observe(p,[4.9,1.],math.pi/2);self.assertFalse(self.f.seen);self.f.observe(p,self.xy,0);self.assertTrue(self.f.seen);self.f.observe(p,[7.4,3.],math.pi);self.assertEqual(len(self.f.seen),2)
    def test_surface_glance_unknown_is_opaque(self):
        self.assertTrue(self.f.side((*self.xy,math.pi/2)));self.assertFalse(self.f.side((*self.xy,0)));self.g[:,85]=-1;self.f.update(self.n,self.grid);self.assertFalse(self.f.patches(self.xy))
    def test_d720_band_from_camera_info(self):
        self.n.camera_k=np.array([[1018.552,0.,639.598],[0.,1018.552,387.568],[0.,0.,1.]])
        self.n.camera_height_px=720;self.n.camera_width_px=1280;self.f.update(self.n,self.grid)
        self.assertAlmostEqual(self.f.far,2.31489,places=5)
        self.assertIsNotNone(self.f.best(np.array([3.,3.])))
        self.assertTrue(self.f.side((3.,3.,math.pi/2)))
        self.assertIsNone(self.f.best(np.array([2.6,3.])))
        p=np.array([[5.01,3.,.64]]);self.f.observe(p,[2.6,3.],0);self.assertFalse(self.f.seen)
        self.f.observe(p,[3.,3.],0);self.assertTrue(self.f.seen)

    def test_d720_all_depth_holes_lidar_only_and_no_false_seen(self):
        self.n.camera_k=np.array([[1018.552,0.,639.598],[0.,1018.552,387.568],[0.,0.,1.]])
        self.n.camera_height_px=720;self.n.camera_width_px=1280
        layer=RaisedLayer(z_min=.2,track_geometry=True);layer.add([[np.nan,np.nan,np.nan]]);layer.add(np.zeros((0,3)))
        self.assertFalse(layer.cells); xy=np.array([3.,3.]);self.n.raised=None;self.f.update(self.n,self.grid);goal=self.f.best(xy)
        self.n.raised=layer;self.f.update(self.n,self.grid);self.assertEqual(self.f.best(xy)[:2],goal[:2]);self.f.observe(np.empty((0,3)),xy,0);self.assertFalse(self.f.seen)
        from test_abeam import Glance
        from abeam import tick
        from furniture_ends import FurnitureEnds
        old=Glance();old.setUp();n=old.n;n.raised=None;n._glance_memory=FurnitureEnds(.05,.05);n._faces=self.f;n.camera_k=self.n.camera_k;n.camera_height_px=720;n.camera_width_px=1280;n.visibility.max_range=2.315;n.grid_info=lambda:self.grid;n._pose=lambda:(3.,3.,math.pi/2)
        self.assertTrue(tick(n,20));self.assertTrue(n._glance['id'].startswith('surf:'));n.cancel.assert_called_once()

    def test_low_box_from_confirmed_depth(self):
        self.g[:]=0;self.n.raised=RaisedLayer(z_min=.2);p=np.array([[5.,y,.23] for y in np.arange(1.,5.,.025)]);self.n.raised.add(p);self.n.raised.add(p);self.f.update(self.n,self.grid);self.assertGreater(len(self.f.side((*self.xy,math.pi/2))),0)

class StatsTimer(unittest.TestCase):
    def test_periodic_event_in_isolated_ros_node(self):
        import json,tempfile,time,rclpy
        from pathlib import Path
        from demo_autopilot import DemoAutopilot
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder); (path/'run_args.json').write_text('{}')
            rclpy.init(args=['--ros-args','-p','autostart:=false','-p','face_coverage:=true','-p','abeam_glance:=true','-p','seen_size_m:=0.05','-p',f'output_dir:={folder}']);node=None
            try:
                node=DemoAutopilot(); timers=[t for t in node.timers if t.callback==node._emit_facecov_stats];self.assertEqual(len(timers),1);self.assertEqual(timers[0].timer_period_ns,30_000_000_000)
                # Exercise only the production telemetry timer, never navigation or a SIL mission.
                for t in node.timers:
                    if t!=timers[0]: t.cancel()
                node.started=node.now();deadline=time.monotonic()+65; seen=[]
                while len(seen)<2 and time.monotonic()<deadline:
                    rclpy.spin_once(node,timeout_sec=1.);seen=[e for e in node.events if e['event']=='facecov_stats']
                self.assertEqual(len(seen),2); self.assertAlmostEqual(seen[1]['time']-seen[0]['time'],30.,delta=1.5)
                self.assertEqual(seen[0]['dispatched'],0);self.assertIn('surface_candidates',seen[0]);cfg=json.loads((path/'run_args.json').read_text());self.assertEqual([cfg[k] for k in ('face_coverage','abeam_glance','seen_size_m')],[True,True,.05])
            finally:
                if node:node.destroy_node()
                rclpy.shutdown()

if __name__=='__main__':unittest.main()
