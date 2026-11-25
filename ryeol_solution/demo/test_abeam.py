import math,time,unittest
from types import SimpleNamespace as S
from unittest.mock import Mock
import numpy as np
from abeam import angle_to_end,tick
K=np.array([[1527.828,0,959.4],[0,1527.828,581.35],[0,0,1.]])
class Glance(unittest.TestCase):
 def setUp(self):
  e=S(xy=(0.,2.),normal=(0.,-1.),height=.64);self.e=e;self.h=0.;self.n=n=S(_glance=None,goal=True,pending=False,cancel_requested=False,action_kind='coverage',furniture_goal=None,odom_v=.15,_glance_probe=-100,_glance_last=-100,_glance_spent=0,_glance_ends=set(),_pose=lambda:(0.,0.,self.h),perimeter_guard_hold=False,guard_radial=.50,_guard_at=time.monotonic(),odom_wall=time.monotonic(),map_msg=True,rec=None,finished=False,started=0.,limit=300.,tracks={},raised=True,camera_k=K,camera_height_px=1080,grid_info=lambda:(np.zeros((3,3)),.1,(0,0,0)),map_version=1,_glance_memory=S(current=[S(end=e,completed='',id=1)],refresh=Mock(),clear=lambda *a:True),size_min=.15,seen_size_m=.05,visibility=S(novel_mask=lambda p:[True]),_weave_safe=lambda *a:True,event=Mock(),cancel=Mock(),_sector_turn=Mock())
 def test_band(self):
  self.assertAlmostEqual(angle_to_end((0,0,0),self.e,K,1080,.05),math.pi/2);self.assertIsNone(angle_to_end((0,0,math.pi/2),self.e,K,1080,.05));self.assertIsNone(angle_to_end((0,-3.,0),self.e,K,1080,.05));self.e.normal=(0,1);self.assertIsNone(angle_to_end((0,0,0),self.e,K,1080,.05))
 def test_guard_novelty_and_budget(self):
  n=self.n
  for key,val in [('guard_radial',.18),('_guard_at',-1e6),('_glance_spent',25),('_glance_last',18),('rec',{})]:
   old=getattr(n,key);setattr(n,key,val);n._glance_probe=-100;self.assertFalse(tick(n,20));setattr(n,key,old)
  n._glance_probe=-100;n.visibility.novel_mask=lambda p:[False];self.assertFalse(tick(n,20));n.cancel.assert_not_called()
 def test_two_frame_hold_return(self):
  n=self.n;self.assertTrue(tick(n,20));n.cancel.assert_called_once();n.goal=False;n.odom_v=0.;self.assertTrue(tick(n,21));n._sector_turn.assert_called_once_with(math.pi/2);self.h=math.pi/2;self.assertTrue(tick(n,22));self.assertTrue(tick(n,23));n._glance['frames']=2;self.assertTrue(tick(n,23.2));self.assertAlmostEqual(n._sector_turn.call_args.args[0],-math.pi/2);self.h=0;self.assertFalse(tick(n,24));self.assertEqual(n.event.call_args.kwargs['reason'],'complete')
 def test_outside_seen_range_and_missing_camera(self):
  import os,tempfile,json,rclpy
  from pathlib import Path
  from demo_autopilot import DemoAutopilot
  from sensor_msgs.msg import CameraInfo
  with tempfile.TemporaryDirectory() as d:
   rclpy.init(args=['--ros-args','-p',f'output_dir:={d}','-p','seen_size_m:=0.05','-p','seen_min_distance:=0.0','-p','autostart:=false']);n=None
   try:
    n=DemoAutopilot();m=CameraInfo();m.width=1920;m.height=1080;m.k=K.flatten().tolist();n.camera_info(m);self.assertAlmostEqual(n.readable_range,1527.828*.05/22);self.assertFalse(n.size_agnostic);self.assertFalse(n.abeam_glance);pts=np.array([[2.,0.,.5],[3.6,0.,.5]]);n.visibility.observe_points(pts);self.assertFalse(n.visibility.seen);n._seen_cam_xy=(0.,0.);n.visibility.observe_points(pts);self.assertEqual(list(n.visibility.novel_mask(pts[:,:2])),[False,True])
   finally:
    if n:n.destroy_node()
    rclpy.shutdown()
 def test_abort_on_lost_clearance(self):
  n=self.n;tick(n,20);n.guard_radial=None;self.assertFalse(tick(n,21));self.assertIsNone(n._glance);n._sector_turn.assert_not_called()
if __name__=='__main__':unittest.main()
