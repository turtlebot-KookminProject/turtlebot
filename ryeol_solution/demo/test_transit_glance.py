"""Offline tests for the real selector and state machine. No node or action server is started."""
import json
import math
import sys
import time
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch
import numpy as np

from transit_glance import ACTION, COOLDOWN_S, MAX_LOOKS, TransitGlance


def fixture():
    grid = np.zeros((120,120), dtype=np.int8)
    grid[84:87, 46:112] = 100
    grid[33:36, 51:72] = 100
    return grid, .05, (-3.,-3.,0.)


def node():
    g,res,o=fixture()
    return NS(goal=object(),pending=False,cancel_requested=False,action_kind='coverage',
              action_start=1.,action_timeout=48.,started=0.,limit=600.,finished=False,
              odom_v=.17,odom_w=0.,odom_wall=time.monotonic(),_guard_at=time.monotonic(),
              perimeter_guard_hold=False,guard_radial=.6,rec=None,force_scan=False,pulls=NS(active=None),
              furniture_goal=None,perimeter_goal=None,face_goal=False,tracks={},target_count=3,
              camera_k=np.diag([1018.,1018.,1]),map_msg=True,goal_xy=(2.,0.),raised=None,
              sweep_cost=NS(header=NS(stamp=NS(sec=10,nanosec=0))),scan_w=.7,
              spin=NS(server_is_ready=lambda:True),_weave_safe=lambda g,p:True,grid_info=lambda:(g,res,o),
              _pose=lambda:(0.,0.,0.),_perimeter_focus_ready=lambda t:False,
              _undo_visited=Mock(),cancel=Mock(),event=Mock(),send=Mock(),now=lambda:10.)


class GlanceTest(unittest.TestCase):
    def setUp(self):
        self.t=TransitGlance()
        self.n=node()
        self.t.plain_leg=True
        self.t.last_frame=10.

    def start(self):
        self.assertTrue(self.t.tick(self.n,10.))
        self.n.cancel.assert_called_once()

    def settled(self):
        self.start()
        n,t=self.n,self.t
        n.goal=None
        t.result(n,'coverage',5,True)
        n.odom_v=.0
        self.assertTrue(t.tick(n,10.6))
        self.assertEqual(n.send.call_args.args[2],ACTION)
        self.assertEqual(n.send.call_args.args[1].time_allowance.sec,4)
        n.action_kind=ACTION
        n.action_start=10.6
        n._pose=lambda:(0.,0.,t.look.heading)

    def test_unmarked_side_face_and_unknown_occlusion(self):
        n=node()
        choice=self.t.select(*n.grid_info(),n._pose(),1018,10)
        self.assertIsNotNone(choice)
        self.assertGreater(abs(math.atan2(choice[1],choice[0])),math.radians(39))
        g,res,o=fixture()
        g[39:81,:]=-1
        g[59:62,59:62]=0
        self.assertIsNone(self.t.select(g,res,o,n._pose(),1018,10))

    def test_measured_bearing_and_spatial_deduplication(self):
        n=self.n
        g,res,o=fixture()
        g[:60]=0
        q=self.t.select(g,res,o,n._pose(),1018,10)
        xyz=np.array([[q[0],q[1],.32]])
        angle=math.atan2(q[1],q[0])
        self.t.observe(xyz,(0,0),angle+math.pi,11,True)
        self.assertFalse(self.t.seen)
        self.t.observe(xyz,(0,0),angle,12,True)
        self.assertTrue(self.t.seen)
        self.t.attempts.append((q,angle))
        q2=self.t.select(g,res,o,n._pose(),1018,13)
        self.assertTrue(q2 is None or math.dist(q,q2)>=.8)

    def test_cancel_spin_three_distinct_fresh_centered_frames(self):
        self.settled()
        n,t=self.n,self.t
        n.now=lambda:11.2
        t.result(n,ACTION,4,False)
        xyz=np.array([[*t.look.xy,.28]])
        heading=t.look.heading
        for stamp,still in [(11.0,True),(11.3,False),(11.5,True),(11.5,True),(11.8,True),(12.2,True)]:
            t.observe(xyz,(0,0),heading,stamp,still)
        self.assertEqual(t.look.frames,3)
        self.assertFalse(t.tick(n,12.2))
        self.assertEqual(n.event.call_args.kwargs['reason'],'observed')
        self.assertIsNone(t.look)

    def test_cancel_latency_never_sends_overlapping_spin(self):
        self.start()
        self.assertFalse(self.t.tick(self.n,12.01))
        self.assertIsNone(self.t.look)
        self.n.send.assert_not_called()
        self.t.result(self.n,'coverage',5,True)
        self.assertIsNone(self.t.look)

    def test_rejected_spin_and_empty_dwell_expire(self):
        self.settled()
        self.assertFalse(self.t.tick(self.n,11.0))
        self.assertIsNone(self.t.look)
        self.setUp()
        self.settled()
        self.n.now=lambda:11.
        self.t.result(self.n,ACTION,4,False)
        self.assertFalse(self.t.tick(self.n,12.7))
        self.assertEqual(self.n.event.call_args.kwargs['frames'],0)

    def test_priority_clearance_and_budget(self):
        for key,value in [('force_scan',True),('pulls',NS(active=(3,(0,0)))),('rec',{}),
                          ('action_kind','approach'),('action_kind','structure_view'),
                          ('tracks',{7:{'confirmed':False,'stamps':[9.]}}),
                          ('_perimeter_focus_ready',lambda now:True),('guard_radial',.29),
                          ('sweep_cost',None),('odom_wall',0.),('limit',18.)]:
            with self.subTest(key=key):
                n=node()
                setattr(n,key,value)
                self.t.last_probe=-math.inf
                self.assertFalse(self.t.tick(n,10.))
                n.cancel.assert_not_called()
        self.n.tracks={7:{'confirmed':True,'stamps':[2.]}}
        self.start()  # A previously confirmed static track doesn't suppress all future glances.
        self.t.finish(self.n,10.3,'test')
        self.t.plain_leg=True
        self.assertFalse(self.t.tick(self.n,10.3+COOLDOWN_S-.1))
        self.t.attempts *= MAX_LOOKS
        self.assertFalse(self.t.tick(self.n,90.))

    def test_pending_spin_cancelled_on_priority_or_guard(self):
        self.settled()
        self.n.pending=True
        self.n.tracks={8:{'confirmed':False,'stamps':[10.9]}}
        self.assertFalse(self.t.tick(self.n,11.))
        self.assertEqual(self.n.cancel.call_count,2)
        self.assertIsNone(self.t.look)

    def test_spin_does_not_require_unblurred_depth_during_rotation(self):
        self.settled()
        self.n.goal=object()
        self.assertTrue(self.t.tick(self.n,12.))
        self.n.sweep_cost.header.stamp.sec=14
        self.assertFalse(self.t.tick(self.n,14.61))
        self.assertEqual(self.n.cancel.call_count,2)

class WeakCueTest(unittest.TestCase):
    def setUp(self):
        from geometry_msgs.msg import Vector3Stamped
        from transit_glance import WeakCueHolder

        self.n = n = node()
        self.clock = 10.
        self.yaw = .2
        self.displacement = 0.
        self.stale_pose = False
        n.now = lambda: self.clock
        n._glance = n.step_timer = n.surface_route = None
        n.perimeter_scan = False
        n.create_subscription = Mock()
        n.tf = NS(lookup_transform=Mock(side_effect=self.lookup))
        self.holder = WeakCueHolder(n)
        self.callback = n.create_subscription.call_args.args[2]
        self.assertEqual(n.create_subscription.call_args.args[:2], (Vector3Stamped, '/aruco/weak_visual_cue'))

    def lookup(self, target, source, stamp):
        from builtin_interfaces.msg import Time
        self.assertEqual(target, 'odom')
        if source == 'base_link':
            self.assertEqual(stamp.nanoseconds, 0)
            yaw = self.yaw
            q = NS(x=0, y=0, z=math.sin(yaw/2), w=math.cos(yaw/2))
            x = self.displacement
        else:
            self.assertEqual(source, 'rgb_optical')
            self.assertEqual(stamp.nanoseconds, 9_800_000_000)
            # Optical +Z -> base +X; optical +X -> base -Y. Ignore TF translation for the ray.
            q = NS(x=-.5, y=.5, z=-.5, w=.5)
            x = .08
        t = max(0.,self.clock - (1. if self.stale_pose else .05))
        return NS(header=NS(stamp=Time(sec=int(t),nanosec=int((t%1)*1e9))),
                  transform=NS(rotation=q,translation=NS(x=x,y=0.,z=.63)))

    def msg(self, angle=-.3, sec=9, ns=800_000_000):
        from geometry_msgs.msg import Vector3Stamped
        m = Vector3Stamped()
        m.header.frame_id = 'rgb_optical'
        m.header.stamp.sec, m.header.stamp.nanosec = sec,ns
        m.vector.x, m.vector.z = -math.sin(angle), math.cos(angle)
        return m

    def start(self, angle=-.3):
        self.callback(self.msg(angle))
        self.assertTrue(self.holder.tick(self.clock))
        self.n.cancel.assert_called_once()
        self.assertEqual(self.n.event.call_args.args[0],'weak_cue_stop')

    def settle(self, angle=-.3):
        self.start(angle)
        self.n.goal = None
        self.holder.result(self.n.action_kind,5,True)
        self.n.odom_v = 0.
        self.clock = 10.6
        self.assertTrue(self.holder.tick(self.clock))

    def test_timestamped_receive_cancel_and_actual_relative_spin(self):
        from nav2_msgs.action import Spin
        from transit_glance import CUE_ACTION
        from demo_autopilot import DemoAutopilot
        # Exercise the real solver and underlying Autopilot.send with an in-memory action client.
        n = object.__new__(DemoAutopilot)
        n.spin = Mock()
        n.nav = Mock()
        n.now = self.n.now
        n.scan_policy = 'sector'
        self.n.send = lambda _,goal,kind,timeout: DemoAutopilot.send(n,n.spin,goal,kind,timeout)
        self.start()
        self.assertFalse(n.spin.send_goal_async.called)
        self.n.goal = None
        self.holder.result('coverage',5,True)
        self.clock = 10.65
        self.yaw = .35
        self.n.odom_v = 0.
        self.assertTrue(self.holder.tick(self.clock))
        goal, = n.spin.send_goal_async.call_args.args
        self.assertIsInstance(goal, Spin.Goal)
        self.assertAlmostEqual(goal.target_yaw,-.65,places=5)
        self.assertEqual((n.action_kind,n.action_timeout,goal.time_allowance.sec),(CUE_ACTION,3,3))
        n.nav.send_goal_async.assert_not_called()
        self.n.action_kind = CUE_ACTION
        self.clock = 11.
        self.holder.result(CUE_ACTION,4,False)
        self.yaw = -.30
        for stamp, still in ((10.8,True),(11.3,True),(11.3,True),(11.6,False),(11.9,True),(12.3,True)):
            self.holder.observe(stamp,still)
        self.assertEqual(self.holder.active.frames,3)
        self.clock = 12.45
        self.assertFalse(self.holder.tick(self.clock))
        self.assertEqual(self.n.event.call_args.kwargs['reason'],'frames')

    def test_producer_border_patch_reaches_subscribed_holder(self):
        import cv2
        from geometry_msgs.msg import Vector3Stamped
        from osp_tb4.aruco_depth import ArucoDepth
        from osp_tb4.core import aruco_components

        dictionary, params, detector = aruco_components()
        make = getattr(cv2.aruco, 'generateImageMarker', None) or cv2.aruco.drawMarker
        gray = np.full((200, 320), 244, dtype=np.uint8)
        gray[60:130,:70] = make(dictionary, 113, 70)
        quads, ids, rejected = (detector.detectMarkers(gray) if detector else
                                cv2.aruco.detectMarkers(gray, dictionary, parameters=params))
        self.assertIsNone(ids)
        producer = NS(last_cue_probe=-math.inf, k=np.array([[250.,0,160],[0,250.,100],[0,0,1]]),
                      weak_cue_message=Vector3Stamped, weak_cue_pub=NS(publish=self.callback))
        ArucoDepth._publish_weak_cue(producer,self.msg().header,gray,quads,rejected)
        self.assertTrue(self.holder.tick(self.clock))
        self.assertEqual(self.holder.active.stamp,9.8)
        self.assertAlmostEqual(self.holder.active.heading, math.atan((160.-34.5)/250.),places=2)
        self.assertEqual(self.n.tracks,{})

    def test_centered_scan_holds_without_turn_and_resumes(self):
        self.n.action_kind = 'scan'
        self.settle(angle=self.yaw)
        self.assertEqual(self.holder.active.phase,'hold')
        self.assertTrue(self.n.need_scan)
        self.n.send.assert_not_called()
        self.clock = 12.85
        self.assertFalse(self.holder.tick(self.clock))
        self.assertEqual(self.n.event.call_args.kwargs['reason'],'dwell_timeout')
        self.n._undo_visited.assert_not_called()

    def test_stale_future_invalid_and_duplicate_stamps(self):
        for m in (self.msg(sec=8),self.msg(sec=10,ns=1),self.msg(sec=0,ns=0)):
            self.callback(m)
            self.assertIsNone(self.holder.offer)
        for xyz in ((0.,0.,-1.), (2.,0.,1.), (math.nan,0.,1.)):
            m=self.msg()
            m.vector.x,m.vector.y,m.vector.z=xyz
            self.callback(m)
            self.assertIsNone(self.holder.offer)
        m=self.msg()
        self.callback(m)
        self.holder.offer=None
        self.callback(m)
        self.assertIsNone(self.holder.offer)
        self.assertFalse(self.holder.tick(self.clock))
        self.n.cancel.assert_not_called()

    def test_tf_lag_retry_never_uses_latest_for_cue(self):
        from tf2_ros import TransformException
        def missing(target,source,stamp):
            if source=='rgb_optical':
                self.assertEqual(stamp.nanoseconds,9_800_000_000)
                raise TransformException('late')
            return self.lookup(target,source,stamp)
        self.n.tf.lookup_transform.side_effect=missing
        self.callback(self.msg())
        self.assertFalse(self.holder.tick(self.clock))
        self.n.cancel.assert_not_called()
        self.callback(self.msg(sec=10, ns=0))
        self.n.tf.lookup_transform.side_effect=self.lookup
        self.assertTrue(self.holder.tick(self.clock))

    def test_priority_clearance_stale_pose_and_global_budget(self):
        for key,value in [('guard_radial',.30),('force_scan',True),('rec',{}),('action_kind','approach'),
                          ('action_kind','structure_view'),('cancel_requested',True),('perimeter_scan',True),
                          ('_perimeter_focus_ready',lambda now:True),('limit',17.),
                          ('tracks',{2:{'confirmed':False,'stamps':[9.9]}}),
                          ('transit',NS(look=None,attempts=[None]*5))]:
            with self.subTest(key=key):
                self.setUp()
                setattr(self.n,key,value)
                self.callback(self.msg())
                self.assertFalse(self.holder.tick(self.clock))
                self.n.cancel.assert_not_called()
        self.setUp()
        self.stale_pose=True
        self.callback(self.msg())
        self.assertFalse(self.holder.tick(self.clock))
        self.n.cancel.assert_not_called()

    def test_distance_bearing_dedup_cooldown_and_attempt_cap(self):
        for attempts in [[((0.,0.),-.25)], [((8.,8.),2.)]*4]:
            self.setUp()
            self.holder.attempts=attempts
            self.callback(self.msg())
            self.assertFalse(self.holder.tick(self.clock))
            self.n.cancel.assert_not_called()
        self.setUp()
        self.start()
        self.holder.finish(self.clock,'test')
        self.callback(self.msg(sec=10,ns=0))
        self.assertIsNone(self.holder.offer)

    def test_no_second_action_without_stop_or_when_ray_origin_moves(self):
        self.start()
        self.clock=12.05
        self.assertFalse(self.holder.tick(self.clock))
        self.n.send.assert_not_called()
        self.holder.result('coverage',5,True)
        self.assertIsNone(self.holder.active)
        self.setUp()
        self.start()
        self.n.goal=None
        self.holder.result('coverage',5,True)
        self.displacement=.6
        self.n.odom_v=0.
        self.assertFalse(self.holder.tick(self.clock))
        self.n.send.assert_not_called()

    def test_native_preemption_cancels_pending_spin(self):
        from transit_glance import CUE_ACTION
        self.settle()
        self.n.action_kind=CUE_ACTION
        self.n.pending=True
        self.n.tracks={2:{'confirmed':False,'stamps':[self.clock]}}
        self.assertFalse(self.holder.tick(self.clock))
        self.assertEqual(self.n.cancel.call_count,2)
        self.assertIsNone(self.holder.active)


if __name__=='__main__':
    unittest.main(verbosity=2)
