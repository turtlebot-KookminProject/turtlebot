"""Exercise W22B's accepted/result/observation callbacks without a running Nav2 server."""
import math
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np
import rclpy
from geometry_msgs.msg import Point32, PolygonStamped, TransformStamped
from nav2_msgs.action import Spin
from nav_msgs.msg import OccupancyGrid
from rclpy.serialization import deserialize_message, serialize_message
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Header
from visualization_msgs.msg import Marker, MarkerArray
from demo_autopilot import DemoAutopilot
from arrival_component_runtime import CAP_S, KIND


class Future:
    def add_done_callback(self, callback):
        self.callback = callback

    def done(self):
        return hasattr(self, "value")

    def resolve(self, value):
        self.value = value
        self.callback(self)

    def result(self):
        return self.value


class Handle:
    accepted = True

    def __init__(self):
        self.reply = Future()
        self.cancel_goal_async = Mock()

    def get_result_async(self):
        return self.reply


def header(frame):
    h = Header(frame_id=frame)
    h.stamp.sec = 200
    return h


def grid():
    g = OccupancyGrid(header=header('map'))
    g.info.width = g.info.height = 100
    g.info.resolution = .05
    g.info.origin.position.x = g.info.origin.position.y = -2.5
    g.info.origin.orientation.w = 1.
    g.data = [0]*10000
    return g


class NativeTests(unittest.TestCase):
    def make(self, mode='active'):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        rclpy.init(args=['--ros-args','-p','output_dir:='+tmp.name,'-p','autostart:=false',
                         '-p','drive_by_mode:=pure','-p','frontier_arrival_component:='+repr(mode),
                         '-p','reposition_turn_radius:=0.245'])
        self.addCleanup(rclpy.shutdown)
        n = DemoAutopilot()
        self.addCleanup(n.destroy_node)
        self.n, self.c = n, n.arrival_component
        self.events = []
        n.event = lambda name, **data: self.events.append((name,data))
        n.now = lambda: 200.
        n.started = 10.
        n.goal_xy = (0.,0.)
        n.odom_wall = n.exec_beat = n._guard_at = time.monotonic()
        n.guard_radial = 1.
        n.need_scan = n.force_scan = False
        n.tracks = {k:{'confirmed':True,'stamps':[180.]} for k in (101,312)}
        n.camera_k = np.eye(3)
        n.map_msg, n.local_costmap = grid(),grid()
        for r in range(35,41):
            for col in range(54,60):
                n.map_msg.data[r*100+col]=100
        tr = TransformStamped(header=header('map'),child_frame_id='base_link')
        tr.transform.rotation.w = 1.
        n.tf.lookup_transform = Mock(return_value=tr)
        n.spin.server_is_ready = Mock(return_value=True)
        self.request = Future()
        n.spin.send_goal_async = Mock(return_value=self.request)
        n.nav.send_goal_async = Mock(side_effect=AssertionError('unexpected navigation'))
        n._wrap_send(n.spin)
        if self.c:
            self.c.scan = LaserScan(header=header('base_link'),angle_min=-math.pi,
                                    angle_max=math.pi-math.tau/360,angle_increment=math.tau/360,
                                    range_min=.1,range_max=10.,ranges=[2.]*360)
            self.c.footprint = PolygonStamped(header=header('base_link'))
            self.c.footprint.polygon.points = [Point32(x=x,y=y) for x,y in
                [(-.16,-.16),(.16,-.16),(.16,.16),(-.16,.16)]]
            self.c.pair = header('camera_optical')
        return n

    def arrive(self, kind='explore', status=4, before=None):
        n = self.n
        self.travel = Handle()
        req = Future()
        n.pending,n.action_kind,n.action_start,n.action_timeout = True,kind,180.,45.
        req.value = self.travel
        n.accepted(req)
        if before:
            before()
        self.travel.reply.resolve(SimpleNamespace(status=status,result=SimpleNamespace(error_code=0)))

    def phases(self):
        return [v for k,v in self.events if k == KIND]

    def test_active_serialization_post_and_duplicate(self):
        self.make()
        self.arrive()
        self.assertTrue(self.c.running,self.phases())
        self.assertTrue(self.n.pending)
        # The registered callback still belongs to the completed exploration.
        self.travel.reply.callback(self.travel.reply)
        self.assertTrue(self.n.pending)
        spin = Handle()
        self.request.resolve(spin)
        phase = self.phases()[0]
        self.assertLess(phase['aim']['signed_yaw_rad'],0.)
        self.assertEqual(self.n.action_timeout,CAP_S)
        self.assertIs(self.n.goal,spin)
        spin.reply.resolve(SimpleNamespace(status=4,result=Spin.Result()))
        self.assertFalse(self.c.running)
        self.assertEqual(self.phases()[-1]['post_guard'],'pass')
        self.arrive()
        self.assertEqual(sum(p['phase']=='selected' for p in self.phases()),1)

    def test_wire(self):
        self.make()
        send = Mock(return_value=self.request)
        self.n.spin.send_goal_async = send
        self.arrive()
        msg = deserialize_message(serialize_message(send.call_args.args[0]), Spin.Goal)
        self.assertAlmostEqual(msg.target_yaw,self.phases()[0]['aim']['signed_yaw_rad'],places=6)
        self.assertEqual((msg.time_allowance.sec,msg.time_allowance.nanosec),(CAP_S,0))
        self.assertEqual(set(msg.get_fields_and_field_types()),{'target_yaw','time_allowance'})

    def test_observe_ordinary_flow(self):
        n=self.make('observe')
        self.arrive()
        self.assertEqual(self.phases()[0]['phase'],'selected')
        self.assertFalse(n.need_scan or n.pending or n.goal)
        self.assertFalse(self.c.running)

    def test_off(self):
        n=self.make('off')
        self.arrive()
        self.assertIsNone(self.c)
        self.assertFalse(n.need_scan or n.pending or n.goal)
        self.assertFalse(self.phases())

    def test_native_priorities(self):
        n=self.make()
        for field,value in [('force_scan',True),('need_scan',True),('_priority_marker',(130,203.)),
                            ('observe_until',201.),('_inspection_wait',(12,)),('limit',212.)]:
            old=getattr(n,field,None)
            setattr(n,field,value)
            self.arrive()
            self.assertFalse(self.c.used,field)
            setattr(n,field,old)
        n.tracks[112]={'confirmed':False,'stamps':[199.]}
        self.arrive()
        self.assertFalse(self.c.used)

    def test_other_results_dead_and_orphan(self):
        n=self.make()
        self.arrive(kind='coverage')
        self.arrive(status=6)
        self.arrive(before=lambda:setattr(n,'goal',Handle()))
        n.finished=True
        self.arrive()
        self.assertFalse(self.c.used)

    def test_guard_veto_and_retry_at_distinct_arrival(self):
        self.make()
        self.c.scan.ranges[0] = float('nan')
        self.arrive()
        self.assertEqual(self.phases()[-1]['reason'],'laser_unknown')
        self.c.scan.ranges[0]=2.
        self.travel.reply.callback(self.travel.reply)
        self.assertFalse(self.c.used)
        self.arrive()
        self.assertTrue(self.c.used)

    def test_stale_layers_and_footprint(self):
        n=self.make()
        for val,key in ((n.local_costmap,'costmap'),(self.c.scan,'laser'),(self.c.footprint,'footprint')):
            val.header.stamp.sec=198
            self.arrive()
            self.assertEqual(self.phases()[-1]['reason'],key+'_stale')
            val.header.stamp.sec=200
        self.c.pair.stamp.sec=198
        self.arrive()
        self.assertEqual(self.phases()[-1]['reason'],'rgbd_pair_stale')
        self.c.pair.stamp.sec=200
        n.local_costmap.data[50*100+56]=100
        self.arrive()
        self.assertEqual(self.phases()[-1]['reason'],'local_turn_clearance')
        self.assertFalse(self.c.used)

    def test_observation_before_ack_and_stale_result(self):
        n=self.make()
        self.arrive()
        marker=Marker(header=header('odom'),id=433)
        marker.pose.position.x=1.
        n.observations(MarkerArray(markers=[marker]))
        self.assertEqual(self.c.stopped,'native_observation')
        self.assertIn(marker.id,n.tracks)
        spin=Handle()
        self.request.resolve(spin)
        spin.cancel_goal_async.assert_called_once()
        self.travel.reply.callback(self.travel.reply)
        self.assertIs(n.goal,spin)

    def test_active_guard_or_deadline(self):
        n=self.make()
        self.arrive()
        spin=Handle()
        self.request.resolve(spin)
        self.c.watch(n)
        self.assertIsNone(self.c.stopped)
        n.now=lambda:204.
        self.c.watch(n)
        self.c.watch(n)
        self.assertEqual(self.c.stopped,'time_cap')
        spin.cancel_goal_async.assert_called_once()

    def test_active_sensor_loss(self):
        self.make()
        self.arrive()
        spin=Handle()
        self.request.resolve(spin)
        self.c.pair=None
        self.c.watch(self.n)
        spin.cancel_goal_async.assert_called_once()
        self.assertEqual(self.c.stopped,'rgbd_pair_missing')

    def test_existing_action_uses_native_result_callback(self):
        n=self.make()
        self.arrive(kind='coverage')
        self.assertEqual(self.travel.reply.callback,n.result)
        self.assertFalse(self.phases())
        # Even a stale unrelated incumbent callback has its original binding.
        self.assertIs(self.travel.reply.callback.__func__,DemoAutopilot.result)
        self.c.used=True
        self.arrive()
        self.assertEqual(self.travel.reply.callback,n.result)

    def test_cancelled_travel_and_rejected_request(self):
        n=self.make()
        self.arrive(before=n.cancel)
        self.travel.cancel_goal_async.assert_called_once()
        self.assertFalse(self.c.used)
        self.assertTrue(any(k=='action_result' and v['kind']=='explore' for k,v in self.events))
        n.action_kind='coverage'
        n.pending=True
        req=Future()
        req.value=SimpleNamespace(accepted=False)
        n.accepted(req)
        self.assertFalse(n.pending or n.goal)
        self.assertFalse(self.phases())

    def test_lost_then_accepted_ordinary_action(self):
        n=self.make()
        request=Future()
        n.pending=True
        n.action_kind='explore'
        n._req_future=request
        n._req_wall=time.monotonic()-n.goal_response_timeout-1
        self.assertTrue(n._check_goal_request())
        self.assertFalse(n.pending or n.goal)
        late=Handle()
        request.value=late
        n.accepted(request)
        late.cancel_goal_async.assert_called_once()
        self.assertFalse(self.phases())

    def test_native_adaptive_arrival_scan_has_precedence(self):
        n=self.make()
        n.drive_by_mode='adaptive'
        n.drive_by_explore_scan=True
        n.drive_by_scan_min_rays=5
        n._novel=lambda grid,xy:np.full(5,math.pi)
        self.arrive()
        self.assertTrue(n.need_scan)
        self.assertFalse(self.c.used)
        n.need_scan=False
        n._novel=lambda grid,xy:np.array([])
        self.arrive()
        self.assertTrue(self.c.running,self.phases())

    def test_rejected_spin_does_not_rearm(self):
        n=self.make()
        self.arrive()
        self.request.resolve(SimpleNamespace(accepted=False))
        self.c.watch(n)
        self.assertFalse(self.c.running)
        self.assertTrue(self.c.used)
        self.assertFalse(n.pending or n.goal)
        self.assertEqual(self.phases()[-1]['phase'],'retired')

    def test_collision_result_ends_without_retry_or_translation(self):
        n=self.make()
        self.arrive()
        spin=Handle()
        self.request.resolve(spin)
        result=Spin.Result()
        result.error_code=Spin.Result.COLLISION_AHEAD
        spin.reply.resolve(SimpleNamespace(status=6,result=result))
        self.assertFalse(self.c.running)
        self.assertTrue(self.c.used)
        self.assertFalse(n.pending or n.goal)
        self.assertEqual(self.phases()[-1]['error_code'],Spin.Result.COLLISION_AHEAD)
        n.nav.send_goal_async.assert_not_called()

    def test_late_accept_after_own_request_abandoned(self):
        n=self.make()
        self.arrive()
        n._req_wall=time.monotonic()-n.goal_response_timeout-1
        self.assertTrue(n._check_goal_request())
        self.c.watch(n)
        late=Handle()
        self.request.resolve(late)
        late.cancel_goal_async.assert_called_once()
        self.assertFalse(self.c.running or n.goal or n.pending)
        self.assertTrue(self.c.used)

    def test_stale_unrelated_native_result_cannot_release_experimental_spin(self):
        n=self.make()
        self.arrive(kind='coverage')
        prior=self.travel.reply
        self.arrive()
        self.assertTrue(n.pending)
        prior.callback(prior)
        self.assertTrue(n.pending and self.c.running)
        spin=Handle()
        self.request.resolve(spin)
        prior.callback(prior)
        self.assertIs(n.goal,spin)
        spin.reply.resolve(SimpleNamespace(status=4,result=Spin.Result()))
        self.assertFalse(n.pending or n.goal or self.c.running)
