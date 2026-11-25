import json
import math
from pathlib import Path
import unittest
from unittest.mock import Mock
from builtin_interfaces.msg import Time
from types import SimpleNamespace as NS
import numpy as np
from std_msgs.msg import String
from mac_view_goal import MacViewGoal, turn_space


class FakeNode:
    def __init__(self):
        self.clock = 100.
        self.started = 1.
        self.limit = 600.
        self.finished = False
        self.tracks = {}
        self.target_count = 3
        self.goal = self.pending = self.rec = self.step_timer = None
        self.need_scan = False
        self.sweep_queue = []
        self.furniture_dwell = None
        self.perimeter_guard_hold = False
        self.observe_until = 0.
        self.events = []
        self.sent = []
        stamp = NS(sec=99, nanosec=0)
        self.map_msg = self.sweep_cost = NS(header=NS(stamp=stamp))
        origin = NS(position=NS(x=-1., y=-1.), orientation=NS(x=0., y=0., z=0., w=1.))
        self.local_costmap = NS(header=NS(stamp=stamp, frame_id='map'),
                                info=NS(origin=origin, resolution=.05, height=60, width=60),
                                data=np.zeros((60, 60), dtype=np.int8).ravel())
        self.tf = None
        self.safe = True
        self.pose = (0., 0., 0.)

    def create_subscription(self, *args):
        return args

    def create_publisher(self, *args):
        return NS(get_subscription_count=lambda: 0, publish=lambda msg: None)

    def now(self):
        return self.clock

    def event(self, event, **kwargs):
        self.events.append((event, kwargs))

    def grid_info(self):
        return np.zeros((100, 100)), .05, (0, 0, 0)

    def _pose(self):
        return self.pose

    def _weave_path_block(self, grid, points):
        return None if self.safe else {'layer': 'map', 'cost': 100}

    def navigate(self, xy, yaw, kind, *, preserve_viewpoint=False):
        assert preserve_viewpoint
        self.sent.append((xy, yaw, kind))
        self.pending = True


def candidate(stamp=99.8, x=1., base_x=0.):
    return String(data=json.dumps(dict(
        status='candidate', stamp=dict(sec=int(stamp), nanosec=round((stamp%1)*1e9)),
        pose=dict(frame_id='map', x=x, y=0, yaw=0),
        capture_base=dict(x=base_x, y=0))))


class Tests(unittest.TestCase):
    def setUp(self):
        self.node = FakeNode()
        self.gate = MacViewGoal(self.node, .175)
        self.gate.last_request = 99.9
        self.gate.wait_until = 101.5

    def test_fresh_safe_candidate_enters_nav2(self):
        self.gate.receive(candidate())
        self.assertTrue(self.gate.dispatch())
        self.assertEqual(self.node.sent[0][2], 'coverage')
        self.assertEqual(self.gate.attempts, 1)

    def test_expired_blocked_or_moved_never_dispatches(self):
        for msg, moved, safe in [(candidate(stamp=97.), False, True),
                                  (candidate(), True, True),
                                  (candidate(), False, False)]:
            self.setUp()
            self.node.pose = (.3, 0., 0.) if moved else (0., 0., 0.)
            self.node.safe = safe
            self.gate.receive(msg)
            self.gate.dispatch()
            self.assertEqual(self.node.sent, [])

    def test_requests_only_when_idle_and_wait_is_bounded(self):
        requests = []
        self.gate.last_request = -1e9
        self.gate.wait_until = 0.
        self.gate.request = NS(get_subscription_count=lambda: 1, publish=lambda msg: requests.append(msg))
        self.assertTrue(self.gate.dispatch())
        self.assertEqual(len(requests), 1)
        self.assertTrue(self.gate.dispatch())
        self.node.clock += 1.6
        self.assertFalse(self.gate.dispatch())
        self.assertEqual(len(requests), 1)

    def test_skip_releases_wait_without_navigation(self):
        self.gate.last_request = -1e9
        self.gate.wait_until = 0.
        self.gate.request = NS(get_subscription_count=lambda: 1, publish=lambda msg: None)
        self.assertTrue(self.gate.dispatch())
        self.gate.receive(String(data=json.dumps({'status': 'skip', 'stamp': {'sec': 99, 'nanosec': 900000000}})))
        self.assertFalse(self.gate.dispatch())
        self.assertEqual(self.node.sent, [])

    def test_turn_disk_is_checked_before_dispatch_and_shorter_standoff_keeps_yaw(self):
        # A lethal cell beside the target blocks rotation there without crossing the path.
        self.node.local_costmap.data.reshape(60, 60)[23, 43] = 100
        self.gate.receive(candidate())
        self.assertTrue(self.gate.dispatch())
        xy, yaw, _ = self.node.sent[0]
        self.assertLess(xy[0], 1.)
        self.assertEqual((xy[1], yaw), (0., 0.))
        self.assertEqual(self.node.events[-1][1]['checks'][0]['cause'], 'turn_clearance')

    def test_field_spin_abort_in_odom_checks_goal_tolerance(self):
        # The local grid was saved after arrival when the following scan aborted.
        path = Path(__file__).parent / 'testdata/20261123_195556/scan_abort_06.npz'
        with np.load(path, allow_pickle=False) as frame:
            msg = self.node.local_costmap
            grid = frame['costmap']
            msg.data = grid.ravel()
            msg.info.height, msg.info.width = grid.shape
            msg.info.resolution = float(frame['resolution'])
            msg.info.origin.position.x, msg.info.origin.position.y = frame['origin']
            origin_yaw = float(frame['origin_yaw'])
            msg.info.origin.orientation.z = math.sin(origin_yaw/2)
            msg.info.origin.orientation.w = math.cos(origin_yaw/2)
            msg.header = NS(frame_id=str(frame['frame']), stamp=Time(sec=100))
            robot, map_pose = frame['robot'], frame['map_pose']
        angle = robot[2] - map_pose[2]
        c, s = math.cos(angle), math.sin(angle)
        tx, ty = robot[:2] - np.array([[c, -s], [s, c]]) @ map_pose[:2]
        tf = Mock()
        tf.lookup_transform.return_value = NS(transform=NS(
            translation=NS(x=tx, y=ty, z=0.),
            rotation=NS(x=0., y=0., z=math.sin(angle/2), w=math.cos(angle/2))))
        requested = [-.232224179013255, 4.8548239294801885]
        blocks = list(turn_space(msg, [requested, map_pose[:2]], .175, tf))
        self.assertEqual([b['cause'] for b in blocks], ['turn_clearance'] * 2)
        self.assertEqual(tf.lookup_transform.call_args.args[:2], ('odom', 'map'))

    def test_unsafe_turn_stale_local_and_blocked_start_each_reject(self):
        for cause in ('unknown', 'stale', 'blocked_path'):
            with self.subTest(cause=cause):
                self.setUp()
                if cause == 'unknown':
                    self.node.local_costmap.data[:] = -1
                elif cause == 'stale':
                    self.node.local_costmap.header.stamp = NS(sec=90, nanosec=0)
                else:
                    self.node.safe = False
                self.gate.receive(candidate())
                self.assertFalse(self.gate.dispatch())
                self.assertFalse(self.node.sent)

    def test_old_skip_cannot_release_current_request(self):
        self.gate.receive(String(data=json.dumps({'status': 'skip', 'stamp': {'sec': 93, 'nanosec': 0}})))
        self.assertTrue(self.gate.dispatch())

    def test_already_at_position_and_yaw_does_not_spend_goal_budget(self):
        self.gate.receive(candidate(x=.004))
        self.assertFalse(self.gate.dispatch())
        self.assertEqual(self.node.events[-1][1]['checks'][0]['cause'], 'already_at_view')
        self.assertEqual(self.gate.attempts, 0)

    def test_unsolicited_and_prior_request_are_not_used(self):
        self.gate.wait_until = 0.
        self.gate.receive(candidate())
        self.assertIsNone(self.gate.pending)
        self.gate.wait_until = 101.
        self.gate.last_request = 100.8
        self.gate.receive(candidate(stamp=100.1))
        self.assertIsNone(self.gate.pending)

    def test_existing_scan_and_unconfirmed_marker_keep_priority(self):
        self.node.need_scan = True
        self.gate.receive(candidate())
        self.assertFalse(self.gate.dispatch())
        self.node.need_scan = False
        self.node.tracks = {42: {'confirmed': False, 'stamps': [99.9]}}
        self.assertFalse(self.gate.dispatch())
        self.assertEqual(self.node.sent, [])


if __name__ == '__main__':
    unittest.main()
