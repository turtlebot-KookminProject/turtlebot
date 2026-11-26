"""Run directly with python3 -B. ROS messages, TF replies, and transports are in-memory fixtures."""
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace as NS
from unittest.mock import MagicMock, Mock, patch

import cv2
import numpy as np
from scipy.sparse import csgraph  # noqa: F401 - load sparse types before the scoped import fixture.
import yaml

HERE = Path(__file__).resolve().parent
WOO = HERE.parents[2]


class OfflineNode:
    def __init__(self, name):
        self.parameters = {}
        self.subscriptions = {}
        self.create_client = self.create_timer = self.create_service = Mock()
        self.create_publisher = Mock(side_effect=lambda *args: Mock())
        self.get_clock = self.get_logger = Mock()

    def declare_parameter(self, name, value):
        self.parameters[name] = NS(value=self.overrides.get(name, value))
        return self.parameters[name]

    def get_parameter(self, name):
        return self.parameters[name]

    def create_subscription(self, typ, topic, callback, qos):
        self.subscriptions[topic] = (callback, qos)


class MarkerArray:
    def __init__(self):
        self.markers = []


def ros_modules():
    """Provide import types only. No executor or ROS context is started, even on a ROS host."""
    names = {
        'rclpy': '', 'rclpy.time': 'Time', 'rclpy.node': 'Node', 'rclpy.action': 'ActionClient',
        'rclpy.clock': 'Clock ClockType', 'rclpy.qos': 'QoSProfile DurabilityPolicy ReliabilityPolicy qos_profile_sensor_data',
        'cv_bridge': 'CvBridge', 'sensor_msgs.msg': 'Image CameraInfo PointCloud2',
        'sensor_msgs_py': 'point_cloud2', 'geometry_msgs.msg': 'PoseStamped Twist TwistStamped',
        'nav_msgs.msg': 'OccupancyGrid Odometry Path', 'nav2_msgs.action': 'NavigateToPose Spin',
        'std_msgs.msg': 'String Bool Header', 'std_srvs.srv': 'Trigger',
        'tf2_ros': 'Buffer TransformListener TransformException', 'visualization_msgs.msg': 'Marker MarkerArray',
        'lifecycle_msgs.msg': 'State', 'lifecycle_msgs.srv': 'GetState',
        'irobot_create_msgs.msg': 'HazardDetectionVector',
    }
    modules = {}
    for path, attrs in names.items():
        module = modules.setdefault(path, ModuleType(path))
        if '.' in path:
            parent, child = path.split('.')
            setattr(modules.setdefault(parent, ModuleType(parent)), child, module)
        for attr in attrs.split():
            setattr(module, attr, MagicMock(name=attr))
    modules['rclpy.node'].Node = OfflineNode
    modules['tf2_ros'].TransformException = LookupError
    modules['visualization_msgs.msg'].MarkerArray = MarkerArray
    modules['rclpy.time'].Time.from_msg.side_effect = lambda stamp: stamp
    modules['rclpy.action'].ActionClient.side_effect = lambda *args: Mock()
    modules['nav2_msgs.action'].NavigateToPose.Goal.side_effect = NS
    modules['geometry_msgs.msg'].PoseStamped.side_effect = lambda: NS(
        header=NS(), pose=NS(position=NS(), orientation=NS()))
    return modules


with patch.object(sys, 'path', [str(WOO / 'ws_src/osp_tb4'), str(HERE.parent), str(WOO / 'demo'), *sys.path]):
    with patch.dict(sys.modules, ros_modules()), patch.object(sys, 'dont_write_bytecode', True):
        # Import inside the scoped transport fixture. Keep the actual node and planner methods.
        import end_batch  # noqa: F401 - DemoAutopilot imports these lazily.
        import end_census  # noqa: F401
        import demo_autopilot as demo
        import autopilot_package.autopilot as base
        from osp_tb4.core import line_of_sight, safe_grid, world_to_cell
        DEMO_MODULES = {k: v for k, v in sys.modules.items() if k in (
            'end_batch', 'end_census', 'irobot_create_msgs', 'irobot_create_msgs.msg')}


def transform(x=0., y=0., heading=0.):
    q = NS(x=0., y=0., z=math.sin(heading / 2), w=math.cos(heading / 2))
    return NS(transform=NS(translation=NS(x=x, y=y, z=0.), rotation=q))


def observation(t, mid=27, x=3., y=0., edge=32., quiet=True, size=.09, z=.28):
    ns = round(t * 1e9)
    stamp = NS(sec=ns // 10**9, nanosec=ns % 10**9)
    return NS(header=NS(frame_id='odom', stamp=stamp), id=mid,
              pose=NS(position=NS(x=x, y=y, z=z)),
              text=json.dumps(dict(minimum_edge_px=edge, quiet_zone_passed=quiet,
                                   size_m=size, normal_odom=[-1., 0., 0.])))


class ReacquireTests(unittest.TestCase):
    def node(self, enabled=True):
        # Restore the demo's planner-global overrides after each fixture.
        self.addCleanup(setattr, base, 'frontier_goals', base.frontier_goals)
        self.addCleanup(setattr, base, 'coverage_goals', base.coverage_goals)
        n = object.__new__(demo.DemoAutopilot)
        folder = tempfile.TemporaryDirectory(prefix='marker-reacquire-')
        self.addCleanup(folder.cleanup)
        n.overrides = dict(output_dir=folder.name, hang_dump_after=0., travel_speed=.30)
        if enabled is not None:
            n.overrides['marker_reacquire'] = enabled
        with patch.dict(sys.modules, DEMO_MODULES):
            n.__init__()
        n.started = 10.
        n.now = Mock(return_value=100.)
        n.report = Mock()
        n.event = Mock()
        n.finish = Mock()
        n.map_msg = True
        grid = np.zeros((90, 120), dtype=np.int8)
        n.grid_info = lambda: (grid, .05, (-1., -2., 0.))
        n.camera_info(NS(k=[509., 0., 320., 0., 509., 194., 0., 0., 1.], height=360, width=640))
        # Keep each transformer isolated: the incoming detector frame is odom; the demo tracks map points.
        n.tf = Mock()
        n.tf.lookup_transform.side_effect = lambda *args: transform()
        return n

    def feed(self, n, *markers):
        callback, depth = n.subscriptions['/aruco/observations']
        self.assertEqual(depth, 10)
        callback(NS(markers=markers))

    def result(self, n, status):
        n.result(NS(result=lambda: NS(status=status)))

    def goal(self, n):
        # The demo wraps the transport to watch for lost goal responses.
        self.assertTrue(n.pending)
        self.assertEqual(n._req_kind, 'approach')
        return np.array(n.goal_xy), n.plan['goal']['yaw']

    def test_demo_entry_retries_distinct_visible_views_inside_v13_throttle(self):
        n = self.node()
        self.feed(n, observation(99.))
        n.tick()
        first, yaw = self.goal(n)
        self.assertAlmostEqual(yaw, math.atan2(-first[1], 3. - first[0]))
        self.assertTrue(line_of_sight(*n.grid_info(), first, (3., 0.)))
        self.assertLess(np.linalg.norm(first - (3., 0.)), 1.8)
        for status, stamp in [(6, 104.), (4, 108.)]:
            self.result(n, status)
            n.now.return_value = stamp
            n.tick()
            current, _ = self.goal(n)
            self.assertGreaterEqual(np.linalg.norm(current - first), .35)
        self.assertFalse(n.tracks[27]['confirmed'])
        self.result(n, 4)
        n.now.return_value = 111.
        self.assertFalse(n._reacquire_tick([27], 111., n.robot()))
        self.assertEqual(len(n.tracks[27]['reacquire_views']), 3)

    def test_capture_distance_is_required_after_demo_map_conversion(self):
        n = self.node()
        def lookup(target, source, stamp):
            if (target, source) == ('map', 'odom'):
                return transform(10., -3.)
            if (target, source) == ('map', 'base_link'):
                return transform(12., -3.)  # callback pose is 1 m from the target in map
            return transform()  # camera timestamp: robot was actually 3 m away in odom
        n.tf.lookup_transform.side_effect = lookup
        self.feed(n, *(observation(98. + .3 * i) for i in range(5)))
        t = n.tracks[27]
        self.assertEqual(t['quality_closest'], 3.)
        self.assertFalse(t['confirmed'])
        n.tf.lookup_transform.side_effect = lambda a, b, s: transform(2., 0.) if a == 'odom' else lookup(a, b, s)
        self.feed(n, observation(100., edge=20.), observation(100.1, quiet=False), observation(100.1))
        self.assertFalse(t['confirmed'])
        self.feed(n, observation(100.4))
        self.assertTrue(t['confirmed'])
        self.assertEqual(t['quality_closest'], 1.)
        self.assertEqual(len(t['quality_stamps']), 6)

    def test_missing_stamped_tf_never_gives_near_credit(self):
        n = self.node()
        def lookup(target, source, stamp):
            if target == 'odom':
                raise LookupError
            return transform()
        n.tf.lookup_transform.side_effect = lookup
        self.feed(n, *(observation(90. + i * .3, x=1.) for i in range(5)))
        self.assertFalse(n.tracks[27]['confirmed'])
        self.assertEqual(n.tracks[27]['quality_closest'], math.inf)
        self.assertEqual(n.capture_ranges, {})

    def test_count_span_spread_and_distinct_id_gates(self):
        n = self.node()
        for i in range(5):
            self.feed(n, observation(99. + .1 * i, x=1.))
        self.assertFalse(n.tracks[27]['confirmed'])  # five views but only 0.4 s
        for i in range(4):
            self.feed(n, observation(98. + i * .35, mid=61, x=1.))
        self.assertFalse(n.tracks[61]['confirmed'])  # other ID's frames do not count
        for i, x in enumerate((1., 1.25, .75, 1.25, .75)):
            self.feed(n, observation(98. + i * .35, mid=52, x=x))
        self.assertFalse(n.tracks[52]['confirmed'])
        self.assertNotIn(52, n._reacquire_tracks())

    def test_small_target_readability_and_raised_obstacle(self):
        n = self.node()
        self.feed(n, observation(99., size=.055))
        n.tick()
        xy, _ = self.goal(n)
        self.assertLess(np.linalg.norm(xy - (3., 0.)), 1.12)
        self.result(n, 4)
        # A raised surface covers the target-side corridor in the live depth layer.
        scene = n.grid_info()[0].copy()
        scene[:, 70] = 100
        n.raised.augment = Mock(return_value=scene)
        n.now.return_value = 104.
        self.assertFalse(n._reacquire_tick([27], 104., n.robot()))

    def test_recent_near_view_stops_once_and_only_real_frames_confirm(self):
        n = self.node()
        n.goal, n.action_kind, n.action_start = Mock(), 'coverage', 98.
        self.feed(n, observation(100., x=1.4))
        n.tick()
        n.goal.cancel_goal_async.assert_called_once()
        n.now.return_value = 100.4
        n.tick()
        n.goal.cancel_goal_async.assert_called_once()
        self.assertFalse(n.tracks[27]['confirmed'])
        self.feed(n, *(observation(100. + .33 * i, x=1.4) for i in range(1, 5)))
        self.assertTrue(n.tracks[27]['confirmed'])

    def test_does_not_cancel_for_invisible_blocked_or_late_view(self):
        for condition in ('occluded', 'blocked', 'late'):
            with self.subTest(condition=condition):
                n = self.node()
                self.feed(n, observation(99.))
                n.goal, n.action_kind, n.action_start = Mock(), 'explore', 99.
                if condition == 'occluded':
                    grid, *_ = n.grid_info()
                    grid[:, 70] = -1   # full unknown partition, target beyond it
                if condition == 'blocked':
                    n.blocked.zones.append((2., 0., 'bump', 4.))
                if condition == 'late':
                    n.now.return_value = n.started + n.limit - 2.
                    n.action_start = n.now() - 1.
                n.tick()
                n.goal.cancel_goal_async.assert_not_called()

    def test_preemption_rechecks_the_map_before_sending(self):
        n = self.node()
        self.feed(n, observation(99.))
        n.goal, n.action_kind, n.action_start = Mock(), 'coverage', 99.
        n.tick()
        n.goal.cancel_goal_async.assert_called_once()
        self.assertEqual(n.tracks[27]['reacquire_views'], [])
        self.result(n, 5)
        n.grid_info()[0][:, 70] = 100
        n.map_version += 1
        n.now.return_value = 100.2
        self.assertFalse(n._reacquire_tick([27], n.now(), n.robot()))
        self.assertFalse(n.pending)
        self.assertNotIn(27, n.attempts)

    def test_reaim_only_from_a_safe_close_viewpoint(self):
        n = self.node()
        self.feed(n, observation(90.))
        n.goal, n.targeting, n.action_kind, n.action_start = Mock(), 27, 'approach', 90.
        n.approach_endpoint = np.array([2., 1.])
        n.tf.lookup_transform.side_effect = lambda a, b, s: transform(1.48, 0., math.pi / 2) if b == 'base_link' else transform()
        n.tick()
        n.goal.cancel_goal_async.assert_called_once()
        self.assertTrue(n.tracks[27]['reacquire_turned'])
        self.result(n, 5)
        n.now.return_value = 102.2
        n.tick()
        xy, yaw = self.goal(n)
        self.assertLess(math.dist(xy, (1.48, 0.)), .12)
        self.assertAlmostEqual(yaw, math.atan2(-xy[1], 3. - xy[0]))

    def test_default_off_and_legacy_pull_final_orientation(self):
        for enabled in (None, True):
            n = self.node(enabled)
            callback = n.subscriptions['/aruco/observations'][0]
            self.assertEqual(callback, n._capture_observations if enabled else n.observations)
            self.feed(n, observation(99.))
            n.pulls.dispatched(27, (1.6, .4))
            send = Mock()
            n.send = send
            base.Autopilot.navigate(n, (1.6, .4), 1., 'coverage')
            q = send.call_args.args[1].pose.pose.orientation
            self.assertAlmostEqual(2 * math.atan2(q.z, q.w), math.atan2(-.4, 1.4) if enabled else 1.)

    def test_deadline_and_provisional_ids(self):
        n = self.node()
        self.feed(n, observation(n.started - .1), observation(n.started + n.limit))
        self.assertEqual(n.tracks, {})
        self.feed(n, observation(98., mid=6, edge=20.), observation(99., mid=9, quiet=False))
        self.assertEqual(n._reacquire_tracks(), [])
        self.feed(n, observation(99.))
        n.now.return_value = n.started + n.limit
        self.feed(n, observation(n.now() - .1, mid=88))  # delivery after deadline
        self.assertNotIn(88, n.tracks)
        n.tick()
        n.finish.assert_called_once_with('timeout')
        self.assertFalse(n.pending)
        self.assertFalse(any(t['confirmed'] for t in n.tracks.values()))

    def test_default_off_keeps_v13_inspection_cooldown(self):
        n = self.node(None)
        self.feed(n, observation(99.))
        n.attempts[27] = 94.
        n.goal, n.action_kind, n.action_start = Mock(), 'coverage', 98.
        n.tick()
        n.goal.cancel_goal_async.assert_not_called()
        self.assertNotIn('reacquire_views', n.tracks[27])

    def test_recorded_real_grid_and_track_geometry(self):
        # Final field map and measured trail/track are offline geometry fixtures only.
        run = WOO / 'field_runs/20261120_201857'
        meta = yaml.safe_load((run / 'map.yaml').read_text())
        image = cv2.imread(str(run / meta['image']), cv2.IMREAD_GRAYSCALE)[::-1]
        grid = np.where(image == 205, -1, np.where(image < 128, 100, 0)).astype(np.int8)
        res, origin = meta['resolution'], meta['origin']
        trail = np.asarray(json.loads((run / 'trail.json').read_text()))
        tracks = json.loads((run / 'markers.json').read_text())
        rows = [json.loads(s) for s in (run / 'observation_samples.jsonl').read_text().splitlines()]
        for track in tracks:
            with self.subTest(mid=track['id']):
                target = np.array([track['x'], track['y'], track['z']])
                samples = [s for s in rows if s['id'] == track['id'] and s['minimum_edge_px'] >= 21.]
                size = np.median([s['estimated_size_m'] for s in samples])
                # Use a recorded trail vertex as an observer-side direction for this map-only test.
                observer = trail[np.argmin(abs(np.linalg.norm(trail - target[:2], axis=1) - 1.6))]
                ray = observer - target[:2]
                normal = ray / np.linalg.norm(ray)
                geometry = (grid, res, origin, observer, target, normal, 1.3, size,
                            np.array([[509., 0., 320.], [0., 509., 194.], [0., 0., 1.]]), 360)
                xy, _ = base.reacquire_view(*geometry, [], lambda pts: np.ones(len(pts), bool), 10.)
                other, _ = base.reacquire_view(*geometry, [xy], lambda pts: np.ones(len(pts), bool), 10.)
                self.assertGreaterEqual(np.linalg.norm(other - xy), .35)
                for point in (xy, other):
                    self.assertTrue(line_of_sight(grid, res, origin, point, target[:2]))
                    self.assertTrue(safe_grid(grid, res, observer, origin)[world_to_cell(point, res, origin)])

    def test_far_noisy_quality_views_do_not_corrupt_near_estimate_or_confirm(self):
        n = self.node()
        # Robot at origin sees marker at ~5 m with 0.45 m far-range stereo offset (< 0.6 m gate)
        n.tf.lookup_transform.side_effect = lambda a, b, s: transform()
        self.feed(n, *(observation(90. + .3 * i, x=5.0, y=.45) for i in range(6)))
        self.assertFalse(n.tracks[27]['confirmed'])
        # Robot drives to (3.8, 0.0) so capture range is 1.2 m and gets 5 crisp views at (5.0, 0.0)
        n.tf.lookup_transform.side_effect = lambda a, b, s: transform(3.8, 0.) if b == 'base_link' else transform()
        self.feed(n, *(observation(95. + .25 * i, x=5.0, y=0.0) for i in range(5)))
        t = n.tracks[27]
        self.assertTrue(t['confirmed'])
        est = n.point_estimate(t)
        self.assertAlmostEqual(float(est[0]), 5.0, delta=0.02)
        self.assertAlmostEqual(float(est[1]), 0.0, delta=0.02)

    def test_approach_cache_holds_multiple_targets_across_robot_motion(self):
        n = self.node()
        with patch.object(base, 'approach_goal', side_effect=[np.array([2., 0.]), np.array([0., 2.]), np.array([2., 0.])]) as ag:
            grid, res, origin = n.grid_info()
            g1 = base.Autopilot.approach(n, grid, res, origin, np.array([0., 0.]), np.array([3., 0.]))
            g2 = base.Autopilot.approach(n, grid, res, origin, np.array([0., 0.]), np.array([0., 3.]))
            # Within 0.45 m motion on same map_version, both targets hit cache without recomputation
            g1_hit = base.Autopilot.approach(n, grid, res, origin, np.array([0.2, 0.]), np.array([3., 0.]))
            g2_hit = base.Autopilot.approach(n, grid, res, origin, np.array([0.2, 0.]), np.array([0., 3.]))
            self.assertEqual(ag.call_count, 2)
            np.testing.assert_array_equal(g1, g1_hit)
            np.testing.assert_array_equal(g2, g2_hit)
            n.map_version += 1
            base.Autopilot.approach(n, grid, res, origin, np.array([0.2, 0.]), np.array([3., 0.]))
            self.assertEqual(ag.call_count, 3)


if __name__ == '__main__':
    unittest.main(verbosity=2)
