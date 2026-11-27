"""Offline planner and demo-dispatch checks. No executor, action server or velocity publisher."""
import importlib
import itertools
import json
import math
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np
import yaml
from osp_tb4.core import VisibilityPlanner, cells_to_world, geodesic_field, safe_grid, world_to_cell
from raised_surfaces import RaisedLayer
from surface_route import InterleavedRoute, MAX_SURFACES, RESERVE_S, SurfaceRoute, wrap


def planner_node():
    vis = VisibilityPlanner()
    return SimpleNamespace(
        camera_k=np.array([[509., 0, 320.], [0, 509., 194.], [0, 0, 1.]]),
        camera_height_px=360, seen_size_m=.05, size_min=.15, size_max=.25,
        travel_speed=.24, max_w=.65, scan_clearance=.32, virtual_clearance=.32,
        raised=None, map_version=1, view_exhausted=set(), visibility=vis,
        observed_novel_mask=vis.novel_mask, now=lambda: 200.,
        _goal_mask=lambda pts, *args, **kw: np.ones(len(pts), bool))


def room():
    grid = np.zeros((118, 176), np.int8)
    grid[[3, -4], :] = 100
    grid[:, [3, -4]] = 100
    grid[39:50, 42:56] = 100
    grid[60:77, 118:133] = 100
    return grid, .05, (0., 0., 0.)


def recorded_map():
    folder = Path(__file__).resolve().parents[1]/'field_runs'/'20261120_201857'
    if not (folder/'map.yaml').is_file():
        folder = Path(__file__).resolve().parent/'testdata'/'20261120_201857'
    meta = yaml.safe_load((folder/'map.yaml').read_text())
    pixels = cv2.imread(str(folder/meta['image']), cv2.IMREAD_GRAYSCALE)[::-1]
    grid = np.select([pixels == 0, pixels == 254], [100, 0], default=-1).astype(np.int8)
    return grid, meta['resolution'], tuple(meta['origin'])


def schedule(scene, start, region_balance):
    """Frozen-map scheduling ablation: ideal arrival times, missed depth at every stop."""
    node = planner_node()
    route = SurfaceRoute()
    xy, yaw, elapsed = np.array(start), .12, 0.
    node.now = lambda: elapsed
    regions = set()
    with nullcontext() if region_balance else patch('surface_route.Counter', return_value=Counter()):
        while route.due(elapsed, 180.-elapsed, 1, False):
            views = route.rank(node, *scene, xy, yaw, 180.-elapsed)
            if not views:
                break
            v = views[0]
            route.dispatch(v, elapsed)
            regions.add(v.region)
            elapsed += v.seconds
            xy, yaw = np.array(v.xy), v.yaw
    return len(regions), elapsed


class SurfaceTests(unittest.TestCase):
    def setUp(self):
        self.n = planner_node()
        self.route = SurfaceRoute()
        self.scene = room()
        self.robot = np.array([3.4, 2.4])

    def rank(self, scene=None, robot=None, remaining=180.):
        return self.route.rank(self.n, *(self.scene if scene is None else scene),
                               self.robot if robot is None else robot, .12, remaining)

    def test_interleaves_before_the_second_confirmation_and_reserves_travel_time(self):
        self.route = InterleavedRoute()
        self.assertFalse(self.route.due(10., 590., 3, True))
        self.assertTrue(self.route.due(45., 555., 3, True))
        views = self.rank()
        self.assertTrue(views)
        self.assertTrue(all(v.seconds <= 26. for v in views))
        self.route.dispatch(views[0], 45.)
        self.assertFalse(self.route.due(49., 551., 3, True))
        self.route.predicted_service_s = 40.
        self.assertFalse(self.route.due(110., 490., 2, True))
        self.assertTrue(self.route.due(110., 490., 2, False))
        self.assertFalse(self.route.due(550., 3., 1, False))

    def test_interleaved_views_require_lidar_support_and_unseen_camera_area(self):
        self.route = InterleavedRoute()
        grid, res, origin = self.scene
        self.assertTrue(self.rank())
        for r, c in zip(*np.nonzero(grid >= 65)):
            x, y = np.floor(cells_to_world(r, c, res, origin)[0] / .40).astype(int)
            for side in range(8):
                for band in (0, 1):
                    self.route.seen[(x, y, side, band)] = .50
        self.assertFalse(self.rank())
        self.route = InterleavedRoute()
        grid[:] = 0
        layer = self.n.raised = RaisedLayer()
        points = np.array([[x, 2.5, .34] for x in np.arange(4.5, 5.1, .02)])
        layer.add(points)
        layer.add(points)
        self.assertFalse(self.rank())

    def test_aimed_reachable_and_deterministic(self):
        first = self.rank()
        self.assertTrue(first)
        self.assertEqual(first, self.rank())
        field = geodesic_field(safe_grid(*self.scene[:2], self.robot, self.scene[2], .32),
                               *self.scene[1:], self.robot)
        for v in first:
            self.assertAlmostEqual(v.path_m, field[world_to_cell(v.xy, *self.scene[1:])])
            self.assertGreaterEqual(self.scene[0][world_to_cell(v.target, *self.scene[1:])], 65)
            self.assertAlmostEqual(v.yaw, math.atan2(v.target[1]-v.xy[1], v.target[0]-v.xy[0]))
            self.assertLessEqual(v.seconds, 48)
        self.assertLessEqual(self.route.stats['anchors'], MAX_SURFACES)

    def test_deadline_and_calibration(self):
        self.assertFalse(self.rank(remaining=RESERVE_S))
        self.assertIn('time_budget', self.route.stats['reject'])
        self.n.camera_k = None
        self.assertFalse(self.rank())
        self.assertEqual(self.route.stats['fallback'], 'calibration_or_map_budget')

    def test_barriers_and_masks_block_entire_routes(self):
        grid, res, origin = self.scene
        grid[:] = 0
        grid[:, 120] = 100
        grid[:, 88:90] = -1
        self.assertFalse(self.rank())
        grid[:, 88:90] = 0
        self.assertTrue(self.rank())
        def mask(pts, _grid, resolution, _origin, clearance, virtual, soft):
            self.assertTrue(soft)
            self.assertGreaterEqual(min(clearance, virtual), .32)
            return (pts[:, 0] < 4.4) | (pts[:, 0] > 4.8)
        self.n._goal_mask = mask
        # Every candidate beyond the cut is forbidden even if its endpoint alone passes the mask.
        for v in self.rank():
            self.assertLess(v.xy[0], 4.4)

    def test_rotated_origin_and_unknown_occlusion(self):
        grid, res, _ = self.scene
        origin = (-6.21, 1.43, .67)
        robot = cells_to_world(48, 68, res, origin)[0]
        views = self.rank((grid, res, origin), robot)
        self.assertTrue(views)
        for v in views:
            self.assertEqual(grid[world_to_cell(v.target, res, origin)], 100)
        grid[:] = 0
        grid[50, 55] = 100
        grid[:, 48] = -1
        p, t = cells_to_world([50, 50], [42, 55], res, origin)
        self.assertFalse(SurfaceRoute._clear_sight(grid, res, origin, p[None], t[None])[0])

    def test_small_box_and_raised_depth(self):
        grid, res, origin = self.scene
        grid[:] = 0
        self.assertFalse(self.rank())
        layer = self.n.raised = RaisedLayer()
        p = np.array([[x, 2.5, .34] for x in np.arange(4.5, 5.1, .02)])
        layer.add(p)
        self.assertFalse(self.rank())
        layer.add(p)
        views = self.rank()
        self.assertTrue(any(v.band == 0 for v in views))
        for v in views:
            if v.band == 0:
                self.assertGreater(self.n.camera_k[0, 0]*.05*math.cos(wrap(v.normal-v.yaw-math.pi))
                                   / (math.dist(v.xy, v.target)+.0596), 22.)

    def test_depth_is_directional_and_only_credits_observed_height(self):
        v = next(v for v in self.rank() if v.band == 0)
        target, cam = np.array(v.target), np.array(v.xy)
        point = np.array([[*target, .36]])
        self.route.dispatch(v, 200.)
        self.assertFalse(self.route.seen)
        self.route.observe(point, cam, v.yaw+math.pi, .35)
        self.assertFalse(self.route.seen)
        self.route.observe(point, cam, v.yaw, .35)
        far = self.route.bands(self.n)[0][-1]
        self.assertTrue(self.route._evidence(target, v.normal, 0, far))
        self.assertFalse(self.route._evidence(target, v.normal+math.pi, 0, far))
        self.assertFalse(self.route._evidence(target, v.normal, 1, far))
        self.rank()
        self.assertIn('camera_seen', self.route.stats['reject'])

    def test_retry_and_region_service(self):
        first = self.rank()[0]
        self.route.dispatch(first, self.n.now())
        next_views = self.rank()
        self.assertNotEqual(first.region, next_views[0].region)
        self.assertIn('retry_cooldown', self.route.stats['reject'])
        self.assertFalse(any(math.dist(v.target, first.target) < .65 and v.band == first.band
                             and abs(wrap(v.normal-first.normal)) < .82 for v in next_views))
        self.n.now = lambda: 330.
        self.rank()
        self.assertNotIn('retry_cooldown', self.route.stats['reject'])

    def test_last_marker_gate_and_frontier_handoff(self):
        self.assertFalse(self.route.due(20., 300., 2, True))
        self.assertFalse(self.route.due(20., 300., 0, True))
        self.assertTrue(self.route.due(20., 300., 1, True))
        self.assertFalse(self.route.due(21., 300., 1, True))
        self.route.streak = 2
        self.assertFalse(self.route.due(25., 300., 1, True))
        self.assertEqual(self.route.streak, 0)

    def test_recorded_slam_snapshot(self):
        scene = recorded_map()
        views = self.rank(scene, np.zeros(2))
        self.assertTrue(views)
        self.assertEqual(views, self.rank(scene, np.zeros(2)))
        self.assertLessEqual(len(views), 12)

    def test_180s_region_scheduling_ablation(self):
        for scene, start in [(room(), [3.4, 2.4]), (recorded_map(), [0., 0.])]:
            greedy, _ = schedule(scene, start, False)
            balanced, elapsed = schedule(scene, start, True)
            self.assertGreater(balanced, greedy)
            self.assertLessEqual(elapsed, 180.-RESERVE_S)


def offline_demo_modules():
    """Supply import-only ROS names. The two actual autopilot classes and planner run locally."""
    names = ('rclpy rclpy.action rclpy.clock rclpy.node rclpy.qos cv_bridge sensor_msgs.msg '
             'geometry_msgs.msg nav_msgs.msg nav2_msgs.action std_msgs.msg std_srvs.srv tf2_ros '
             'visualization_msgs.msg sensor_msgs_py lifecycle_msgs.msg lifecycle_msgs.srv').split()
    stubs = {name: Mock() for name in names}
    stubs['rclpy.node'].Node = object
    stubs['tf2_ros'].TransformException = RuntimeError
    return stubs


class DemoIntegration(unittest.TestCase):
    def test_realized_flags_and_unconfigured_run_directory(self):
        class OfflineNode:
            create_timer = create_subscription = create_publisher = create_client = create_service = get_logger = Mock()

            def __init__(self, name):
                self.params = {}
                self._parameter_overrides = overrides

            def declare_parameter(self, key, default):
                self.params[key] = SimpleNamespace(value=overrides.get(key, default))
                return self.params[key]

            def get_parameter(self, key):
                return self.params[key]

        for configured, existing, surface, reacquire in itertools.product((False, True), repeat=4):
            overrides = {'surface_route': surface, 'marker_reacquire': reacquire}
            if configured:
                overrides['output_dir'] = '/configured/run'
            stubs = offline_demo_modules()
            stubs['rclpy.node'].Node = OfflineNode
            with patch.dict(sys.modules, stubs):
                # The constructors under test must inherit the import-only Node, even
                # when the surrounding suite previously imported the ROS-backed class.
                for name in ('demo_autopilot', 'autopilot_package.autopilot', 'autopilot_package'):
                    sys.modules.pop(name, None)
                demo = importlib.import_module('demo_autopilot').DemoAutopilot
                with (patch.object(Path, 'mkdir'), patch.object(Path, 'is_file', return_value=existing),
                      patch.object(Path, 'read_text', return_value='{"other":1}'),
                      patch.object(Path, 'write_text', autospec=True) as write,
                      patch.object(Path, 'replace') as replace, patch.object(demo, '_publish_blocked')):
                    instance = demo()
                    self.assertEqual(write.call_count, int(configured and existing))
                    self.assertEqual(replace.call_count, write.call_count)
                    if write.called:
                        path, data = write.call_args.args
                        self.assertEqual(path.name, 'run_args.scan.tmp')
                        args = json.loads(data)
                        self.assertIs(args['surface_route'], surface)
                        self.assertIs(args['marker_reacquire'], reacquire if 'marker_reacquire' in instance.params else False)
                        self.assertEqual(args['other'], 1)

    def test_real_goal_masks_exclude_virtual_wall_and_failed_zone(self):
        with patch.dict(sys.modules, offline_demo_modules()):
            module = importlib.import_module('demo_autopilot')
            node = object.__new__(module.DemoAutopilot)
            node.__dict__.update(vars(planner_node()))
            del node._goal_mask
            node._clear_cache = node.bump_walls = node.room_reg = None
            node.fast_escape = False
            node.room_scope = ''
            node.bumps, node.room_ring_pts = [], []
            node.blocked = module.BlockedZones()
            grid, res, origin = room()
            grid[:] = 0
            grid[:, 145] = 100
            xy = np.array([3.4, 2.4])
            route = SurfaceRoute()
            def plan():
                return route.rank(node, grid, res, origin, xy, 0., 140.)
            self.assertTrue(plan())
            node.room_ring_pts = [(5., y) for y in np.arange(0., 6., .1)]
            self.assertFalse(plan())
            node.room_ring_pts = []
            node.blocked.zones = [(5., 3., 'test', 3.9)]
            self.assertFalse(plan())

    def test_selection_dispatch_rejection_and_marker_priority(self):
        with patch.dict(sys.modules, offline_demo_modules()):
            module = importlib.import_module('demo_autopilot')
            node = object.__new__(module.DemoAutopilot)
            node.__dict__.update(vars(planner_node()))
            node.surface_route = SurfaceRoute()
            node.furniture_end_looks = node.abeam_glance = False
            node.batch = None
            odom = SimpleNamespace(twist=SimpleNamespace(twist=SimpleNamespace(
                angular=SimpleNamespace(z=.0), linear=SimpleNamespace(x=.21, y=0.))),
                header=SimpleNamespace(stamp=SimpleNamespace(sec=170, nanosec=0)))
            node._on_odom(odom)
            self.assertEqual(node.odom_v, .21)
            self.assertEqual(node.furniture_motion_stamp, 170.)
            node.tracks = {10: {'confirmed': True}, 20: {'confirmed': True}}
            node.target_count, node.started, node.limit = 3, 0., 600.
            xy = np.array([3.4, 2.4])
            node._pose = lambda: (*xy, .12)
            node._restricting = lambda: False
            node._marker_pull = lambda *args: None
            node.perimeter = node.batch = node.tiers = node.furniture_ends = None
            node.blocked = module.BlockedZones()
            node.event = Mock()
            node.timings, node.plan = {}, {}
            node._publish_plan = Mock()
            node.sweep_queue, node.visited, node._idle_pairs = [], [], []
            node.transit_tree = 'navigate_transit.xml'
            node._strike_at, node.fast_escape, node.face_coverage = None, False, False
            with patch.object(module.Autopilot, 'navigate', autospec=True) as dispatch:
                goal = node._frontier_then_local(*room(), xy)[0]
                v = node.surface_route.choice
                node.visited.append(goal)
                node.navigate(goal, 1.9, 'explore')
                dispatch.assert_called_once_with(node, v.xy, v.yaw, 'coverage')
                self.assertIs(node.surface_route.active, v)
                self.assertEqual(node.plan['goal']['kind'], 'surface_route')
                self.assertEqual(node.visited, [])
                self.assertTrue(node._surface_route_result('rejected'))
                self.assertIsNone(node.surface_route.active)
                self.assertFalse(node.surface_route.seen)
            node.tiers = SimpleNamespace(safe_hops=lambda *a, **k: [])
            node.now = lambda: 205.
            node._frontier_views = lambda *args: [xy]
            self.assertTrue(np.array_equal(node._frontier_then_local(*room(), xy)[0], xy))
            self.assertIsNone(node.surface_route.choice)
            self.assertTrue(node.event.call_args.kwargs['tier_rejected'])
            node._marker_pull = lambda *args: (17, xy, .8, 2.1)
            with patch.object(node.surface_route, 'rank', side_effect=AssertionError('preempted pull')):
                self.assertTrue(np.array_equal(node._frontier_then_local(*room(), xy)[0], xy))
                self.assertEqual(node.pull_choice[0], 17)
            node.surface_route = None
            node._marker_pull = lambda *args: None
            before = node.event.call_count
            self.assertTrue(np.array_equal(node._frontier_then_local(*room(), xy)[0], xy))
            self.assertEqual(node.event.call_count, before)


if __name__ == '__main__':
    unittest.main()
