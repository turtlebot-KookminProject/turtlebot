"""v3.2 marker hints (2026-12-12, field runs 134003..144441): gate-rejected decodes -> one 'go look' goal.

Runs without ROS (python3 demo/test_field_v32_hint.py): ROS modules are stubbed only when missing.
Trust rule under test: a hint never creates, feeds or confirms a track; deny list acts on hints only.
"""
import json
import math
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'ws_src' / 'osp_tb4'))

if 'tf2_ros' not in sys.modules:
    try:
        import tf2_ros  # noqa: F401
    except ImportError:
        stub = types.ModuleType('tf2_ros')
        stub.TransformException = type('TransformException', (Exception,), {})
        stub.Buffer = stub.TransformListener = object
        sys.modules['tf2_ros'] = stub

import marker_hints as mh  # noqa: E402


def sighting(stamp, cam=(0., 0.), bearing=0., point=None):
    return dict(stamp=stamp, cam=cam, bearing=bearing, point=point, px=20.)


def meta(px=20., ray=(1., 0., 0.), cam=(0., 0., .2), point=None):
    return dict(ray=list(ray), cam=list(cam), px=px, point=point, reason='gate')


def fake_node(**kw):
    n = types.SimpleNamespace(
        started=0., finished=False, limit=600., rec=None, goal=None, pending=False, cancel_requested=False,
        action_kind='explore', action_start=0., observe_until=0., tracks={}, target_count=3, map_msg=object(),
        perimeter_guard_hold=False, _priority_marker=None, pulls=types.SimpleNamespace(active=None),
        sweep_queue=[], goal_xy=None, need_scan=True, t=100., events=[])
    n.now = lambda: n.t
    n.event = lambda name, **f: n.events.append((name, f))
    grid = np.zeros((200, 200), np.int16)
    grid[:, 150] = 100                                       # wall at x = 7.5 m (origin 0, res .05)
    n.grid_info = lambda: (grid, .05, [0., 0., 0.])
    n.robot = lambda: np.array([1., 5.])
    n.approach = mock.MagicMock(return_value=np.array([5.7, 5.]))
    n.cancel = mock.MagicMock(side_effect=lambda: setattr(n, 'cancel_requested', True))
    n._undo_visited = mock.MagicMock()

    def navigate(xy, yaw, kind):
        n.goal, n.goal_xy, n.action_kind, n.nav = object(), (float(xy[0]), float(xy[1])), kind, (xy, yaw, kind)
    n.navigate = mock.MagicMock(side_effect=navigate)
    n.__dict__.update(kw)
    return n


def holder(n, **kw):
    return mh.MarkerHintHolder(n, subscribe=False, **kw)


IDENTITY = lambda p: np.asarray(p, float)   # noqa: E731  (odom == map)


def feed(h, mid, stamps, px=20., ray=(1., 0., 0.), cam=(1., 5., .2)):
    for s in stamps:
        h.add(mid, s, meta(px=px, ray=ray, cam=cam), IDENTITY)


class PureFunctionTest(unittest.TestCase):
    def test_parse_hint(self):
        good = json.dumps(dict(ray_odom=[1, 0, 0], camera_odom=[0, 0, .2], size_px=19., reason='gate',
                               point_odom=None))
        self.assertEqual(mh.parse_hint(good)['px'], 19.)
        self.assertIsNone(mh.parse_hint('not json'))
        self.assertIsNone(mh.parse_hint(json.dumps(dict(ray_odom=[0, 0, 1], camera_odom=[0, 0, 0], size_px=20))))
        self.assertIsNone(mh.parse_hint(json.dumps(dict(ray_odom=[1, 0], camera_odom=[0, 0, 0], size_px=20))))

    def test_consistency_needs_two_frames_on_the_same_ray(self):
        self.assertIsNone(mh.consistent([sighting(10.)], 10.5))
        self.assertIsNone(mh.consistent([sighting(10.), sighting(10.)], 10.5))            # same frame twice
        self.assertIsNone(mh.consistent([sighting(10.), sighting(11., bearing=math.radians(20))], 11.5))
        self.assertIsNone(mh.consistent([sighting(10.), sighting(11., cam=(2., 0.))], 11.5))  # far camera
        self.assertIsNone(mh.consistent([sighting(10.), sighting(50.)], 50.5))           # outside window
        self.assertEqual(len(mh.consistent([sighting(10.), sighting(11., bearing=math.radians(4))], 11.5)), 2)
        # different viewpoints agree through depth points
        g = mh.consistent([sighting(10., point=(4., 4.)), sighting(12., cam=(3., 0.), bearing=1.2,
                                                                     point=(4.3, 4.2))], 12.5)
        self.assertEqual(len(g), 2)

    def test_estimate_target_depth_then_map_ray_then_default(self):
        grid = np.zeros((100, 100), np.int16)
        grid[:, 60] = 100                                                     # wall at x = 3.0 m
        g = [sighting(1., point=(2., 1.)), sighting(2., point=(2.2, 1.))]
        t, normal, src = mh.estimate_target(g, grid, .05, [0., 0., 0.])
        self.assertEqual(src, 'depth')
        np.testing.assert_allclose(t, [2.1, 1.])
        t, normal, src = mh.estimate_target([sighting(1., cam=(0., 2.))], grid, .05, [0., 0., 0.])
        self.assertEqual(src, 'map_ray')
        self.assertAlmostEqual(t[0], 3.0, delta=.05)
        np.testing.assert_allclose(normal, [-1., 0.], atol=1e-6)
        t, _, src = mh.estimate_target([sighting(1., bearing=math.pi)], grid, .05, [0., 0., 0.])
        self.assertEqual(src, 'default_range')                                # leaves the map: 4 m default


class TrustAndFilterTest(unittest.TestCase):
    def test_hint_never_touches_tracks(self):
        n = fake_node(t=12.5)
        h = holder(n)
        feed(h, 993, [10., 11., 12.])
        self.assertEqual(n.tracks, {})
        self.assertEqual([e for e, _ in n.events], ['hint_seen', 'hint_seen'])
        self.assertTrue(n.events[1][1]['consistent'])

    def test_deny_list_and_min_px_only_drop_hints(self):
        n = fake_node()
        h = holder(n)
        for mid in (0, 341, 682, 1023):
            self.assertFalse(h.add(mid, 10., meta(px=60.), IDENTITY))
        self.assertFalse(h.add(325, 10., meta(px=11.9), IDENTITY))
        self.assertTrue(h.add(325, 11., meta(px=12.), IDENTITY))
        self.assertEqual(set(h.sightings), {325})
        h2 = holder(n, deny_ids=[])                                           # configurable
        self.assertTrue(h2.add(0, 10., meta(px=60.), IDENTITY))

    def test_ids_owned_by_the_normal_pipeline_are_ignored(self):
        n = fake_node(tracks={5: dict(confirmed=True, quality_points=[1], stamps=[1.]),
                              6: dict(confirmed=False, quality_points=[[1, 2, 3]], stamps=[1.])})
        h = holder(n)
        self.assertFalse(h.add(5, 10., meta(), IDENTITY))
        self.assertFalse(h.add(6, 10., meta(), IDENTITY))


class DecisionTest(unittest.TestCase):
    def test_idle_dispatches_one_goal_per_id(self):
        n = fake_node()
        h = holder(n)
        feed(h, 993, [95., 96.])
        self.assertTrue(h.tick(100.))
        self.assertEqual(n.nav[2], 'coverage')
        target = n.approach.call_args[0][4]
        self.assertAlmostEqual(target[0], 7.5, delta=.05)                     # first wall cell on the ray
        ev = [f for e, f in n.events if e == 'hint_goal']
        self.assertTrue(ev[0]['dispatched'])
        self.assertEqual(ev[0]['source'], 'map_ray')
        h.result('coverage', 4, False)
        self.assertEqual([f['reason'] for e, f in n.events if e == 'hint_result'], ['arrived'])
        n.goal = None
        n.t = 200.
        feed(h, 993, [198., 199.])
        self.assertFalse(h.tick(200.))                                        # once per ID
        self.assertEqual(n.navigate.call_count, 1)

    def test_single_sighting_does_nothing(self):
        n = fake_node()
        h = holder(n)
        feed(h, 993, [99.])
        self.assertFalse(h.tick(100.))
        n.navigate.assert_not_called()

    def test_preempts_exploration_via_cancel_then_dispatch(self):
        n = fake_node(goal=object(), action_kind='explore')
        h = holder(n)
        feed(h, 817, [95., 96.])
        self.assertTrue(h.tick(100.))
        n.cancel.assert_called_once()
        n.navigate.assert_not_called()
        n.goal, n.cancel_requested = None, False                              # explore result arrived
        n.t = 100.5
        self.assertTrue(h.tick(100.5))
        n._undo_visited.assert_called_once()
        self.assertEqual(n.nav[2], 'coverage')

    def test_never_preempts_approach_pull_recovery_start_or_fresh_real_marker(self):
        cases = [dict(goal=object(), action_kind='approach'),
                 dict(pulls=types.SimpleNamespace(active=(7, (1., 1.)))),
                 dict(rec=object()),
                 dict(t=5.),                                                    # start grace
                 dict(t=570.),                                                  # too little time left
                 dict(goal=object(), action_kind='scan'),
                 dict(tracks={7: dict(confirmed=False, quality_points=[], stamps=[99.])})]
        for kw in cases:
            n = fake_node(**kw)
            h = holder(n)
            feed(h, 993, [n.t - 5., n.t - 4.])
            self.assertFalse(h.tick(n.t), kw)
            n.cancel.assert_not_called()
            n.navigate.assert_not_called()

    def test_real_marker_priority_during_cancel_wins(self):
        n = fake_node(goal=object(), action_kind='explore')
        h = holder(n)
        feed(h, 817, [95., 96.])
        h.tick(100.)
        n.cancel_requested = False
        n.goal, n.action_kind = object(), 'approach'                           # normal inspection took over
        self.assertFalse(h.tick(100.3))
        n.navigate.assert_not_called()
        self.assertIsNone(h.active)

    def test_goal_cap_and_max_goals(self):
        n = fake_node()
        h = holder(n, max_goals=1, cooldown_s=0.)
        feed(h, 993, [95., 96.])
        h.tick(100.)
        n.t = 146.
        self.assertFalse(h.tick(146.))
        n.cancel.assert_called_once()                                          # 45 s cap
        h.result('coverage', 5, True)
        n.goal, n.cancel_requested = None, False
        feed(h, 817, [146., 146.5])
        self.assertFalse(h.tick(147.))                                         # max_goals reached
        self.assertEqual(n.navigate.call_count, 1)


class WiringTest(unittest.TestCase):
    def test_default_off_and_hooks_guarded(self):
        src = (HERE / 'demo_autopilot.py').read_text()
        self.assertIn("self.marker_hints = None\n        if self.declare_parameter('marker_hints', False).value:", src)
        self.assertIn("if hints is not None and self.started is not None and not self.finished and hints.tick(", src)
        det = (HERE.parent / 'ws_src/osp_tb4/osp_tb4/aruco_depth.py').read_text()
        self.assertIn("self.hint_pub = None\n        if self.declare_parameter('marker_hints', False).value:", det)
        self.assertIn("'/aruco/marker_hints'", det)
        # the hint path publishes only on its own topic; observations are never built from it
        hint_fn = det[det.index('        def hint(c, mid, reason):'):det.index('        def validate(')]
        self.assertNotIn('out.markers', hint_fn)
        self.assertNotIn('/aruco/observations', hint_fn)
        launch = (HERE / 'demo.launch.py').read_text()
        self.assertIn('"marker_hints": marker_hints', launch)


class DetectorHintTest(unittest.TestCase):
    """aruco_depth.ArucoDepth.hint_marker with ROS message stubs when ROS is absent."""

    def setUp(self):
        stubs = {}
        for name in ('rclpy', 'rclpy.node', 'rclpy.qos', 'cv_bridge', 'sensor_msgs', 'sensor_msgs.msg',
                     'visualization_msgs', 'visualization_msgs.msg'):
            try:
                __import__(name)
            except ImportError:
                stubs[name] = types.ModuleType(name)
        if stubs:
            class Obj:
                def __init__(self, **kw):
                    self.__dict__.update(kw)

                def __getattr__(self, k):
                    v = Obj()
                    setattr(self, k, v)
                    return v

            class Marker(Obj):
                ARROW, ADD, SPHERE = 0, 0, 2
            if 'rclpy.node' in stubs:
                stubs['rclpy.node'].Node = object
            if 'rclpy.qos' in stubs:
                stubs['rclpy.qos'].qos_profile_sensor_data = None
            if 'cv_bridge' in stubs:
                stubs['cv_bridge'].CvBridge = object
            if 'sensor_msgs.msg' in stubs:
                stubs['sensor_msgs.msg'].CameraInfo = stubs['sensor_msgs.msg'].CompressedImage = object
                stubs['sensor_msgs.msg'].Image = object
            if 'visualization_msgs.msg' in stubs:
                stubs['visualization_msgs.msg'].Marker = Marker
                stubs['visualization_msgs.msg'].MarkerArray = Obj
        self.patch = mock.patch.dict(sys.modules, stubs)
        self.patch.start()
        try:
            import cv2  # noqa: F401
        except ImportError:
            self.skipTest('cv2 not installed')
        sys.modules.pop('osp_tb4.aruco_depth', None)
        from osp_tb4.aruco_depth import ArucoDepth
        self.ArucoDepth = ArucoDepth

    def tearDown(self):
        self.patch.stop()
        sys.modules.pop('osp_tb4.aruco_depth', None)

    def test_ray_size_and_depth_point(self):
        k = np.array([[1000., 0, 640.], [0, 1000., 360.], [0, 0, 1]])
        quad = np.array([[[630., 350.], [650., 350.], [650., 370.], [630., 370.]]])  # 20 px, centred
        t = types.SimpleNamespace(x=1., y=2., z=.2)
        q = types.SimpleNamespace(x=0., y=0., z=0., w=1.)
        m, px = self.ArucoDepth.hint_marker(quad, 993, k, t, q, 'stamp', 'gate')
        d = json.loads(m.text)
        self.assertAlmostEqual(px, 20.)
        np.testing.assert_allclose(d['ray_odom'], [0, 0, 1], atol=1e-9)
        self.assertIsNone(d['point_odom'])
        self.assertEqual((m.ns, m.id, m.header.frame_id), ('aruco_hint', 993, 'odom'))
        m, _ = self.ArucoDepth.hint_marker(quad, 993, k, t, q, 'stamp', 'gate', np.array([0., 0., 3.]))
        np.testing.assert_allclose(json.loads(m.text)['point_odom'], [1., 2., 3.2])
        m, _ = self.ArucoDepth.hint_marker(quad, 993, k, t, q, 'stamp', 'gate', np.array([0., 0., 12.]))
        self.assertIsNone(json.loads(m.text)['point_odom'])                  # invalid depth -> bearing only


if __name__ == '__main__':
    unittest.main()
