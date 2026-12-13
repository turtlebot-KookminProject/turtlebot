"""S3 offline contracts. No ROS node, transport or simulator required."""
import ast
from collections import deque
import json
import math
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import numpy as np

import demo_autopilot as demo
from marker_pulls import PullLedger
from retrace import Trail
from test_field_v37_p37 import SWITCHES, node, track

HERE = Path(__file__).resolve().parent
K = np.array([[1018.552, 0., 640.], [0., 1018.552, 360.], [0., 0., 1.]])
# Event times from the L1 smoke (seconds after started). Geometry is synthetic.
PREEMPT = (("c34_rep1", 565, 105.333), ("c42_rep0", 485, 104.633),
           ("c45_rep2", 101, 36.600), ("c03_rep0", 178, 220.400))


def sample(z=.9, t=100., depth=8., x=6.5):
    tr = track()
    tr.update(points=[np.array([x, 6., z])] * 5, point_ranges=[depth] * 5,
              stamps=[t - .45 * i for i in reversed(range(5))], sizes=[.19])
    return tr


def scenario(mid=565, t=115.533, z=.9, depth=8., on=True):
    n = node(on)
    n.toohigh_near_only, n._l1_relaxed = on, set()
    n.t, n.started, n.limit = t, 0., 600.
    n.now = lambda: n.t
    n.trail = Trail()
    n.trail.add((1., 6.))
    n.trail.add((2., 6.))
    n.camera_k, n.camera_height_px, n.real_framing = K, 720, True
    n.travel_speed, n.nav_timeout_speed_mps = .306, .18
    n.marker_pull, n.pulls, n.too_high_skip, n._too_high_logged = True, PullLedger(), set(), set()
    n.map_msg, n.rec, n.perimeter_guard_hold = True, None, False
    n._priority_marker, n.action_kind, n.cancel_requested = None, "explore", False
    n.target_count, n.excluded_marker_id, n.observe_until = 3, -1, 0.
    n.tracks[mid] = sample(z, t, depth)
    n.scene = (np.zeros((140, 150), np.int8), .1, (0., 0., 0.))
    n.grid_info = lambda: n.scene
    n.robot = lambda: np.array([2., 6.])
    n._pose = lambda: (*n.robot(), 0.)
    n.event, n.cancel, n.navigate = Mock(), Mock(), Mock()
    n._publish_plan, n.step_timer, n.plan, n.sweep_queue = Mock(), None, {}, []
    return n


def pull(n, ids=None):
    return n._marker_pull(*n.grid_info(), n.robot(), ids=ids)


def relaxations(n):
    return [c.kwargs for c in n.event.call_args_list if c.args[0] == "v35a_toohigh_relaxed"]


class Arm(unittest.TestCase):
    def test_exact_v2_and_p37_delta(self):
        def read(tag):
            name = f"cand_hc_combo_v113_clean_rp40_{tag}"
            data = json.loads((HERE / "field_arms" / (name + ".json")).read_text())
            self.assertEqual(data.pop("arm"), name)
            return data
        base, p37, s3 = map(read, ("v2", "v37_P37", "v37_S3base"))
        self.assertEqual([len(x["overrides"]) for x in (base, p37, s3)], [273, 276, 277])
        for prior, additions in ((base, SWITCHES | {"toohigh_near_only"}), (p37, {"toohigh_near_only"})):
            prior["overrides"].update(dict.fromkeys(additions, True))
            self.assertEqual(s3, prior)
            for key in additions:
                self.assertIs(s3["overrides"][key], True)
        tree = ast.parse((HERE / "demo_autopilot.py").read_text())
        decls = [ast.literal_eval(x.args[1]) for x in ast.walk(tree) if isinstance(x, ast.Call)
                 and ast.unparse(x.func) == "self.declare_parameter" and x.args
                 and getattr(x.args[0], "value", None) == "toohigh_near_only"]
        self.assertEqual(len(decls), 1)
        self.assertIs(decls[0], False)


class DeadFar(unittest.TestCase):
    def test_invalid_pose_or_depth_defers_to_c(self):
        for bad in (math.nan, math.inf, -math.inf):
            for axis in (0, 1, None):
                for width in (.1, .5):
                    for depth in (None, 5.):
                        with self.subTest(bad=bad, axis=axis, width=width, depth=depth):
                            n = node()
                            n.event = Mock()
                            n.tracks[7] = track(1.)
                            for i, dx in enumerate((-width, 0., width, 0., 0.)):
                                cam = np.zeros(2)
                                meta = {} if depth is None else dict(depth_z_m=depth)
                                if i == 1:
                                    if axis is None:
                                        meta["depth_z_m"] = bad
                                    else:
                                        cam[axis] = bad
                                n.robot = lambda: cam
                                n._reseed_track(7, [5.+dx, 0., .4], 31.+i, text=json.dumps(meta))
                            self.assertEqual(n.track_reseeds, int(width == .1))

    def test_nonfinite_history_is_never_far(self):
        for bad in (math.nan, math.inf, -math.inf):
            self.assertFalse(node()._far_track(dict(point_ranges=[5., bad]), 3.))
            self.assertFalse(node()._far_track(dict(_range_min=bad), 3.))


class Retrace(unittest.TestCase):
    def setUp(self):
        n = self.n = node()
        n.tracks[256] = track()
        n._stale[256] = 3
        n.map_msg = True
        grid = np.zeros((100, 160), dtype=np.int16)
        grid[:, 100] = 65
        n.grid_info = lambda: (grid, .05, [-1., -2.5, 0.])
        n.event = Mock()

    def proposal(self):
        n = self.n
        p, normal, s, bearing = n.target_view(n.tracks[256])
        self.assertEqual(s, 1.3)
        return n.approach(*n.grid_info(), n.robot(), p[:2], normal, s, bearing)

    def test_preview_rejection_and_dispatch(self):
        n = self.n
        self.assertIsNotNone(self.proposal())
        n.blocked.blocks = lambda xy: True
        self.assertIsNone(self.proposal())
        n.blocked.blocks = lambda xy: False
        xy = self.proposal()
        self.assertIsNotNone(xy)
        self.assertFalse(n._retraced)
        n._inspection_id = 256
        n._reset_idle_evidence, n._strike_at, n.fast_escape = Mock(), None, False
        n._pose = lambda: (0., 0., 0.)
        n.perimeter_choice = n.surface_route = n.furniture_choice = n.furniture_goal = None
        n.face_coverage = n.face_views = n.transit_tree = False
        n.sweep_queue, n.plan, n._publish_plan = deque(), {}, Mock()
        with patch.object(demo.Autopilot, "navigate") as dispatch:
            n.navigate(xy.copy(), 0., "approach")  # unrelated goal at identical coordinates
            self.assertFalse(n._retraced)
            self.assertIsNone(n._retrace_goal)
            xy = self.proposal()
            dispatch.side_effect = RuntimeError("no request")
            with self.assertRaises(RuntimeError):
                n.navigate(xy, 0., "approach")
            self.assertFalse(n._retraced)
            self.assertIsNone(n._retrace_goal)
            dispatch.side_effect = None
            n.navigate(xy, 0., "approach")
            self.assertFalse(n._retraced)
            n.navigate(self.proposal(), 0., "approach")
        self.assertEqual(n._retraced, {256})
        self.assertEqual([c.kwargs["state"] for c in n.event.call_args_list if c.args[0] == "p3_retrace"],
                         ["hit", "hit", "rejected_or_blocked", "hit", "hit", "hit", "sent"])
        for actual, baseline in zip(n.target_view(n.tracks[256]), demo.Autopilot.target_view(n, n.tracks[256])):
            np.testing.assert_equal(actual, baseline)

    def test_wrong_id_normal_copy_and_failed_view_invalidate(self):
        n = self.n
        old = self.proposal()
        n._inspection_id = 99
        n.bumper_escape = NS(hits=True, allowed=lambda pt: [False])
        n.navigate(old, 0., "approach")
        self.assertIsNone(n._retrace_goal)
        p, normal, s, b = n.target_view(n.tracks[256])
        self.assertIsNotNone(n.approach(*n.grid_info(), n.robot(), p[:2], normal.copy(), s, b))
        self.assertIsNone(n._retrace_goal)
        self.proposal()
        with patch.object(demo.Autopilot, "target_view", side_effect=demo.TransformException("TF")):
            with self.assertRaises(demo.TransformException):
                n.target_view(n.tracks[256])
        self.assertIsNone(n._retrace_view)
        self.assertIsNone(n._retrace_goal)
        self.assertFalse(n._retraced)

    def test_bumper_rejects_before_request(self):
        n = self.n
        xy = self.proposal()
        n._inspection_id = 256
        n.bumper_escape = NS(hits=True, allowed=lambda pt: [False])
        n.navigate(xy, 0., "approach")
        self.assertFalse(n._retraced)
        self.assertIsNone(n._retrace_goal)
        n.event.assert_any_call("p3_retrace", id=256, state="rejected_or_blocked")

    def test_off_is_silent(self):
        n = self.n
        n.stale_far_retrace = False
        n.target_view(n.tracks[256])
        n.event.assert_not_called()


class NonPreempt(unittest.TestCase):
    def test_active_pending_and_reservation(self):
        for key, mid, t in PREEMPT:
            for state in ("goal", "pending", "reservation"):
                with self.subTest(key=key, state=state):
                    n = scenario(mid, t)
                    n.goal = object() if state == "goal" else None
                    n.pending = state == "pending"
                    n._priority_marker = (mid, t+6.) if state == "reservation" else None
                    self.assertIsNone(pull(n))
                    self.assertIsNone(pull(n, [mid]))
                    self.assertFalse(n._prioritize_marker())
                    self.assertIsNone(n._priority_marker)
                    n.cancel.assert_not_called()
                    n.navigate.assert_not_called()
                    self.assertFalse(relaxations(n))
                    if state != "reservation":
                        with self.assertRaises(demo.TransformException):
                            n.target_view(n.tracks[mid])
                        self.assertNotIn(mid, n.too_high_skip)
                        self.assertEqual([r["gate"] for r in relaxations(n)], ["skip"])

    def test_c34_rep2_idle(self):
        n = scenario(z=.737)
        self.assertIsNone(pull(n, [565]))
        self.assertEqual(pull(n)[0], 565)
        self.assertEqual(pull(n)[0], 565)
        self.assertEqual([(r["gate"], r["near_n"]) for r in relaxations(n)], [("pull", 0)])

    def test_normal_beats_relaxed_even_after_skip(self):
        n = scenario()
        n.tracks[950] = sample(.4)
        self.assertEqual(pull(n)[0], 950)
        self.assertFalse(relaxations(n))
        n.target_view(n.tracks[565])
        self.assertNotIn(565, n.too_high_skip)
        n.tracks[565] = sample(.4)
        self.assertIsNone(pull(n, [565]))
        self.assertEqual(pull(n)[0], 950)

    def test_deny_z_and_malformed(self):
        for mid, z, ranges in ([(i, .9, [6.] * 5) for i in (0, 341, 682, 1023)]
                              + [(565, z, [6.] * 5) for z in (-.71, 1.11)]
                              + [(565, .9, rs) for rs in ([6.], [math.inf]*5, [math.nan]*5, [0.]*5)]):
            with self.subTest(mid=mid, z=z, ranges=ranges):
                n = scenario(mid, z=z)
                n.tracks[mid]["point_ranges"] = ranges
                self.assertIsNone(pull(n))
                with self.assertRaises(demo.TransformException):
                    n.target_view(n.tracks[mid])
                self.assertIn(mid, n.too_high_skip)
                self.assertFalse(relaxations(n))

    def test_near_boundary(self):
        for count in (0, 2, 3, 5):
            n = scenario()
            n.tracks[565]["point_ranges"] = [3.] * count + [3.001] * (5-count)
            self.assertEqual(pull(n) is None, count >= 3)
            if count >= 3:
                with self.assertRaises(demo.TransformException):
                    n.target_view(n.tracks[565])
            else:
                n.target_view(n.tracks[565])
            self.assertEqual(565 in n.too_high_skip, count >= 3)

    def test_departure_late_window_and_logging(self):
        for state in ("off", "pre", "late", "log_error", "cross", "blocked"):
            with self.subTest(state=state):
                n = scenario(on=state != "off")
                if state == "pre":
                    n.trail = Trail()
                if state == "late":
                    n.t = 555.
                if state == "blocked":
                    n.blocked.blocks = lambda xy: True
                if state == "log_error":
                    n.event.side_effect = RuntimeError("log unavailable")
                if state == "cross":
                    n.t = 554.999
                    n.event.side_effect = lambda *a, **kw: setattr(n, "t", n.t + .014)
                self.assertIsNone(pull(n))
                if state not in ("cross", "log_error"):
                    self.assertFalse(relaxations(n))

    def test_detour_eta(self):
        n = scenario(t=554.9)
        n.tracks[565] = sample(.9, n.t, x=11.7)
        grid = np.zeros((400, 400), np.int8)
        grid[126:, 155:159] = 100
        n.scene = grid, .05, (0., 0., 0.)
        for p in n.tracks[565]["points"]:
            p[1] = 12.
        n.robot = lambda: np.array([3., 12.])
        self.assertIsNone(pull(n))
        self.assertFalse(relaxations(n))
        n.t = 190.
        choice = pull(n)
        self.assertEqual(choice[0], 565)
        eta = n._l1_pull_eta(*n.grid_info(), n.robot(), choice[1])
        self.assertGreater((eta-14.) * n.nav_timeout_speed_mps / n.travel_speed, 45.1)


def nav_scene(l1=True):
    """Exercise native reachability, approach and send, replacing only ROS endpoints."""
    n = scenario(42, t=100., z=.4)
    n.toohigh_near_only = l1
    del n.navigate
    n._reset_idle_evidence, n._strike_at, n.fast_escape = Mock(), None, False
    n.perimeter_choice = n.surface_route = n.furniture_choice = n.furniture_goal = None
    n.face_coverage = n.face_views = n.transit_tree = n.weave = False
    n.spin, n.nav, n.get_clock = Mock(), Mock(), Mock()
    n.nav.send_goal_async.side_effect = lambda goal: Mock()
    n.goal_xy = n.near_sector = n.pull_choice = None
    n.attempts, n.visited, n.observed = {}, [], []
    n.last_status, n.last_clock, n.finished = n.t, n.t - .1, False
    n.action_start, n.action_timeout = n.t, 45.
    n.approach_confirm_range_cap = True
    n.camera_width_px = 1280
    return n


class NativeInspection(unittest.TestCase):
    def stale_scene(self, l1):
        n = nav_scene(l1)
        tr = n.tracks[42] = sample(.4, 15., x=8.)
        tr.update(last_obs_robot_xy=n.robot(), attempt_count=1, quality_points=list(tr["points"]))
        n.attempts[42], n._stale[42] = 35., 3
        n.grid_info()[0][56:65, 50] = 100
        return n

    def test_wall_fallback_and_dispatch_attribution(self):
        for l1 in (False, True):
            for reject in ("blocked", "outside", "unreachable", None):
                with self.subTest(l1=l1, reject=reject):
                    n = self.stale_scene(l1)
                    if reject == "blocked":
                        n.blocked.blocks = lambda xy: xy[0] < 5.
                    if reject == "outside":
                        n._allowed = lambda xy: [xy[0] > 5.]
                    if reject == "unreachable":
                        original = demo.Autopilot.approach
                        def plan(node, grid, res, origin, robot, target, *a, **kw):
                            if target[0] < 6.:
                                return None
                            return original(node, grid, res, origin, robot, target, *a, **kw)
                    def send(goal):
                        self.assertFalse(n._retraced)
                        return Mock()
                    n.nav.send_goal_async.side_effect = send
                    if reject == "unreachable":
                        with patch.object(demo.Autopilot, "approach", plan):
                            demo.Autopilot.tick(n)
                    else:
                        demo.Autopilot.tick(n)
                    self.assertEqual(n.action_kind, "approach")
                    self.assertEqual(n.tracks[42]["attempt_count"], 2)
                    self.assertEqual(n._retraced, set() if reject else {42})
                    self.assertEqual(n.goal_xy[0] > 5., bool(reject))
                    self.assertIsNone(n._retrace_goal)
                    n.nav.send_goal_async.assert_called_once()
                    n.cancel.assert_not_called()

    def test_zone_changes_after_wall_selection(self):
        n = self.stale_scene(True)
        tr = n.tracks[42]
        target, direction, s, b = n.target_view(tr)
        self.assertAlmostEqual(target[0], 5.)
        n.blocked.blocks = lambda xy: xy[0] < 5.
        xy = n.approach(*n.grid_info(), n.robot(), target[:2], direction, s, b)
        self.assertGreater(xy[0], 5.)
        np.testing.assert_allclose(target, [8., 6., .4])
        self.assertIsNone(n._retrace_goal)
        self.assertFalse(n._retraced)

    def test_both_blocked_no_active_or_pending_cancel(self):
        for l1 in (False, True):
            for pending in (False, True):
                for raised in (False, True):
                    n = self.stale_scene(l1)
                    if raised:
                        mask = np.full_like(n.grid_info()[0], 100)
                        n.raised = NS(augment=Mock(return_value=mask))
                    else:
                        n.blocked.blocks = lambda xy: True
                    tr = n.tracks[42]
                    p, normal, s, b = n.target_view(tr)
                    self.assertIsNone(n.approach(*n.grid_info(), n.robot(), p[:2], normal, s, b))
                    n.goal, n.pending = (None, True) if pending else (Mock(), False)
                    demo.Autopilot.tick(n)
                    n.cancel.assert_not_called()
                    n.nav.send_goal_async.assert_not_called()
                    self.assertEqual(tr["attempt_count"], 1)
                    self.assertFalse(n._retraced)
                    if raised:
                        self.assertGreaterEqual(n.raised.augment.call_count, 3)

    def reseeded(self, mode, mid=687):
        n = nav_scene(mode == "S3")
        if mode == "P1":
            n.stale_far_retrace = n.pull_preempt_refund = False
        n.tracks.clear()
        tr = n.tracks[mid] = sample(.9, 100., x=5.)
        tr["points"], tr["point_ranges"], tr["stamps"] = (
            deque(tr[k], maxlen=60) for k in ("points", "point_ranges", "stamps"))
        tr["sizes"], tr["size_ranges"] = deque([.19], maxlen=30), deque([8.], maxlen=30)
        if n.toohigh_near_only:
            n.target_view(tr)
            self.assertIn((mid, "skip"), n._l1_relaxed)
        else:
            with self.assertRaises(demo.TransformException):
                n.target_view(tr)
        for i, dx in enumerate((-.5, 0., .5, 0., 0.)):
            n._reseed_track(mid, [8.+dx, 6., .9], 503.533+i, text='{"depth_z_m":6,"size_m":0.19}')
        self.assertEqual(n.track_reseeds, 1)
        self.assertEqual([len(tr[k]) for k in ("points", "point_ranges", "sizes")], [5, 0, 0])
        n.t = n.last_status = 507.550
        n.action_start = 491.633
        return n, tr

    def test_687_no_cancel_or_reservation_until_ready(self):
        for mode in ("P1", "P37", "S3"):
            for kind in ("explore", "coverage", "pull"):
                for pending in (False, True):
                    with self.subTest(mode=mode, kind=kind, pending=pending):
                        n, tr = self.reseeded(mode)
                        n.action_kind = "coverage" if kind == "pull" else kind
                        n.goal, n.pending = (None, True) if pending else (Mock(), False)
                        if kind == "pull":
                            n.pulls.dispatched(55, [4., 6.])
                        self.assertTrue(n._approach_candidate_state(687, tr, n.t, mutate=False)[0])
                        self.assertIsNone(pull(n))
                        self.assertIsNone(pull(n, [687]))
                        self.assertFalse(n._prioritize_marker())
                        demo.Autopilot.tick(n)
                        self.assertIsNone(n._priority_marker)
                        n.cancel.assert_not_called()
                        n.nav.send_goal_async.assert_not_called()

    def test_950_beats_reseeded_42(self):
        for mode in ("P1", "P37", "S3"):
            n, tr = self.reseeded(mode, 42)
            n.tracks[950] = sample(.4, 490., x=8.)
            self.assertEqual(pull(n)[0], 950)
            demo.Autopilot.tick(n)
            self.assertEqual(n._inspection_id, 950)
            self.assertEqual(tr["attempt_count"], 0)
            n.nav.send_goal_async.assert_called_once()

    def test_widened_without_previous_skip_and_ordinary_control(self):
        n = nav_scene(False)
        n.size_max = .25
        tr = n.tracks[42]
        tr.update(sizes=[], point_ranges=[])
        self.assertFalse(n._height_pending(42, tr))  # ordinary low C track
        tr["_p1_widened"] = True
        self.assertTrue(n._height_pending(42, tr))
        tr.update(sizes=[.19], point_ranges=[6.])
        self.assertFalse(n._height_pending(42, tr))  # one fresh, low pair
        tr["points"] = [np.array([8., 6., .9])] * 6
        self.assertTrue(n._height_pending(42, tr))
        tr["point_ranges"] = [6.] * 6
        for key in ("sizes", "point_ranges"):
            valid = tr[key][0]
            for bad in (0., -1., math.nan, math.inf, False, None):
                tr[key][0] = bad
                self.assertTrue(n._height_pending(42, tr))
            tr[key][0] = valid
        self.assertFalse(n._height_pending(42, tr))
        tr.update(sizes=[], point_ranges=[], _p1_widened=False)
        self.assertTrue(n._height_pending(42, tr))  # high even without P1 history

    def test_fresh_range_and_size_recovery(self):
        for mode in ("P1", "P37", "S3"):
            n, tr = self.reseeded(mode)
            for j in range(60):
                n.t = n.last_status = 508.+.1*j
                tr["points"].append(np.array([8., 6., .9]))
                tr["stamps"].append(n.t)
                tr["point_ranges"].append(6.)
                tr["sizes"].append(.19)
                tr["size_ranges"].append(6.)
                if j == 0:
                    n.goal = Mock()
                    demo.Autopilot.tick(n)
                    n.cancel.assert_not_called()
                    n.goal = None
                    if mode == "S3":
                        self.assertNotIn(687, n.too_high_skip)
            if mode == "S3":
                self.assertEqual(pull(n)[0], 687)
                n.target_view(tr)
            else:
                n.goal = Mock()
                demo.Autopilot.tick(n)
                n.cancel.assert_not_called()
                self.assertIn(687, n.too_high_skip)
                n.goal = None
            tr["points"] = [np.array([8., 6., .4])] * 60
            self.assertAlmostEqual(n.target_view(tr)[0][2], .4)

    def test_skipped_id_compact_reseed_inspects_immediately(self):
        for l1 in (False, True):
            for reacquire in (False, True):
                for mid, z, cycles in ((695, .628758, 1), (431, .640317, 1), (42, .4, 2)):
                    with self.subTest(l1=l1, reacquire=reacquire, mid=mid):
                        n = nav_scene(l1)
                        n.tracks.clear()
                        n.size_max, n.marker_reacquire, n.capture_ranges = .25, reacquire, {}
                        n.targeting = n.approach_endpoint = None
                        n.tf = Mock()
                        n.tf.lookup_transform.return_value.transform = NS(
                            translation=NS(x=0., y=0., z=0.), rotation=NS(x=0., y=0., z=0., w=1.))
                        n.tf_point = lambda p, source="odom", target="map": (
                            np.r_[n.robot(), 0.] if source == "base_link" else np.asarray(p))

                        def observe(x, height, start):
                            for i in range(5):
                                m = demo.Marker()
                                m.id, m.header.frame_id = mid, "odom"
                                m.header.stamp.sec, m.header.stamp.nanosec = start + i, 0
                                m.pose.position.x, m.pose.position.y, m.pose.position.z = x, 6., height
                                m.text = json.dumps(dict(size_m=.19, depth_z_m=x - 2.))
                                n.t = float(start + i)
                                n.observations(NS(markers=[m]))

                        observe(6., .9, 10)
                        tr = n.tracks[mid]
                        if l1:
                            n.target_view(tr)
                            self.assertIn((mid, "skip"), n._l1_relaxed)
                        else:
                            with self.assertRaises(demo.TransformException):
                                n.target_view(tr)
                            self.assertIn(mid, n.too_high_skip)
                        for i in range(cycles):
                            observe(8. + 2*i, z, 100 + 80*i)
                            self.assertEqual(n.track_reseeds, i + 1)
                            self.assertFalse(tr["_p1_widened"])
                            self.assertEqual([len(tr[k]) for k in ("points", "point_ranges", "sizes")],
                                             [5, int(reacquire), int(reacquire)])
                            self.assertLess(demo.framing_distance(z, n.size_max, K, 720), demo.MAX_STANDOFF)
                            self.assertIsNone(pull(n))
                            self.assertIsNone(pull(n, [mid]))
                            n.pending = True
                            with self.assertRaises(demo.TransformException):
                                n.target_view(tr)
                            n.pending = False
                            self.assertAlmostEqual(n.target_view(tr)[0][2], z)
                        n.last_status, n.last_clock = n.t, n.t - .1
                        demo.Autopilot.tick(n)
                        self.assertEqual((n.action_kind, n._inspection_id, tr["attempt_count"]), ("approach", mid, 1))
                        n.nav.send_goal_async.assert_called_once()
                        n.cancel.assert_not_called()


class Dispatch(unittest.TestCase):
    def test_speed_and_trail_validation(self):
        for key in ("travel_speed", "nav_timeout_speed_mps"):
            for bad in (math.nan, math.inf, -math.inf, 0., -.1, None, True, False, "0.2"):
                n = scenario()
                setattr(n, key, bad)
                self.assertIsNone(pull(n), (key, bad))
        for bad in (math.nan, math.inf, -math.inf):
            for axis in (0, 1):
                n = scenario()
                point = [2., 4.]
                point[axis] = bad
                n.trail.points.appendleft(tuple(point))
                self.assertIsNone(pull(n))
            n = scenario()
            n.trail.length = lambda: bad
            self.assertIsNone(pull(n))

    def test_eta_cutoff_and_real_event_order(self):
        for delta in (0., .01):
            n = nav_scene()
            del n.event
            n.tracks[42] = sample(.9, n.t, x=10.)
            n.nav_timeout_speed_mps = .1
            with patch.object(demo.Autopilot, "event") as events:
                n.pull_choice = pull(n)
                xy, eta = n._l1_proposal
                self.assertGreater(eta, 45.)
                n.t = n.limit - eta - .001
                n.visited.append(xy)
                n._publish_plan.side_effect = lambda: setattr(n, "t", n.t + delta)
                n.navigate(xy, 0., "explore")
            sent = [c.args[0] for c in events.call_args_list if c.args[0] in ("marker_pull", "navigate")]
            self.assertEqual(sent, [] if delta else ["marker_pull", "navigate"])
            self.assertEqual(n.nav.send_goal_async.call_count, int(not delta))
            self.assertEqual(n.pulls.count, {} if delta else {42: 1})
            self.assertEqual(n._stale, {} if delta else {42: 1})

    def test_recheck_before_and_after_publish_and_after_planning(self):
        for stage in ("before", "publish", "planning", "reserve", "pending", "active", "valid"):
            with self.subTest(stage=stage):
                n = nav_scene()
                n.tracks[42] = sample(.9, n.t, x=5.)
                n.t = 554.999
                n.pull_choice = pull(n)
                xy = n.pull_choice[1]
                n.visited.append(xy)
                n.plan = {"goal": {"kind": "explore"}}
                def change():
                    if stage == "publish":
                        n.t += .01
                    if stage == "reserve":
                        n._priority_marker = (55, 560.)
                    if stage == "pending":
                        n.pending = True
                    if stage == "active":
                        n.goal = Mock()
                n._publish_plan.side_effect = change
                if stage == "before":
                    n.t += .01
                if stage == "planning":
                    def advance_clock():
                        n.t += .01
                        return Mock()
                    n.get_clock.side_effect = advance_clock
                n.navigate(xy, 0., "explore")
                if stage == "valid":
                    n.nav.send_goal_async.assert_called_once()
                    self.assertEqual(n.pulls.count, {42: 1})
                else:
                    n.nav.send_goal_async.assert_not_called()
                    self.assertEqual(vars(n.pulls), vars(PullLedger()))
                    self.assertFalse(n.visited)
                    self.assertEqual(n.plan, {"goal": {"kind": "explore"}})
                    self.assertIsNone(n.pull_choice)
                    self.assertIsNone(getattr(n, "_l1_dispatch", None))

    def test_withdrawn_pull_restores_dispatch_and_idle_recovery(self):
        for stage in ("publish", "path", "action_start", "wrapped"):
            for slow in (False, True):
                with self.subTest(stage=stage, slow=slow):
                    n = nav_scene()
                    n.tracks[42] = sample(.9, n.t, x=10. if slow else 5.)
                    if slow:
                        n.nav_timeout_speed_mps = .1
                    n.pull_choice = pull(n)
                    xy, eta = n._l1_proposal
                    self.assertEqual(eta > 45., slow)
                    cutoff = n.limit - max(45., eta)
                    n.t = cutoff - .001
                    n.last_nav, n.idle_sec, n.idle_max, n.idle_escapes = cutoff - 10., 10., 2, 0
                    n._idle_pairs = deque([(cutoff - 3., n._pose())], maxlen=3)
                    n._idle_zero_scan_at = cutoff - 1.
                    n._idle_evidence_live = Mock(return_value=True)
                    n._publish_blocked, n.blocked.zones = Mock(), []
                    n.visited = [(1., 2.), xy]
                    n.goal_xy, n.goal_start_xy = (9., 8.), (3., 6.)
                    n._goal_seq, n._active_goal_handle, n._active_res_future = 7, Mock(), Mock()
                    n._req_future, n._req_kind, n._req_wall = Mock(), "explore", 20.
                    n._approach_hypothesis, n._approach_goal_xy = (17, 1, None), (17, 1, [1., 2.])
                    n._approach_confirm_cancelled_req = Mock()
                    prior = {"goal": {"kind": "explore"}, "waypoints": [(9., 8., .1)]}
                    plan = n.plan = prior.copy()
                    fields = ("goal", "pending", "action_kind", "action_start", "action_timeout", "cancel_requested",
                              "_goal_seq", "_active_goal_handle", "_active_res_future", "_req_future", "_req_kind",
                              "_req_wall", "goal_xy", "goal_start_xy", "last_nav", "_idle_zero_scan_at",
                              "_approach_hypothesis", "_approach_goal_xy", "_approach_confirm_cancelled_req")
                    saved = {key: getattr(n, key) for key in fields}
                    published, delays = [], []

                    def delay(at):
                        if stage == at and not delays:
                            delays.append(at)
                            n.t += .010

                    def publish():
                        published.append(n.plan.copy())
                        delay("publish")

                    def now():
                        if n.pending:
                            delay("action_start")
                        return n.t

                    def reset():
                        demo.DemoAutopilot._reset_idle_evidence(n)
                        if n.pending:
                            delay("wrapped")

                    original = demo.v13.geodesic_field

                    def path(*args, **kwargs):
                        result = original(*args, **kwargs)
                        delay("path")
                        return result

                    n.now, n._reset_idle_evidence, n._publish_plan = now, reset, publish
                    endpoint = n.nav.send_goal_async
                    n._wrap_send(n.nav)
                    with patch.object(demo.v13, "geodesic_field", path):
                        n.navigate(xy, 0., "explore")
                    self.assertEqual(delays, [stage])
                    endpoint.assert_not_called()
                    n.cancel.assert_not_called()
                    saved["_active_goal_handle"].cancel_goal_async.assert_not_called()
                    self.assertEqual(vars(n.pulls), vars(PullLedger()))
                    self.assertEqual({key: getattr(n, key) for key in fields}, saved)
                    self.assertEqual(list(n._idle_pairs), [(cutoff - 3., n._pose())])
                    self.assertEqual(n.visited, [(1., 2.)])
                    self.assertIs(n.plan, plan)
                    self.assertEqual(n.plan, prior)
                    self.assertEqual(len(published), 2)
                    self.assertEqual(published[0]["goal"]["kind"], "marker_priority")
                    self.assertEqual(published[1], prior)
                    self.assertIsNone(n._l1_dispatch)
                    n._watch_idle(n._pose(), n.t)
                    self.assertEqual(n.idle_escapes, 1)

    def test_client_and_callback_timeouts_propagate_without_losing_a_real_request(self):
        for sent in (False, True):
            with self.subTest(sent=sent):
                n = nav_scene()
                n.tracks[42] = sample(.9, n.t, x=5.)
                n.pull_choice = pull(n)
                xy = n.pull_choice[1]
                n.visited.append(xy)
                n._goal_seq, n._req_future = 7, None
                endpoint = n.nav.send_goal_async
                request = Mock()
                if sent:
                    request.add_done_callback.side_effect = TimeoutError("callback")
                    endpoint.side_effect = lambda goal: request
                else:
                    endpoint.side_effect = TimeoutError("client")
                n._wrap_send(n.nav)
                with self.assertRaisesRegex(TimeoutError, "callback" if sent else "client"):
                    n.navigate(xy, 0., "explore")
                endpoint.assert_called_once()
                self.assertIsNone(n._l1_dispatch)
                self.assertIs(n._req_future, request if sent else None)
                self.assertEqual((n.pending, n._goal_seq, len(n.visited)), (sent, 7 + sent, int(sent)))
                self.assertEqual(n.pulls.count, {42: 1} if sent else {})

    def test_bounded_visits_and_next_frontier_after_l1_withdrawal(self):
        def scene(length, two, enabled):
            n = nav_scene(enabled)
            for switch in SWITCHES:
                setattr(n, switch, enabled)
            n.tracks[42] = sample(.9, n.t, x=5.)
            n.t, n.attempts = 554.999, {17: 35.}
            n.perimeter = n.batch = n.furniture_ends = None
            n.blocked.zones, n._restricting = [], lambda: False
            n.visibility, n.local_radius, n.frontier_streak, n.scan_policy = NS(), 0., 0, "none"
            grid = n.grid_info()[0]
            if two:
                grid[18:20, 18:22] = grid[15:20, 102:107] = -1
                first = np.array([2., 2.05])
            else:
                grid[:15, :] = -1
                first = np.array([2.05, 1.55])
            points = [first] + [np.array([5. + i % 9, 3. + i // 9]) for i in range(length - 1)]
            n.visited = deque(points, maxlen=35)
            endpoint = n.nav.send_goal_async
            n._wrap_send(n.nav)
            return n, endpoint

        def choose(n):
            xy = n._frontier_then_local(*n.grid_info(), n.robot(), n.visited)[0]
            n.visited.append(xy)  # v13 appends before navigate, evicting the oldest if full.
            return xy

        def explore(n, endpoint):
            n.t = 555.099
            n.navigate(choose(n), 0., "explore")
            endpoint.assert_called_once()
            self.assertEqual(n.action_kind, "explore")
            pos = endpoint.call_args.args[0].pose.pose.position
            return pos.x, pos.y

        def trial(stage, length, two, control):
            n, endpoint = scene(length, two, True)
            queue, original = n.visited, list(n.visited)
            xy = choose(n)
            self.assertIs(xy, n._l1_proposal[0])
            fired = []

            def advance(at):
                if at == stage and not fired:
                    fired.append(at)
                    n.t = 555.009
                return n.t

            field = demo.v13.geodesic_field

            def path(*args, **kwargs):
                result = field(*args, **kwargs)
                advance("path")
                return result

            n._publish_plan.side_effect = lambda: advance("publish")
            n.now = lambda: advance("action_start") if n.pending else n.t
            n._reset_idle_evidence.side_effect = lambda: n.pending and advance("wrapper")
            with patch.object(demo.v13, "geodesic_field", path):
                n.navigate(xy, 0., "explore")
            self.assertIs(n.visited, queue)
            self.assertIsNone(n._l1_dispatch)
            self.assertIsNone(getattr(n, "_l1_eviction", None))
            if stage == "sent":
                endpoint.assert_called_once()
                self.assertEqual(n.pulls.active[0], 42)
                self.assertEqual(list(map(id, queue)), list(map(id, original[-34:] + [xy])))
                n._abandoned, n.perimeter_goal, n.perimeter_scan, n.goals_rejected = set(), None, False, 0
                req = n._req_future
                req.result.return_value.accepted = False
                req.add_done_callback.call_args.args[0](req)
                self.assertEqual((n.pending, n.goals_rejected, n.pulls.active), (False, 1, None))
                self.assertEqual(n.pulls.count, {42: 1})
                self.assertEqual(list(map(id, queue)), list(map(id, original[-34:])))
                return
            self.assertEqual(fired, [stage])
            endpoint.assert_not_called()
            self.assertFalse(n.pending)
            self.assertEqual(vars(n.pulls), vars(PullLedger()))
            self.assertEqual((n.attempts, n.tracks[42]["attempt_count"]), ({17: 35.}, 0))
            self.assertEqual(len(queue), length)
            self.assertEqual(list(map(id, queue)), list(map(id, original)))
            self.assertEqual(explore(n, endpoint), control)

        for length in (34, 35):
            for two, target in ((False, (1.45, 1.55)), (True, (10.05, 2.15))):
                control = explore(*scene(length, two, False))
                self.assertEqual(tuple(round(v, 2) for v in control), target)
                for stage in ("publish", "path", "action_start", "wrapper", "sent"):
                    with self.subTest(length=length, two=two, stage=stage):
                        trial(stage, length, two, control)

    def test_restore_publish_preserves_primary_error_and_single_faults(self):
        for primary, restore in ((TimeoutError("client"), RuntimeError("display")),
                                 (ValueError("client"), RuntimeError("display")),
                                 (TimeoutError("client"), None), (None, RuntimeError("display")), (None, None)):
            with self.subTest(primary=primary, restore=restore):
                n = nav_scene()
                n.tracks[42] = sample(.9, n.t, x=5.)
                n.pull_choice = pull(n)
                xy = n.pull_choice[1]
                n.visited = deque([(1., 2.), xy], maxlen=35)
                n._goal_seq, n._req_future, n._active_goal_handle = 7, Mock(), Mock()
                n.last_nav, n._idle_zero_scan_at, n._idle_pairs = 545., 554., deque([(552., n._pose())])
                n.plan, n.get_logger = {"goal": {"kind": "explore"}}, Mock()
                prior = n.plan.copy()
                fields = ("pending", "action_kind", "action_start", "action_timeout", "cancel_requested",
                          "_goal_seq", "_req_future", "_active_goal_handle", "goal_xy", "last_nav", "_idle_zero_scan_at")
                saved = {key: getattr(n, key) for key in fields}
                n._publish_plan.side_effect = [None, restore]
                endpoint = n.nav.send_goal_async
                if primary is not None:
                    endpoint.side_effect = primary
                else:
                    # Expiry in the wrapper is consumed even if restoration itself fails.
                    n.now = lambda: 555.009 if n.pending else n.t
                del n._reset_idle_evidence
                n._wrap_send(n.nav)
                expected = primary or restore
                if expected is None:
                    n.navigate(xy, 0., "explore")
                else:
                    with self.assertRaises(type(expected)) as error:
                        n.navigate(xy, 0., "explore")
                    self.assertIs(error.exception, expected)
                self.assertEqual(endpoint.call_count, int(primary is not None))
                self.assertEqual(n._publish_plan.call_count, 2)
                self.assertEqual(n.get_logger.return_value.warning.call_count, int(bool(primary and restore)))
                self.assertEqual({key: getattr(n, key) for key in fields}, saved)
                self.assertEqual(n.plan, prior)
                self.assertEqual(list(n.visited), [(1., 2.)])
                self.assertEqual(list(n._idle_pairs), [(552., n._pose())])
                self.assertEqual(vars(n.pulls), vars(PullLedger()))
                self.assertIsNone(n._l1_dispatch)
                self.assertIsNone(n.pull_choice)

    def test_wrapped_normal_pull_still_sends_after_cutoff(self):
        n = nav_scene()
        n.t = 554.999
        n.pull_choice = pull(n)
        xy = n.pull_choice[1]
        n.visited.append(xy)
        endpoint = n.nav.send_goal_async
        n._wrap_send(n.nav)

        def reset():
            if n.pending:
                n.t += .010

        n._reset_idle_evidence = reset
        n.navigate(xy, 0., "explore")
        self.assertAlmostEqual(n.t, 555.009)
        endpoint.assert_called_once()
        self.assertTrue(n.pending)
        self.assertEqual(n.pulls.count, {42: 1})


if __name__ == "__main__":
    unittest.main()
