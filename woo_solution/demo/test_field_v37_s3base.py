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
            dispatch.side_effect = RuntimeError("no request")
            with self.assertRaises(RuntimeError):
                n.navigate(xy, 0., "approach")
            self.assertFalse(n._retraced)
            dispatch.side_effect = None
            n.navigate(xy, 0., "approach")
        self.assertEqual(n._retraced, {256})
        self.assertEqual([c.kwargs["state"] for c in n.event.call_args_list if c.args[0] == "p3_retrace"],
                         ["hit", "hit", "rejected_or_blocked", "hit", "sent"])
        for actual, baseline in zip(n.target_view(n.tracks[256]), demo.Autopilot.target_view(n, n.tracks[256])):
            np.testing.assert_equal(actual, baseline)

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


if __name__ == "__main__":
    unittest.main()
