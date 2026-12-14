"""Offline P37 contract tests. Set P37_C_RUNS to c_taxonomy/data/runs for the recorded-data tests."""
import ast
import json
import math
import os
from collections import Counter, defaultdict, deque
from pathlib import Path
import subprocess
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import numpy as np

import demo_autopilot as demo
from demo_autopilot import Autopilot, DemoAutopilot, first_occupied_along, reseed_views
from marker_pulls import PullLedger
import test_field_stops

HERE = Path(__file__).resolve().parent
C = "91b40cfafeba9281160ceacc03288de94a45d55a"
DEFAULTS = dict(track_dead_far_reseed=False, track_dead_far_s=30., track_far_m=3., track_range_k=.025,
                pull_preempt_refund=False, pull_preempt_s=5., pull_preempt_m=.5,
                stale_far_retrace=False, stale_far_attempts=3, stale_far_standoff_m=1.3)
SWITCHES = {k for k, v in DEFAULTS.items() if v is False}
RUNS = os.environ.get("P37_C_RUNS")


def node(on=True):
    n = DemoAutopilot.__new__(DemoAutopilot)
    for k, v in DEFAULTS.items():
        setattr(n, k, on if k in SWITCHES else v)
    n._stale, n._retraced = {}, set()
    n.tracks, n.track_alt, n.track_reseeds = {}, {}, 0
    n.robot = lambda: np.zeros(2)
    n.track_reseed, n.marker_reacquire = True, False
    n.map_msg = n.goal = n.raised = None
    n.real_framing = n.size_agnostic = n.pending = False
    n.camera_k = None
    n.approach_cache, n.map_version, n._approach_cache_version = {}, 1, 1
    n.adaptive, n.approach_goal_clearance = True, .34
    n._allowed = lambda xy: [True]
    n.blocked = NS(blocks=lambda xy: False)
    n.now = lambda: 100.
    n.measured = lambda key, f: f()
    return n


def track(x=5., depth=5., stamp=0.):
    return dict(points=deque([np.array([x, 0., .4])], maxlen=60), stamps=deque([stamp], maxlen=60),
                point_ranges=deque([depth], maxlen=60), normals=deque(), sizes=deque(),
                quality_stamps=deque(), quality_points=deque(), quality_ranges=deque(),
                confirmed=False, attempt_count=0, last_obs_robot_xy=np.zeros(2))


def disabled(test):
    if isinstance(test, ast.BoolOp):
        return (any if isinstance(test.op, ast.And) else all)(map(disabled, test.values))
    return ast.unparse(test) in ({"far is not None"} | {"self." + k for k in SWITCHES | {"toohigh_near_only"}}
                                 | {f"getattr(self, '{k}', False)" for k in SWITCHES | {"toohigh_near_only"}})


class Off(ast.NodeTransformer):
    """Only erase proven unreachable branches, the P37 and L1 declarations and their unreferenced helpers."""
    def visit_If(self, n):
        if disabled(n.test):
            return [self.visit(child) for child in n.orelse]
        return self.generic_visit(n)

    def visit_FunctionDef(self, n):
        if n.name in ("_far_track", "first_occupied_along", "_retrace_result", "_l1_idle", "_l1_live", "_l1_evidence",
                      "_l1_relax", "_l1_pull_eta", "_retrace_target", "_retrace_approach", "_height_pending"):
            return None
        option = {"finished": ("preempted", False), "_reseed_track": ("text", None),
                  "_marker_pull": ("_l1_retry", None), "reseed_views": ("far", None)}.get(n.name)
        if option:
            assert n.args.kwonlyargs[-1].arg == option[0]
            assert ast.literal_eval(n.args.kw_defaults[-1]) is option[1]
            n.args.kwonlyargs.pop()
            n.args.kw_defaults.pop()
        return self.generic_visit(n)

    def visit_Assign(self, n):
        if ast.unparse(n.targets[0]) in {"self." + k for k in (*DEFAULTS, "toohigh_near_only")}:
            return None
        return self.generic_visit(n)

    def visit_BoolOp(self, n):
        if ast.unparse(n) == "instant or (preempted and status == 5)":
            return n.values[0]
        return self.generic_visit(n)


class Equivalence(unittest.TestCase):
    def test_whole_files_off(self):
        if subprocess.run(["git", "cat-file", "-e", C], cwd=HERE, capture_output=True).returncode:
            self.skipTest("baseline git object unavailable")
        from test_teardown_auto import AutoStopOff
        from v45_off import S3, V45Off

        for f in ("demo_autopilot.py", "marker_pulls.py", "tiered_seen.py", "nflb_sweep.py", "make_params.py"):
            tree = AutoStopOff().visit(V45Off().visit(ast.parse((HERE / f).read_text())))
            for rev in (S3, C):
                if rev == C and f in ("demo_autopilot.py", "marker_pulls.py"):
                    tree = Off().visit(tree)
                base = subprocess.check_output(["git", "show", f"{rev}:woo_solution/demo/{f}"], cwd=HERE)
                self.assertEqual(ast.dump(ast.parse(base)), ast.dump(tree), (f, rev))

    def test_declarations_and_arm(self):
        tree = ast.parse((HERE / "demo_autopilot.py").read_text())
        body = [s for s in ast.walk(tree) if isinstance(s, ast.Assign)
                and ast.unparse(s.targets[0]) in {"self." + k for k in DEFAULTS}]
        self.assertEqual(len(body), len(DEFAULTS))
        path = HERE / "field_arms"
        arm = json.loads((path / "cand_hc_combo_v113_clean_rp40_v37_P37.json").read_text())
        base = json.loads((path / "cand_hc_combo_v113_clean_rp40_v2.json").read_text())
        base["arm"] = "cand_hc_combo_v113_clean_rp40_v37_P37"
        base["overrides"].update(dict.fromkeys(SWITCHES, True))
        self.assertEqual(arm, base)
        for params in ({}, arm["overrides"]):
            n = NS(declare_parameter=lambda k, v: NS(value=params.get(k, v)))
            exec(compile(ast.Module(body=body, type_ignores=[]), "declarations", "exec"), {"self": n})
            for k, v in DEFAULTS.items():
                self.assertEqual(getattr(n, k), params.get(k, v))
                self.assertIs(type(getattr(n, k)), type(v))

    @unittest.skipUnless(RUNS, "set P37_C_RUNS to use the local C logs")
    def test_recorded_c_off(self):
        ids = events = runs = 0
        for p in sorted(Path(RUNS).glob("*/*_rep*_C/out/*")):
            runs += 1
            with (p / "events.jsonl").open() as f:
                ev = [json.loads(s) for s in f]
            conf = {e["id"]: e["time"] for e in ev if e["event"] == "target_confirmed"}
            actual = Counter(e["id"] for e in ev if e["event"] == "track_reseeded")
            targets = {m["id"] for m in json.loads((p / "world.json").read_text())["targets"]}
            by_id = defaultdict(list)
            with (p / "sim_aruco_observations.jsonl").open() as f:
                for o in map(json.loads, f):
                    if o["t"] <= conf.get(o["id"], math.inf):
                        by_id[o["id"]].append(o)
            for mid, seq in by_id.items():
                points, alt = deque(maxlen=60), deque(maxlen=5)
                count = 0
                last = -math.inf
                for o in sorted(seq, key=lambda v: v["t"]):
                    t, xyz = o["t"], np.array(o["xyz"])
                    if reseed_views(points, alt, xyz, t, far=None):
                        count += 1
                        points.clear()
                        points.extend(v for _, v in alt)
                        alt.clear()
                        last = t
                    elif not alt and t > last:
                        points.append(xyz)
                        last = t
                self.assertEqual(count, actual[mid], (p, mid))
                if mid in targets:
                    ids += 1
                    events += count
        self.assertEqual((runs, ids, events), (180, 509, 359))

    @unittest.skipUnless(RUNS, "set P37_C_RUNS to use the local C logs")
    def test_c01r0_264_and_c23r0_256(self):
        import gzip
        for key, mid in [("c01_rep0", 264), ("c23_rep0", 256)]:
            p, = Path(RUNS).glob(f"*/*_{key}_C/out/*")
            x, y, yaw = json.loads((p / "world.json").read_text())["start"]
            with (open(p / "trajectory.csv") if (p / "trajectory.csv").exists()
                  else gzip.open(p / "trajectory.csv.gz", "rt")) as f:
                trajectory = np.loadtxt(f, delimiter=",", skiprows=1)
            seq = [o for o in map(json.loads, (p / "sim_aruco_observations.jsonl").read_text().splitlines())
                   if o["id"] == mid]
            for on in (False, True):
                n = node(on)
                n.started, n.finished, n.excluded_marker_id = 0., False, -1
                n.tf = Mock()
                n.tf.lookup_transform.return_value.transform = NS(
                    translation=NS(x=0., y=0., z=0.), rotation=NS(x=0., y=0., z=0., w=1.))
                n.tf_point = lambda pt, source="odom", target="map": (
                    np.r_[cam, 0.] if source == "base_link" else np.asarray(pt))
                n._confirm_track = Mock()
                for o in seq:
                    _, a, b, *_ = trajectory[np.searchsorted(trajectory[:, 0], o["t"])]
                    c, s = math.cos(yaw), math.sin(yaw)
                    cam = np.array([c*(a-x)+s*(b-y), -s*(a-x)+c*(b-y)])
                    n.robot = lambda: cam
                    m = demo.Marker()
                    m.id, m.header.frame_id = mid, "odom"
                    m.header.stamp.sec, m.header.stamp.nanosec = divmod(round(o["t"]*1e9), 10**9)
                    m.pose.position.x, m.pose.position.y, m.pose.position.z = o["xyz"]
                    m.text = json.dumps(dict(depth_z_m=o["z"], minimum_edge_px=o["edge"],
                                             size_m=o["size"], quiet_zone_passed=o["quiet"]))
                    with patch.object(Autopilot, "event"):
                        n.observations(NS(markers=[m]))
                    tr = n.tracks[mid]
                    if on and mid == 264 and abs(o["t"] - 470.495857871) < 1e-6:
                        self.assertEqual(len(set(tr["stamps"])), 5)
                        self.assertGreaterEqual(tr["stamps"][-1] - tr["stamps"][0], .4)
                        self.assertFalse(tr["quality_stamps"])
                n._confirm_track.assert_not_called()
                if mid == 264:
                    self.assertEqual(n.track_reseeds, int(on))
                    self.assertEqual(len(tr["quality_stamps"]), 3 if on else 0)
                elif on:
                    with patch.object(Autopilot, "event"):
                        for kind in ("marker_pull", "inspection", "inspection"):
                            n.event(kind, id=mid)
                    self.assertEqual(n._stale[mid], 3)
                    grid = np.zeros((240, 180), dtype=np.int16)
                    grid[:, 112] = 100
                    n.map_msg = True
                    n.grid_info = lambda: (grid, .05, [0., 0., 0.])
                    original = n.point_estimate(tr)
                    with patch.object(Autopilot, "event"):
                        p3, normal, standoff, bearing = n.target_view(tr)
                    self.assertFalse(n._retraced)
                    self.assertEqual(p3[2], original[2])
                    self.assertLess(p3[0], original[0])
                    xy = n.approach(*n.grid_info(), cam, p3[:2], normal, standoff, bearing)
                    self.assertIsNotNone(xy)
                    self.assertGreater(np.dot(xy - p3[:2], normal[:2]), 0.)
                    with patch.object(Autopilot, "event"):
                        n.observations(NS(markers=[m]))  # duplicate timestamp cannot reset
                        self.assertEqual(n._stale[mid], 3)
                        m.header.stamp.sec += 1
                        n.observations(NS(markers=[m]))
                        self.assertEqual(n._stale[mid], 0)


class DeadFar(unittest.TestCase):
    def feed(self, *, age=30., z=5., history=3., cross=0., width=.6, on=True, confirmed=False):
        n = node(on)
        tr = n.tracks[7] = track(1., history)
        tr["confirmed"] = confirmed
        with patch.object(Autopilot, "event"):
            for i, offset in enumerate((-width, 0., width, 0., 0.)):
                n._reseed_track(7, [5.+offset, cross if i == 0 else 0., .4],
                                age-4+i, text=json.dumps({"depth_z_m": z}))
        return n

    def test_along_cross_boundary_and_far_only(self):
        self.assertEqual(self.feed().track_reseeds, 1)
        self.assertEqual(self.feed(z=3., width=.5).track_reseeds, 1)
        for options in [dict(age=29.999), dict(z=2.999), dict(history=2.999), dict(cross=.301),
                        dict(width=.926), dict(on=False), dict(confirmed=True)]:
            self.assertEqual(self.feed(**options).track_reseeds, 0, options)
        self.assertEqual(self.feed(age=1., width=.1).track_reseeds, 1)  # isotropic C path
        self.assertNotIn("_alt_samples", self.feed(on=False).tracks[7])

    def test_history_window_duplicates_and_clear(self):
        n = node()
        tr = n.tracks[7] = track(1.)
        tr["_range_min"] = 1.  # a near accepted view older than the 60 retained ones
        for t in [1., 2., 2., 1., 5., 30., 31., 32., 33., 34.]:
            n.robot = lambda: np.array([t, 0.])
            n._reseed_track(7, [5.+t % 2, 0., .4], t, text='{"depth_z_m": 5}')
            self.assertEqual([a for a, _ in n.track_alt[7]], [c[0] for c, _ in tr["_alt_samples"]])
        self.assertEqual(n.track_reseeds, 0)
        n._reseed_track(7, [1., 0., .4], 35.)
        self.assertFalse(n.track_alt[7] or tr["_alt_samples"])
        tr = self.feed().tracks[7]
        self.assertFalse(tr["_alt_samples"] or tr["point_ranges"] or tr["quality_stamps"])
        self.assertEqual(tr["_range_min"], 5.)

    @patch.object(Autopilot, "event", lambda *a, **kw: None)
    def test_switch_independence_and_far_only_seed(self):
        for p1, p3 in ((False, True), (True, False), (False, False)):
            n = node()
            n.track_dead_far_reseed, n.stale_far_retrace = p1, p3
            tr = n.tracks[7] = track(1.)
            for i in range(5):
                n._reseed_track(7, [5.+i % 2, 0., .4], 30.+i, text='{"depth_z_m": 7}')
            self.assertEqual(n.track_reseeds, int(p1))
            self.assertEqual("_alt_samples" in tr, p1)
            self.assertEqual("_alt_depths" in tr, p3 and not p1)
            if not p1:
                for i in range(5):
                    n._reseed_track(7, [5., 0., .4], 50.+i, text='{"depth_z_m": 2}')
                self.assertEqual(n.track_reseeds, 1)
                self.assertFalse(n._far_track(tr, 3.))

    def test_missing_pose_abstains(self):
        n = node()
        n.tracks[7] = track(1.)
        n.robot = Mock(side_effect=demo.TransformException("missing TF"))
        for i in range(5):
            self.assertFalse(n._reseed_track(7, [5.+i % 2, 0., .4], 30.+i))


class Refund(unittest.TestCase):
    def test_callback_boundaries_and_log(self):
        for status, elapsed, dist, on, expected in [
                (5, 2.9, .1, True, True), (5, 0., 0., True, True), (5, 5., .1, True, False),
                (5, 6., .1, True, False), (5, 2., .5, True, False), (5, 2., .6, True, False),
                (5, 2., None, True, False), (5, -1., .1, True, False), (4, 2., 0., True, False),
                (5, 2.9, .1, False, False)]:
            fs = test_field_stops.FieldStops()
            fs.setUp()
            n = fs.node
            n.pull_preempt_refund, n.pull_preempt_s, n.pull_preempt_m = on, 5., .5
            n.action_start = 100.-elapsed
            n.goal_start_xy = (1.+dist, 1.) if dist is not None else None
            n.pulls.dispatched(7, (1., 1.))
            fs.result("coverage", status)
            self.assertEqual(n.pulls.count[7], 0 if expected else 1)
            logs = [c.kwargs for c in n.event.call_args_list if c.args[0] == "marker_pull_result"]
            self.assertEqual(logs, [dict(outcome="refunded", status=5, instant=False, robot_offline=False)]
                             if expected else [])

    def test_shared_refund_cap_and_arrival(self):
        pulls = PullLedger()
        for status, instant in [(6, True), (5, False), (5, False), (5, False), (4, False)]:
            pulls.dispatched(7, (1., 2.))
            pulls.finished(status, instant, arrived_at=10., preempted=True)
        self.assertEqual(pulls.refunds, {7: 3})
        self.assertEqual(pulls.arrivals[7], ((1., 2.), 10.))
        self.assertFalse(pulls.can_pull(7))


class Retrace(unittest.TestCase):
    def setUp(self):
        n = self.n = node()
        n.event = Mock()
        self.tr = n.tracks[256] = track()
        n._stale[256] = 3
        self.grid = np.zeros((100, 160), dtype=np.int16)
        self.grid[:, 100] = 65
        n.map_msg = object()
        n.grid_info = lambda: (self.grid, .05, [-1., -2.5, 0.])

    def test_ray_rotated_unknown_and_bounds(self):
        g = np.zeros((100, 100), dtype=int)
        g[20, 32] = 65
        g[20, 30] = 64
        def hit(d=5.):
            return first_occupied_along(g, .1, [0., 0., math.pi/2], [-2., 1.], [0., 1.], .5, d)
        self.assertAlmostEqual(hit(), 2.2)
        self.assertIsNone(hit(10.))
        g[20, 29] = -1
        self.assertIsNone(hit())
        self.assertIsNone(first_occupied_along(None, .1, None, [0., 0.], [1., 0.], .5, 3.))

    def test_c_fallback_and_once_only(self):
        n, tr = self.n, self.tr
        def unchanged():
            old = Autopilot.target_view(n, tr)
            actual = n.target_view(tr)
            for a, b in zip(old, actual):
                np.testing.assert_equal(a, b)
        n._stale[256] = 2
        unchanged()
        n._stale[256] = 3
        tr["point_ranges"].append(2.)
        unchanged()
        tr["point_ranges"].pop()
        tr.pop("last_obs_robot_xy")
        unchanged()
        tr["last_obs_robot_xy"] = np.array([5., 0.])
        unchanged()
        tr["last_obs_robot_xy"] = np.zeros(2)
        n.map_msg = None
        unchanged()
        n.map_msg = True
        self.grid.fill(0)
        unchanged()
        self.grid[:, 100] = 65
        n.pending = True
        unchanged()
        n.pending = False
        self.assertFalse(n._retraced)
        p, normal, s, _ = n.target_view(tr)
        np.testing.assert_allclose(p, [4., 0., .4])
        np.testing.assert_allclose(normal, [-1., 0., 0.])
        self.assertGreaterEqual(s, 1.3)
        self.assertFalse(n._retraced)
        n._retraced.add(256)  # After dispatch (exercised end-to-end in the S3 suite).
        unchanged()

    def test_real_approach_safety(self):
        n = self.n
        p, normal, s, bearing = n.target_view(self.tr)
        def plan():
            return n.approach(*n.grid_info(), np.zeros(2), p[:2], normal, s, bearing)
        xy = plan()
        self.assertIsNotNone(xy)
        self.assertGreaterEqual(4.-xy[0], .34)
        n.blocked.blocks = lambda x: True
        self.assertIsNone(plan())
        n.blocked.blocks = lambda x: False
        n._allowed = lambda xy: [False]
        self.assertIsNone(plan())
        n._allowed = lambda xy: [True]
        augmented = self.grid.copy()
        augmented[:, 48:56] = 100  # disconnect every possible viewpoint
        n.raised = NS(augment=lambda *a, **kw: augmented)
        self.assertIsNone(plan())
        n.raised = None
        self.grid[:, 48:56] = 100
        self.assertIsNone(plan())

    def test_too_high_not_bypassed(self):
        n = self.n
        n.real_framing, n._too_high_logged, n.too_high_skip = True, set(), set()
        n.camera_k, n.camera_height_px = np.array([[700., 0., 640.], [0., 700., 360.], [0., 0., 1.]]), 720
        self.tr["points"] = [np.array([5., 0., 2.])] * 5
        self.tr["sizes"] = [.2]
        with patch.object(Autopilot, "event"), self.assertRaises(demo.TransformException):
            n.target_view(self.tr)
        self.assertIn(256, n.too_high_skip)


class Confirmation(unittest.TestCase):
    def test_same_quality_inputs_and_decisions(self):
        for count, span, distance, expect in [(4, 1., 1., None), (5, .79, 1., None),
                                               (5, .8, 1.651, None), (5, .8, 1.65, 5)]:
            answers = []
            for on in (False, True):
                n = node(on)
                n.confirm_max_range_m = 1.65
                tr = n.tracks[7] = track(1.)
                tr["quality_points"].extend([np.array([1., 0., .4])] * count)
                tr["quality_stamps"].extend(np.linspace(0., span, count))
                tr["quality_ranges"].extend([distance] * count)
                self.assertFalse(n._reseed_track(7, [1., 0., .4], 1.))
                answers.append(n._parent_confirm_obs(tr))
            self.assertEqual(answers, [expect, expect])


if __name__ == "__main__":
    unittest.main()
