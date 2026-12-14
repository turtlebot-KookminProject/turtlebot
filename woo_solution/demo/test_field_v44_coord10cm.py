"""Offline contracts for final-report-only depth calibration. No ROS node or spin."""

import ast
import csv
import hashlib
import importlib.util
import json
import math
import os
import subprocess
import sys
import tempfile
import types
import unittest
from itertools import product
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import autopilot_package
import numpy as np
from osp_tb4.core import cauchy_irls_point, transform_point
from scipy.spatial.transform import Rotation

# isort: split
import demo_autopilot as demo
from exposure_timing import ExposureTiming
from test_field_v37_p37 import C, Off, node, track

ROOT = Path(__file__).resolve().parents[2]
S3 = "71fcc77e857c6e8acaab0e14e98615ae8fca3c78"
APP = "woo_solution/ws_src/autopilot_package/autopilot_package/autopilot.py"
DEMO = "woo_solution/demo/demo_autopilot.py"
PULLS = "woo_solution/demo/marker_pulls.py"
REPLAY = os.environ.get("T16_REPLAY")
IDENTITY = ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0])
K = "report_depth_inv_bias_k"
BUFFER = "_report_depth_samples"


def pinned(rev, path):
    return subprocess.check_output(["git", "show", f"{rev}:{path}"], cwd=ROOT)


def arm(tag):
    name = "cand_hc_combo_v113_clean_rp40_" + tag
    data = json.loads((ROOT / DEMO).with_name("field_arms").joinpath(name + ".json").read_text())
    assert data.pop("arm") == name
    return data


def configure(n, **params):
    n.declare_parameter = lambda key, default: NS(value=params.get(key, default))
    n._declare_report_depth()
    return n


def sample(z=1.5, ns=10**9, pose=IDENTITY):
    src = {
        "xyz": [0.2, -0.1, z],
        "odom_camera": pose,
        "frame": "optical",
        "rgb_ns": ns,
        "depth_ns": ns,
        "camera_tf_ns": ns,
        "camera_tf_exact": True,
    }
    return {"depth_z_m": z, "exposure": src, "minimum_edge_px": 21.0, "quiet_zone_passed": True}


def stamp(ns):
    s, t = divmod(ns, 10**9)
    return NS(sec=s, nanosec=t)


def tf(pose):
    t, q = pose
    return NS(
        transform=NS(translation=NS(x=t[0], y=t[1], z=t[2]), rotation=NS(x=q[0], y=q[1], z=q[2], w=q[3]))
    )


def prepare(n, folder):
    n.tf = NS(lookup_transform=lambda *a: tf(n.pose_tf))
    n.cam = np.zeros(2)
    n.robot = lambda: n.cam
    n.tf_point = lambda p, source="odom", target="map": (
        np.r_[n.cam, 0.0] if source == "base_link" else np.asarray(p)
    )
    n.t = 1.0
    n.now = lambda: n.t
    n.started, n.finished, n.excluded_marker_id = 0.0, False, -1
    n.pose_tf = IDENTITY
    n.track_odom_reanchor = n.irls_marker_fusion = True
    n.map_msg = None
    n.limit = 600.0
    n.out = folder
    n.status_pub, n.markers = Mock(), Mock()
    n.get_clock = lambda: NS(now=lambda: NS(to_msg=lambda: demo.rclpy.time.Time().to_msg()))
    n.navigation_readiness = NS(states={})
    n.strict_marker_tf = False
    n.event = Mock()
    n._confirm_track = Mock()
    return n


def feed(n, mid, ns, xyz, metadata):
    m = demo.Marker()
    m.id = mid
    m.header.stamp.sec, m.header.stamp.nanosec = divmod(ns, 10**9)
    m.header.frame_id = "odom"
    m.pose.position.x, m.pose.position.y, m.pose.position.z = map(float, xyz)
    m.text = json.dumps(metadata)
    n.observations(NS(markers=[m]))


class DepthTests(unittest.TestCase):
    def setUp(self):
        self.n = configure(node(), **{K: 0.06})

    def test_arm_is_one_override(self):
        reference = arm("v37_S3base")
        self.assertNotIn(K, reference["overrides"])
        self.assertEqual(reference["extra_env"]["TB4_EXPOSURE_TIMING"], "correct")
        self.assertIs(reference["overrides"]["track_odom_reanchor"], True)
        reference["overrides"][K] = 0.06
        self.assertEqual(arm("s3base_coord060"), reference)

    def test_declared_limits_fail_closed(self):
        n = configure(self.n)
        self.assertEqual(
            (n.report_depth_inv_bias_k, n.report_depth_max_z_m, n.report_depth_min_n, n.report_depth_max_n),
            (0.0, 2.05, 4, 60),
        )
        for k in (-0.15, -0.03, 0.0, 0.06, 0.15):
            self.assertEqual(configure(n, **{K: k}).report_depth_inv_bias_k, k)
        for x in (0.15000001, -0.15000001, 1e200, math.inf, -math.inf, math.nan, True, ".06", None):
            self.assertEqual(configure(n, **{K: x}).report_depth_inv_bias_k, 0.0)
        for name, value in [
            ("min_n", 3),
            ("min_n", 61),
            ("max_n", 3),
            ("max_n", 61),
            ("max_n", 4.0),
            ("max_z_m", 0.15),
            ("max_z_m", math.nan),
            ("max_z_m", math.inf),
        ]:
            self.assertEqual(
                configure(n, **{K: 0.06, "report_depth_" + name: value}).report_depth_inv_bias_k, 0.0
            )

    def test_ray_transform_and_minimum(self):
        n = self.n
        cam = ([4.0, 3.0, 2.0], Rotation.from_euler("x", 0.8).as_quat())
        final = ([8.0, 7.0, 5.0], Rotation.from_euler("z", 0.4).as_quat())
        for k in (0.06, -0.03):
            configure(n, **{K: k})
            tr = {}
            for i in range(4):
                self.assertIsNone(n._report_depth_estimates(tr, final))
                n._store_report_depth(tr, sample(1.5, i + 1, cam), stamp(i + 1))
            mp, op = n._report_depth_estimates(tr, final)
            ray = np.array([0.2, -0.1, 1.5]) / (1.0 + 1.5 * k)
            expected = Rotation.from_quat(cam[1]).apply(ray) + cam[0]
            np.testing.assert_allclose(op, expected, atol=1e-12)
            np.testing.assert_allclose(
                mp, Rotation.from_quat(final[1]).apply(expected) + final[0], atol=1e-12
            )
            for bad in (None, [], ([0.0] * 3, [0.0] * 4), ([0.0, 0.0, math.inf], final[1])):
                self.assertIsNone(n._report_depth_estimates(tr, bad))

    def test_malformed_exposures_and_denominator(self):
        n = self.n
        tr = {}
        for v in (
            {},
            None,
            {"depth_z_m": math.nan},
            {"xyz": [0.0, 0.0]},
            {"xyz": [math.inf, 0.0, 1.5]},
            {"xyz": [0.0, 0.0, 1.6]},
            {"xyz": None},
            {"camera_tf_exact": False},
            {"rgb_ns": 5},
            {"depth_ns": 6},
            {"camera_tf_ns": 8},
            {"odom_camera": None},
            {"odom_camera": [[0.0, 0.0, 0.0], [0.0] * 4]},
            {"odom_camera": [[[]], [1.0, 1.0, 2.0, 3.0]]},
            {"odom_camera": [[math.nan] * 3, [0.0, 0.0, 0.0, 1.0]]},
        ):
            m = sample()
            if not v:
                m["exposure"] = v
            elif "depth_z_m" in v:
                m.update(v)
            else:
                m["exposure"].update(v)
            n._store_report_depth(tr, m, stamp(10**9))
        for z in (0.15, -2.0, 2.050001, math.nan, math.inf):
            n._store_report_depth(tr, sample(z), stamp(10**9))
        configure(n, report_depth_inv_bias_k=-0.125, report_depth_max_z_m=9.0)
        for z in (4.0, 4.1, 8.0, 9.0):
            n._store_report_depth(tr, sample(z), stamp(10**9))
        self.assertNotIn(BUFFER, tr)
        n._store_report_depth(tr, sample(3.99), stamp(10**9))
        self.assertEqual(len(tr[BUFFER]), 1)

    def test_nearest_not_last(self):
        tr = {}
        values = [2.05, 0.15001] + [1.0 + i / 100 for i in reversed(range(80))] + [2.04] * 65
        for ns, z in enumerate(values, 1):
            self.n._store_report_depth(tr, sample(z, ns), stamp(ns))
            self.assertLessEqual(len(tr[BUFFER]), 60)
            if ns == 1:
                self.assertEqual(tr[BUFFER][0][0], 2.05)
        self.assertEqual([z for z, _ in tr[BUFFER]], sorted(values)[:60])

    def test_only_numeric_depth_and_ray_components(self):
        for field in ("depth_z_m", 0, 1, 2):
            for value in (True, False, "1", "1.0"):
                with self.subTest(field=field, value=value):
                    m = sample(1.0)
                    if field == "depth_z_m":
                        m[field] = value
                    else:
                        m["exposure"]["xyz"][field] = value
                    tr = {}
                    self.n._store_report_depth(tr, m, stamp(10**9))
                    self.assertNotIn(BUFFER, tr)
        tr = {}
        m = sample(1)
        m["exposure"]["xyz"] = [0, -0.1, 1]
        self.n._store_report_depth(tr, m, stamp(10**9))
        self.assertEqual(len(tr[BUFFER]), 1)

    def _jump(self, k, mode, fresh):
        camera = ([0.0, 0.0, 0.3], [-0.5, 0.5, -0.5, 0.5])

        def lookup(parent, child, when):
            pose = tf(IDENTITY if parent == "map" else camera)
            pose.header = NS(frame_id=parent, stamp=stamp(when.nanoseconds))
            pose.child_frame_id = child
            return pose

        with tempfile.TemporaryDirectory() as temp:
            n = prepare(configure(node(), **{K: k}), Path(temp))
            del n._confirm_track  # Exercise real confirmation, including its control side effects.
            n.marker_timing = ExposureTiming("correct")
            n.tf.lookup_transform = lookup
            n.get_clock = lambda: NS(now=lambda: demo.rclpy.time.Time(nanoseconds=round(n.t * 1e9)))
            n.pending_structures, n.action_kind = [], "explore"
            n.confirm_close_gate, n.confirm_max_range_m = True, 1.65
            n.close_range_fusion_m, n.close_range_min_samples = 1.4, 5
            n.close_fusion_max_w, n._robot_still_for_fusion = 0.3, True
            n.cancel = Mock()
            count = []
            for i in range(20):
                ns = 10**9 + i * 10**8
                n.t = ns / 1e9
                z = 1.84 if i < 4 else 1.29
                m = sample(z, ns, camera)
                m["quiet_sides"] = 4
                src = m["exposure"]
                src.update(xyz=[0.0, 0.0, z], normal=[0.0, 0.0, -1.0], arrival_s=n.t)
                if i >= 4 and i < 20 - fresh:
                    if mode == "inexact":
                        src["camera_tf_exact"] = False
                    elif mode == "async":
                        src["depth_ns"] += 1_000_000
                    elif mode == "missing":
                        del m["exposure"]
                feed(n, 8, ns, [z, 0.0, 0.3], m)
                tr = n.tracks[8]
                count.append(len(tr.get(BUFFER, ())))
                self.assertEqual(tr.get("hypothesis_gen", 0), int(i >= 8))
            self.assertEqual((n.track_reseeds, tr["confirmed_at"]), (0, 1.8))
            n.finished = True
            target = n.report()["targets"][0]
            control = (
                n.event.call_args_list,
                n.pending_structures,
                n.need_scan,
                n.force_scan,
                n.cancel.call_args_list,
            )
            return target, count, control

    def test_jump_drops_stale_samples_without_fresh_tf(self):
        for mode in ("inexact", "async", "missing"):
            with self.subTest(mode=mode):
                off, _, before = self._jump(0.0, mode, 0)
                on, count, after = self._jump(0.06, mode, 0)
                self.assertEqual(before, after)
                self.assertAlmostEqual(off["x"], 1.29)
                self.assertAlmostEqual(on["x"], 1.29)
                self.assertEqual(on, off)
                self.assertEqual(count[7:], [4] + [0] * 12)

    def test_jump_counts_only_frames_after_generation_change(self):
        for mode, fresh in (("missing", 3), ("missing", 4), ("valid", 11)):
            with self.subTest(mode=mode, fresh=fresh):
                off, _, before = self._jump(0.0, mode, fresh)
                on, count, after = self._jump(0.06, mode, fresh)
                self.assertEqual(before, after)
                self.assertEqual(count[8], 0)
                self.assertEqual(count[-1], fresh)
                if fresh < 4:
                    self.assertEqual(on, off)
                else:
                    self.assertAlmostEqual(on["x"], 1.29 / (1 + 0.06 * 1.29))

    def test_actual_demo_reseed_erases_samples(self):
        n = self.n
        n.event = Mock()
        tr = n.tracks[8] = track(x=5.0)
        for i in range(5):
            n._store_report_depth(tr, sample(1.0, i), stamp(i))
        self.assertEqual(len(tr[BUFFER]), 5)
        for i in range(5):
            n._reseed_track(8, np.array([1.0, 0.0, 0.4]), i + 1.0)
        self.assertEqual(n.track_reseeds, 1)
        self.assertNotIn(BUFFER, tr)
        for i in range(3):
            n._store_report_depth(tr, sample(1.0, i), stamp(i))
        self.assertIsNone(n._report_depth_estimates(tr, IDENTITY))
        n._store_report_depth(tr, sample(1.0, 3), stamp(3))
        self.assertIsNotNone(n._report_depth_estimates(tr, IDENTITY))

    def test_only_final_confirmed_report_changes(self):
        with tempfile.TemporaryDirectory() as temp:
            n = prepare(self.n, Path(temp))
            for i in range(8):
                ns = (i + 1) * 10**9
                m = sample(ns=ns)
                if i == 0:
                    m["minimum_edge_px"] = 20.0
                if i == 1:
                    m["quiet_zone_passed"] = False
                if i == 2:
                    m.pop("exposure")
                feed(n, 1, ns, [0.2, -0.1, 1.5], m)
            tr = n.tracks[1]
            self.assertEqual(len(tr[BUFFER]), 5)
            feed(n, 1, ns, [0.2, -0.1, 1.5], m)
            feed(n, 1, ns + 1, [5.0, 0.0, 0.0], sample(ns=ns + 1))
            self.assertEqual(len(tr[BUFFER]), 5)

            def result():
                return n.report()["targets"][0]

            original = result()
            n.finished = True
            self.assertEqual(result(), original)
            tr["confirmed"] = True
            n.finished = False
            original = result()
            n.finished = True
            calibrated = result()
            self.assertEqual(n.point_estimate(tr).tolist(), original["odom_xyz"])
            self.assertAlmostEqual(calibrated["z"], 1.5 / 1.09)
            self.assertEqual(json.loads((n.out / "mission.json").read_text())["targets"][0], calibrated)
            with patch.object(n.tf, "lookup_transform", side_effect=demo.TransformException("missing")):
                fallback = result()
                self.assertEqual(fallback["transform_used"], "stored_map_fallback")
                self.assertEqual(fallback["z"], original["z"])
            tr[BUFFER][:] = tr[BUFFER][:3]
            self.assertEqual(result(), original)
            del tr[BUFFER]
            self.assertEqual(result(), original)
            self.assertEqual(n.track_reseeds, 0)

    def test_finish_writes_consistent_targets_after_stop(self):
        for k in (0.0, 0.06):
            with tempfile.TemporaryDirectory() as temp:
                n = prepare(configure(node(), **{K: k}), Path(temp))
                for i in range(4):
                    ns = (i + 1) * 10**9
                    feed(n, 1, ns, [0.2, -0.1, 1.5], sample(ns=ns))
                n.tracks[1]["confirmed"] = True
                n.stop, n.velocity, n.cancel = Mock(), Mock(), Mock()
                n.visibility, n.timings = NS(seen=set(), cell_size=0.1), {}
                order = []
                n.cancel.side_effect = lambda order=order: order.append("cancel")
                n.stop.publish.side_effect = lambda _, order=order: order.append("stop")
                n.velocity.publish.side_effect = lambda _, order=order: order.append("zero")
                n.status_pub.publish.side_effect = lambda _, order=order: order.append("report")
                demo.Autopilot.finish(n, "all_targets_found")
                self.assertEqual(order, ["cancel", "stop", "zero", "report"])
                targets = load_json(n.out / "markers.json")
                self.assertEqual(targets, load_json(n.out / "mission.json")["targets"])
                (row,) = csv.DictReader((n.out / "markers.csv").read_text().splitlines())
                self.assertEqual(int(row["id"]), targets[0]["id"])
                for axis, value in zip("xy", (0.2, -0.1), strict=True):
                    self.assertEqual(float(row[axis]), targets[0][axis])
                    self.assertAlmostEqual(float(row[axis]), value / (1.0 + 1.5 * k))


class Equivalence(unittest.TestCase):
    def depth_off(self, tree):
        # Only remove the feature's declarations, private definitions and literal zero guards.
        cls = next(c for c in tree.body if isinstance(c, ast.ClassDef) and c.name == "Autopilot")
        private = {
            "_declare_report_depth",
            "_report_depth_pose",
            "_store_report_depth",
            "_report_depth_estimates",
        }
        self.assertEqual(
            {v.name for v in cls.body if isinstance(v, ast.FunctionDef) and v.name in private}, private
        )
        cls.body = [v for v in cls.body if not (isinstance(v, ast.FunctionDef) and v.name in private)]
        guard = "getattr(self, 'report_depth_inv_bias_k', 0.0)"
        erased = []

        class Normalize(ast.NodeTransformer):
            def visit_Expr(self, n):
                if ast.unparse(n) == "self._declare_report_depth()":
                    erased.append("declare")
                    return None
                return self.generic_visit(n)

            def visit_If(self, n):
                first = (
                    n.test.values[0]
                    if isinstance(n.test, ast.BoolOp) and isinstance(n.test.op, ast.And)
                    else n.test
                )
                if ast.unparse(first) == guard:
                    assert not n.orelse
                    erased.append(ast.unparse(n.test))
                    return None
                return self.generic_visit(n)

        normalized = Normalize().visit(tree)
        self.assertEqual(
            erased,
            [
                "declare",
                guard,
                guard,
                ast.unparse(ast.parse(guard + " and self.finished and tr['confirmed'] and reanchored is not None")),
            ],
        )
        return normalized

    def test_off_ast_and_all_off(self):
        from test_field_v44_timeout_promote import Equivalence as Promote
        from test_teardown_auto import AutoStopOff
        from v45_off import V45Off

        normalized = self.depth_off(ast.parse((ROOT / APP).read_bytes()))
        normalized, *_ = Promote.promotion_off(normalized, APP, [])
        for rev in (S3, C):
            self.assertTrue(ast.dump(normalized) == ast.dump(ast.parse(pinned(rev, APP))), rev)
            for path in [DEMO, PULLS]:
                tree = ast.parse((ROOT / path).read_bytes())
                if path == DEMO:
                    tree = AutoStopOff().visit(V45Off().visit(tree))
                if rev == C:
                    tree = Off().visit(tree)
                self.assertTrue(ast.dump(tree) == ast.dump(ast.parse(pinned(rev, path))), path)

    @unittest.skipUnless(REPLAY, "offline ROS message fixtures supplied by T16_REPLAY")
    def test_first_departure(self):
        import fixtures as f

        def first(mod, flags, k):
            n = f.record(f.wire(f.scene(mod, False)))
            if flags is not None:
                for flag, b in zip(sorted(f.switches), flags, strict=True):
                    setattr(n, flag, b)
                n._stale, n._retraced, n._l1_relaxed = {}, set(), set()
            if k is not None:
                configure(n, **{K: k})
            n.max_w = n.scan_w = 0.4
            n.started = None
            n.trail = f.Trail()
            n.requested = True
            n._wrap_send(n.nav)
            n.origin_checked = False
            n._record_origin_check = Mock()
            n.stop = Mock()
            n.nav.server_is_ready.return_value = True
            n.navigation_readiness = NS(ready=False)
            with patch.object(mod.v13, "frontier_goals", n._frontier_then_local):
                for t in (12.0, 12.1):
                    n.t = t
                    f.feed(n, 42, t, [5.0, 6.0, 0.9], sample(ns=round(t * 1e9)), n.cam)
                    f.demo_tick(n)
                    self.assertFalse(n.tracks or n.requests or n.started is not None)
                n.t = 12.2
                n.navigation_readiness.ready = True
                f.demo_tick(n)
            self.assertEqual((len(n.requests), n.started, n.pending, n.action_start), (1, 12.2, True, 12.2))
            return (
                n.goal_xy,
                n.action_start,
                n.action_kind,
                n.events,
                n.stop.publish.call_count,
                n._record_origin_check.call_count,
            )

        ref = first(load_revision(C), None, None)
        self.assertEqual(first(load_revision(S3), (True,) * 4, None), ref)
        for flags in product((False, True), repeat=4):
            for k in (0.0, 0.06):
                self.assertEqual(first(demo, flags, k), ref, (flags, k))
        (Path(REPLAY) / "departure.json").write_text(
            json.dumps({"goal": ref[0], "time": ref[1], "kind": ref[2], "comparisons": 32})
        )


def load_revision(rev):
    """Use the pinned parent as well as the pinned demo and ledger."""

    def load(path, key):
        m = types.ModuleType(key)
        m.__file__ = str(ROOT / path)
        with patch.dict(sys.modules, {key: m}):
            exec(compile(pinned(rev, path), path, "exec"), vars(m))  # noqa: S102
        return m

    parent = load(APP, "t16_parent")
    ledger = load(PULLS, "t16_pulls")
    with (
        patch.object(autopilot_package, "autopilot", parent),
        patch.dict(sys.modules, {"autopilot_package.autopilot": parent, "marker_pulls": ledger}),
    ):
        mod = load(DEMO, "t16_demo")
    assert mod.Autopilot is parent.Autopilot
    return mod


def load_json(path):
    return json.loads(path.read_bytes())


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def index(seq):
    return {m["id"]: m for m in seq}


def motion_proxy(d):
    """Approximate unlogged control velocities for legacy fusion only."""
    data = np.loadtxt(d / "trajectory.csv", delimiter=",", skiprows=1)
    t = data[:, 0]
    sx, sy, yaw = load_json(d / "world.json")["start"]
    xy = (data[:, 1:3] - [sx, sy]) @ Rotation.from_euler("z", -yaw).as_matrix()[:2, :2].T
    speed = np.linalg.norm(np.gradient(xy, t, axis=0), axis=1)
    spin = np.gradient(np.unwrap(data[:, 4]), t)
    return lambda at: tuple(np.interp(at, t, v) for v in (*xy.T, speed, spin))


def recorded_node(mod, k, d, out, *, blind=False, history=None):
    """Run the actual demo and parent callbacks, preserving recorded confirmation decisions."""
    n = node(d.name.startswith("s3base"))
    if mod is not demo:
        original = mod.DemoAutopilot.__new__(mod.DemoAutopilot)
        vars(original).update(vars(n))
        n = original
    prepare(n, out)
    if k is not None:
        configure(n, **{K: k})
    n.close_range_fusion_m, n.close_range_min_samples, n.close_fusion_max_w = 1.4, 5, 0.3
    n.confirm_close_gate, n.confirm_close_min_obs, n.confirm_close_range_m = True, 4, 1.9
    n.still_close_hold_s, n.confirm_max_range_m = 1.2, 1.65
    n._l1_relaxed, n.too_high_skip = set(), set()
    n.toohigh_near_only = n.track_dead_far_reseed
    events = lines(d / "events.jsonl")
    confirmed = {e["id"]: e["time"] for e in events if e["event"] == "target_confirmed"}
    raw = {(o["id"], round(o["t"] * 1e9)): o for o in lines(d / "sim_aruco_observations.jsonl")}
    motion = None if blind else motion_proxy(d)
    reproj = {
        (s["id"], round(s["stamp"] * 1e9)): s["reproj_err_px"] for s in lines(d / "observation_samples.jsonl")
    }
    decisions = []
    n._confirm_track = lambda mid, tr, count, **kw: decisions.append((n.t, mid, count, kw))
    for x in lines(d / "exposure_timing.jsonl"):
        mid, ns = x["id"], x["header_ns"]
        o = raw[mid, ns]
        n.t = x["processing_ns"] * 1e-9
        n.pose_tf = x["nominal_map_odom"]
        if motion is None:
            n.cam = transform_point(x["source"]["odom_camera"][0], *n.pose_tf)[:2]
        else:
            a, b, speed, spin = motion(n.t)
            n.cam = transform_point([a, b, 0.0], *n.pose_tf)[:2]
            n._robot_odom_w = spin
            n._robot_still_for_fusion = abs(spin) <= 0.18 and speed <= 0.14
        meta = {
            "depth_z_m": o["z"],
            "minimum_edge_px": o["edge"],
            "quiet_zone_passed": o["quiet"],
            "size_m": o["size"],
            "exposure": x["source"],
            "reproj_err_px": reproj.get((mid, ns), 1.5),
        }
        previous = n.tracks.get(mid, {}).get("hypothesis_gen", 0)
        feed(n, mid, ns, o["xyz"], meta)
        tr = n.tracks[mid]
        changed = tr.get("hypothesis_gen", 0) != previous
        if changed:
            assert BUFFER not in tr
        if history is not None:
            accepted = bool(tr["stamps"]) and round(tr["stamps"][-1] * 1e9) == ns
            history.append((mid, ns, changed, accepted))
        if n.t + 1e-7 >= confirmed.get(mid, math.inf):
            n.tracks[mid]["confirmed"] = True
    for mid in confirmed:
        n.tracks[mid]["confirmed"] = True
    mission = load_json(d / "mission.json")
    final = mission["map_to_odom"]
    n.pose_tf = (final["xyz"], final["quaternion_xyzw"])
    n.finished = True
    n.t = mission["elapsed_sec"]
    return n, decisions


def generation_reference(d, history):
    """Use the pinned parent's accepted stamps and reset boundaries, never the candidate buffer."""
    raw = {(o["id"], round(o["t"] * 1e9)): o for o in lines(d / "sim_aruco_observations.jsonl")}
    src = {(x["id"], x["header_ns"]): x["source"] for x in lines(d / "exposure_timing.jsonl")}
    final = load_json(d / "mission.json")["map_to_odom"]
    rotation = Rotation.from_quat(final["quaternion_xyzw"])
    rays = {}
    for mid, ns, changed, accepted in history:
        if changed:
            rays[mid] = []
            continue
        o = raw[mid, ns]
        if not accepted or not o["quiet"] or o["edge"] < 21 or not 0.15 < o["z"] <= 2.05:
            continue
        s = src[mid, ns]
        assert s["camera_tf_exact"] and s["camera_tf_ns"] == s["depth_ns"] == s["rgb_ns"] == ns
        cam, q = s["odom_camera"]
        p = Rotation.from_quat(q).apply(np.array(s["xyz"]) / (1 + 0.06 * o["z"])) + cam
        rays.setdefault(mid, []).append((o["z"], rotation.apply(p) + final["xyz"]))
    estimates = {}
    for mid, values in rays.items():
        if len(values) >= 4:
            distances, mapped = zip(*sorted(values, key=lambda pair: pair[0])[:60])
            estimates[mid] = len(mapped), cauchy_irls_point(mapped, distances)
    return estimates


def score(evaluator, d, points, folder):
    folder.mkdir()
    for fn in (
        "map.pgm",
        "map.yaml",
        "trajectory.csv",
        "mission.json",
        "world.json",
        "events.jsonl",
        "stop_ack.json",
    ):
        (folder / fn).symlink_to(d / fn)
    with (folder / "markers.csv").open("w") as out:
        w = csv.writer(out)
        w.writerow(["id", "x", "y"])
        for mid, p in points.items():
            if p["confirmed"]:
                w.writerow([mid, p["x"], p["y"]])
    return evaluator.evaluate(folder)


@unittest.skipUnless(REPLAY, "set T16_REPLAY to the allowlisted T12 evidence and pinned evaluator")
class RecordedTests(unittest.TestCase):
    def test_actual_reports_on_12_runs(self):
        root = Path(REPLAY)
        ref = root / "diag_coord_10cm_oracle"
        evidence = load_json(ref / "evidence.json")
        for p in [
            *root.glob("colab_runs/**/out/*__world*/*"),
            root / "tb4-hc-worktrees/seq-v3/sim_env/scripts/evaluate_run.py",
        ]:
            self.assertEqual(
                hashlib.sha256(p.read_bytes()).hexdigest(), evidence["sha256"][str(p.relative_to(root))]
            )
        expected = ref / "markers_error_breakdown.csv"
        self.assertEqual(
            hashlib.sha256(expected.read_bytes()).hexdigest(), evidence["outputs"][expected.name]
        )
        rows = list(csv.DictReader(expected.read_text().splitlines()))
        spec = importlib.util.spec_from_file_location(
            "evaluator", root / "tb4-hc-worktrees/seq-v3/sim_env/scripts/evaluate_run.py"
        )
        evaluator = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(evaluator)
        base = load_revision(S3)
        results = []
        for info in evidence["meta"]:
            d = root / info["dir"]
            with self.subTest(run=d), tempfile.TemporaryDirectory(dir=root) as temp:
                folder = Path(temp)
                history, off_history, on_history = [], [], []
                baseline, choices = recorded_node(base, None, d, folder, history=history)
                off, choices_off = recorded_node(demo, 0.0, d, folder, history=off_history)
                on, choices_on = recorded_node(demo, 0.06, d, folder, history=on_history)
                self.assertEqual(history, off_history)
                self.assertEqual(history, on_history)
                reference = generation_reference(d, history)
                sample_counts = {}
                self.assertEqual(choices, choices_off)
                self.assertEqual(choices, choices_on)
                self.assertEqual(baseline.event.call_args_list, off.event.call_args_list)
                self.assertEqual(off.event.call_args_list, on.event.call_args_list)
                self.assertEqual(
                    off.track_reseeds, sum(e["event"] == "track_reseeded" for e in lines(d / "events.jsonl"))
                )
                self.assertFalse(any(BUFFER in tr for tr in off.tracks.values()))
                # This comparison uses actual reconstructed fusion on both sides.
                # No saved estimates are injected into the enabled path.
                reconstructed = off.report()
                self.assertEqual(baseline.report(), reconstructed)
                replayed = index(reconstructed["targets"])
                historical = load_json(d / "evaluation.json")
                actual = index(historical["targets"])
                replay_score = score(evaluator, d, replayed, folder / "off_callbacks")
                self.assertEqual(replay_score["checks"], historical["checks"])
                replay_errors = {t["id"]: t["error_m"] for t in replay_score["targets"]}
                self.assertEqual(set(replay_errors), set(actual))
                gaps = []
                for mid, t in actual.items():
                    xy = [replayed[mid]["x"], replayed[mid]["y"]]
                    self.assertEqual(replay_errors[mid] <= 0.1, t["error_m"] <= 0.1, (mid, info["pair"]))
                    gaps.append(math.dist(xy, t["estimated_xy"]))
                for n in (off, on):
                    n.finished = False
                self.assertEqual(off.report(), on.report())
                for n in (off, on):
                    n.finished = True
                saved = index(load_json(d / "markers.json"))
                # Full historical velocities and per-frame reprojections are not logged.
                # Replay those exact legacy estimator outputs at the final report boundary.
                legacy = {
                    id(off.tracks[mid]): (np.array([p["x"], p["y"], p["z"]]), np.array(p["odom_xyz"]))
                    for mid, p in saved.items()
                }
                with patch.object(
                    off, "_reanchored_estimates", side_effect=lambda tr, s, values=legacy: values[id(tr)]
                ):
                    original = index(off.report()["targets"])
                for mid in saved:
                    self.assertEqual(
                        [original[mid][k] for k in ("x", "y", "z")], [saved[mid][k] for k in ("x", "y", "z")]
                    )
                corrected = index(on.report()["targets"])
                blind, _ = recorded_node(demo, 0.06, d, folder, blind=True)
                independent = index(blind.report()["targets"])
                self.assertEqual(set(original), set(corrected))
                for mid, p in corrected.items():
                    self.assertEqual(p["confirmed"], saved[mid]["confirmed"])
                    if not p["confirmed"]:
                        continue
                    self.assertEqual(
                        [p[k] for k in ("x", "y", "z")], [independent[mid][k] for k in ("x", "y", "z")]
                    )
                    (row,) = [
                        r
                        for r in rows
                        if int(r["id"]) == mid and all(r[k] == info[k] for k in ("ticket", "pair", "arm"))
                    ]
                    count, expected_xyz = reference[mid]
                    xyz = [p[k] for k in ("x", "y", "z")]
                    self.assertEqual(len(on.tracks[mid][BUFFER]), count)
                    np.testing.assert_allclose(xyz, expected_xyz, rtol=0, atol=1e-9)
                    sample_counts[mid] = {
                        "prior": int(row["selected_n"]),
                        "current": count,
                        "reference_delta_m": math.dist(xyz, expected_xyz),
                        "t12_delta_m": math.dist(
                            xyz[:2], [float(row["candidate_x"]), float(row["candidate_y"])]
                        ),
                    }
                for label, pts in [("off", original), ("on", corrected)]:
                    scored = score(evaluator, d, pts, folder / label)
                    old = load_json(d / "evaluation.json")
                    self.assertEqual(scored["elapsed_sec"], old["elapsed_sec"])
                    for key, value in old["checks"].items():
                        if label == "off" or key != "coordinate_accuracy":
                            self.assertEqual(scored["checks"][key], value)
                    if label == "off":
                        self.assertEqual(scored["targets"], old["targets"])
                    results.append(
                        {
                            "ticket": info["ticket"],
                            "arm": info["arm"],
                            "pair": info["pair"],
                            "mode": label,
                            "errors_m": {t["id"]: t["error_m"] for t in scored["targets"]},
                            "coordinate": scored["checks"]["coordinate_accuracy"],
                            "mission": scored["mission_passed"],
                            "elapsed_s": scored["elapsed_sec"],
                            "found3": scored["checks"]["all_targets"],
                            "reseeds": on.track_reseeds,
                            "callbacks": len(history),
                            "generation_changes": sum(h[2] for h in history),
                            "samples": sample_counts if label == "on" else {},
                            "legacy_replay_gap_m": gaps if label == "off" else [],
                            "off_callback_errors_m": replay_errors if label == "off" else {},
                        }
                    )
        self.assertEqual(len(results), 24)
        for mode, passes, coords, missions in [("off", 6, 0, 0), ("on", 33, 12, 9)]:
            runs = [r for r in results if r["mode"] == mode]
            values = [e for r in runs for e in r["errors_m"].values()]
            self.assertEqual(len(values), 33)
            self.assertEqual(sum(e <= 0.1 for e in values), passes)
            self.assertEqual(sum(r["coordinate"] for r in runs), coords)
            self.assertEqual(sum(r["mission"] for r in runs), missions)
            self.assertEqual(sum(r["found3"] for r in runs), 9)
            if mode == "on":
                self.assertEqual(sum(r["generation_changes"] for r in runs), 44)
                self.assertEqual(sum(r["reseeds"] for r in runs), 23)
                self.assertEqual(sum(r["callbacks"] for r in runs), 3167)
                self.assertAlmostEqual(np.mean(values) * 100, 2.73, places=2)
                self.assertAlmostEqual(max(values) * 100, 5.07, places=2)
        (root / "replay.json").write_text(json.dumps(results, indent=2) + "\n")
