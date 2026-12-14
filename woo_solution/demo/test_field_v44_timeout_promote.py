"""T26 offline contracts for terminal submission, never mission control."""

import ast
import csv
import json
import math
import os
import subprocess
import sys
import tempfile
import types
import unittest
from copy import deepcopy
from itertools import product
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import autopilot_package
import cv2
import demo_autopilot as demo
import numpy as np
from autopilot_package.autopilot import Autopilot, Marker, _timeout_candidates
from osp_tb4.core import annotated_map_image, world_to_cell
from test_field_v37_p37 import C, Off
from tf2_ros import TransformException

ROOT = Path(__file__).resolve().parents[2]
S3 = "71fcc77e857c6e8acaab0e14e98615ae8fca3c78"
APP = "woo_solution/ws_src/autopilot_package/autopilot_package/autopilot.py"
CORE = "woo_solution/ws_src/osp_tb4/osp_tb4/core.py"
DEMO = "woo_solution/demo/demo_autopilot.py"
PULLS = "woo_solution/demo/marker_pulls.py"
REPLAY = os.environ.get("T26_REPLAY")


def pinned(rev, path):
    return subprocess.check_output(["git", "show", f"{rev}:{path}"], cwd=ROOT)


def row(mid=723, **changes):
    r = {
        "id": mid,
        "x": 1.0,
        "y": 1.0,
        "z": 0.3,
        "closest_m": 9.37,
        "confirmed": False,
        "quality_observations": 1,
        "observations": 3,
    }
    return {**r, **changes}


def terminal(folder, rows, enabled=True, count=3, cls=Autopilot, grid_data=None):
    """Supply saved final estimates, keeping the production report, event and file writers."""
    n = cls.__new__(cls)
    n.started, n.finished, n.limit, n.target_count = 0.0, False, 600.0, count
    n.now = lambda: 600.1
    n.out, n.events, n.adaptive = folder, [], True
    n.timeout_promote_candidates = enabled
    n.visibility, n.timings = NS(seen=set(), cell_size=0.1), {}
    n.status_pub, n.markers, n.stop, n.velocity, n.cancel = [Mock() for _ in range(5)]
    n.get_logger = Mock()
    n.get_clock = lambda: NS(now=lambda: NS(to_msg=lambda: demo.rclpy.time.Time().to_msg()))
    n.navigation_readiness = NS(states={})
    n.map_msg = True
    n.grid_info = lambda: grid_data or (np.zeros((100, 100), dtype=np.int8), 0.1, [0.0, 0.0, 0.0])
    n.tf_point = lambda p: p
    n.tracks = {
        t["id"]: {
            "confirmed": t["confirmed"],
            "closest": t["closest_m"],
            "points": [[t[a] for a in "xyz"]] * t["observations"],
            "quality_points": [[t[a] for a in "xyz"]] * t["quality_observations"],
            "stamps": [0.0, t.get("observation_span_sec", 0.0)],
            "xyz": [t[a] for a in "xyz"],
        }
        for t in rows
    }
    return n


def strict_json(text):
    def reject(token):
        raise ValueError(f"Non-standard JSON number {token}")

    data = json.loads(text, parse_constant=reject)
    json.dumps(data, allow_nan=False)
    return data


def read_outputs(n):
    def load(name):
        return strict_json((n.out / name).read_text())

    rows = load("markers.json")
    mission = load("mission.json")
    assert mission["targets"] == rows and strict_json(n.status_pub.publish.call_args.args[0].data) == mission
    with (n.out / "markers.csv").open() as f:
        data = csv.DictReader(f)
        assert data.fieldnames == ["id", "x", "y"]
        csv_rows = [(int(r["id"]), float(r["x"]), float(r["y"])) for r in data]
    events = [strict_json(line) for line in (n.out / "events.jsonl").read_text().splitlines()]
    assert events == n.events
    markers = n.markers.publish.call_args.args[0].markers
    assert len({(m.id, m.ns) for m in markers}) == len(markers)
    return (
        rows,
        csv_rows,
        events,
        {
            (m.id, m.ns): (m.type, m.header.frame_id, m.action, m.pose.position.x, m.pose.position.y, m.text)
            for m in markers
        },
    )


def check_promoted(n, t, event, rviz, reason):
    assert t["confirmed"] is False and t["timeout_promoted"] is True
    assert t["submission_source"] == "timeout_fallback_candidate"
    fields = ("id", "x", "y", "z", "quality_observations", "observations", "closest_m")
    assert event == dict(
        time=n.now(), event="timeout_candidate_promoted", reason=reason, **{k: t[k] for k in fields}
    )
    for name, kind in (("targets", Marker.SPHERE), ("labels", Marker.TEXT_VIEW_FACING)):
        assert rviz[t["id"], name] == (
            kind,
            "map",
            Marker.ADD,
            t["x"],
            t["y"],
            f"ID {t['id']} ({t['x']:.2f}, {t['y']:.2f})",
        )
    grid, res, origin = n.grid_info()
    r, c = world_to_cell([t["x"], t["y"]], res, origin)
    image = cv2.imread(str(n.out / "map_with_markers.png"))
    x, y = int((c + 0.5) * 4) + 64, int((grid.shape[0] - r - 0.5) * 4) + 64
    assert 0 <= y < image.shape[0] and 0 <= x < image.shape[1]
    assert image[y, x].tolist() == [35, 160, 35]
    assert np.any(np.all(image[y - 32 : y, x + 8 : x + 110] == [25, 105, 25], axis=2))


class Selection(unittest.TestCase):
    def test_closed_boundaries(self):
        for z in (-0.7, 1.1):
            t = row(z=z, observations=1)
            self.assertEqual(_timeout_candidates([t], 1), [t])
        for z in (math.nextafter(-0.7, -1), math.nextafter(1.1, 2)):
            self.assertEqual(_timeout_candidates([row(z=z)], 1), [])

    def test_fail_closed(self):
        for key in row():
            t = row()
            del t[key]
            self.assertEqual(_timeout_candidates([t], 3), [], key)
        for key in ("observations", "quality_observations"):
            for v in (0, -1, 1.0, 1.1, True, False, "1", None, math.nan, math.inf):
                self.assertEqual(_timeout_candidates([row(**{key: v})], 3), [], (key, v))
        for key in ("x", "y", "z", "closest_m"):
            for v in (True, False, "1", None, math.nan, math.inf, -math.inf, 10**400, [], {}):
                self.assertEqual(_timeout_candidates([row(**{key: v})], 3), [], (key, v))
        for mid in (0, 341, 682, 1023, True, False, None, "23", 23.0, -1, []):
            self.assertEqual(_timeout_candidates([row(mid)], 3), [], mid)
        for v in (True, 0, "False", None):
            self.assertEqual(_timeout_candidates([row(confirmed=v)], 3), [], v)

    def test_rank_slots_distinct_ids_and_no_mutation(self):
        rows = [
            row(800, confirmed=True),
            row(800, quality_observations=10),
            row(712, quality_observations=2),
            row(80, observations=5),
            row(50, closest_m=2.0),
            row(12, closest_m=2.0),
            row(12, closest_m=3.0),
            row(1),
        ]
        saved = deepcopy(rows)
        for targets in (rows, rows[::-1]):
            for limit in range(9):
                top = _timeout_candidates(targets, limit)
                self.assertEqual([t["id"] for t in top], [712, 80, 12, 50, 1][: max(0, limit - 1)])
                if len(top) > 2:
                    self.assertEqual(top[2]["closest_m"], 2.0)
        self.assertEqual(rows, saved)


class Output(unittest.TestCase):
    def setUp(self):
        self.rows = [
            row(920, confirmed=True, observations=8, x=8.0),
            row(quality_observations=2),
            row(565, observations=4, x=4.5),
            row(0, x=7.0),
        ]

    def test_terminal_outputs_once_after_stop(self):
        for reason in ("timeout", "aborted"):
            with tempfile.TemporaryDirectory() as folder:
                n = terminal(Path(folder), self.rows)
                if reason == "aborted":
                    n.now = lambda: 22.0
                tracks = deepcopy(n.tracks)
                order = []
                for name, call in (
                    ("cancel", n.cancel),
                    ("stop", n.stop.publish),
                    ("zero", n.velocity.publish),
                    ("report", n.status_pub.publish),
                ):
                    call.side_effect = lambda *a, key=name, calls=order: calls.append(key)
                n.finish(reason)
                n.finish(reason)
                self.assertEqual(order, ["cancel", "stop", "zero", "report"])
                self.assertEqual(n.tracks, tracks)
                rows, submitted, events, rviz = read_outputs(n)
                self.assertEqual(submitted, [(920, 8.0, 1.0), (723, 1.0, 1.0), (565, 4.5, 1.0)])
                self.assertEqual([t["id"] for t in rows if t["confirmed"]], [920])
                self.assertEqual(events[0], {"time": n.now(), "event": "finished", "reason": reason})
                self.assertEqual(len(rviz), 6)
                self.assertNotIn((0, "targets"), rviz)
                selected = {t["id"]: t for t in rows if t.get("timeout_promoted")}
                self.assertEqual([e["id"] for e in events[1:]], [723, 565])
                for e in events[1:]:
                    check_promoted(n, selected[e["id"]], e, rviz, reason)
                self.assertEqual(len(events), 3)
                self.assertNotIn("timeout_promoted", rows[0])
                self.assertNotIn("submission_source", rows[-1])

    def test_running_never_promotes_or_stops(self):
        with tempfile.TemporaryDirectory() as folder:
            n = terminal(Path(folder), self.rows)
            n.now = lambda: 599.99
            tracks = deepcopy(n.tracks)
            for reason in (None, "timeout", "aborted"):
                for final in (False, True):
                    m = n.report(reason, final=final)
                    self.assertEqual(m["state"], "running")
                    self.assertFalse(any("timeout_promoted" in r for r in m["targets"]))
            self.assertEqual(n.events, [])
            self.assertEqual(n.tracks, tracks)
            self.assertFalse(n.finished)
            n.cancel.assert_not_called()
            n.stop.publish.assert_not_called()
            self.assertFalse((n.out / "markers.csv").exists())

    def test_nonfinite_coordinates_do_not_snap_or_submit(self):
        for axis in ("x", "y", "z", "closest_m"):
            with tempfile.TemporaryDirectory() as folder:
                n = terminal(Path(folder), [row(**{axis: math.nan})])
                n.finish("timeout")
                self.assertEqual((n.out / "markers.csv").read_text(), "id,x,y\n")
                self.assertEqual(len(n.events), 1)

    def test_ineligible_reasons_full_and_off(self):
        for enabled, reason, total in [
            (False, "timeout", 3),
            (1, "timeout", 3),
            ("1", "aborted", 3),
            (True, "all_targets_found", 3),
            (True, "interrupted", 3),
            (True, "clock_stalled", 3),
            (True, "timeout", 1),
            (True, "aborted", 0),
        ]:
            with tempfile.TemporaryDirectory() as folder:
                n = terminal(Path(folder), self.rows, enabled, total)
                n.finish(reason)
                rows, submitted, events, rviz = read_outputs(n)
                self.assertFalse(any("timeout_promoted" in r for r in rows))
                self.assertEqual(submitted, [(920, 8.0, 1.0)])
                self.assertEqual(len(events), 1)
                self.assertEqual(len(rviz), 2)

    def test_three_of_three(self):
        for reason in ("timeout", "aborted"):
            with tempfile.TemporaryDirectory() as folder:
                n = terminal(Path(folder), [row(i, confirmed=True) for i in range(1, 4)] + self.rows[1:])
                n.finish(reason)
                rows, submitted, events, _ = read_outputs(n)
                self.assertEqual([v[0] for v in submitted], [1, 2, 3])
                self.assertFalse(any("timeout_promoted" in r for r in rows))
                self.assertEqual(len(events), 1)

    def test_missing_map_transform_does_not_free_a_confirmed_slot(self):
        rows = [row(i, confirmed=True, x=float(i)) for i in range(1, 4)] + [row()]
        with tempfile.TemporaryDirectory() as folder:
            n = terminal(Path(folder), rows)
            n.tf_point = Mock(
                side_effect=[
                    TransformException("missing TF"),
                    *[t["xyz"] for t in list(n.tracks.values())[1:]],
                ]
            )
            n.finish("timeout")
            _, submitted, events, _ = read_outputs(n)
            self.assertEqual([r[0] for r in submitted], [2, 3])
            self.assertEqual(len(events), 1)


class FinalValidation(unittest.TestCase):
    @staticmethod
    def scene(folder, bad, good=None, origin=(0.0, 0.0, 0.0)):
        rows = [row(1, confirmed=True, x=1.0, y=4.0), row(2, confirmed=True, x=2.0, y=4.0), bad]
        if good is not None:
            rows.append(good)
        grid = np.zeros((200, 200), dtype=np.int8)
        return terminal(Path(folder), rows, grid_data=(grid, 0.05, list(origin)))

    def check_winner(self, n, winner, reason="timeout"):
        before = deepcopy(n.tracks)
        n.finish(reason)
        self.assertEqual(n.tracks, before)
        rows, submitted, events, rviz = read_outputs(n)
        self.assertEqual([r[0] for r in submitted], [1, 2, winner])
        self.assertEqual([t["id"] for t in rows if t.get("timeout_promoted")], [winner])
        self.assertEqual(len(events), 2)
        selected = next(t for t in rows if t["id"] == winner)
        check_promoted(n, selected, events[1], rviz, reason)
        return rows, rviz

    def test_off_map_does_not_displace_next_candidate(self):
        for reason, x in product(("timeout", "aborted"), (10.97501, 11.1, 1e8)):
            with tempfile.TemporaryDirectory() as folder:
                n = self.scene(folder, row(27, x=x, y=4.025, quality_observations=3), row(28, x=3.0, y=4.0))
                rows, rviz = self.check_winner(n, 28, reason)
                self.assertNotIn((27, "labels"), rviz)
                self.assertEqual(next(t["x"] for t in rows if t["id"] == 27), x)
        with tempfile.TemporaryDirectory() as folder:
            n = self.scene(folder, row(5, x=1e308, quality_observations=3), row(4, x=3.0))
            self.assert_quarantined(n)

    def test_snap_radius_and_rotated_negative_coordinates(self):
        for angle, x, y, expected in (
            (0.0, 10.975, 4.025, (9.975, 4.025)),
            (math.pi / 2, -4.025, 10.975, (-4.025, 9.975)),
        ):
            with tempfile.TemporaryDirectory() as folder:
                n = self.scene(folder, row(27, x=x, y=y, quality_observations=3), origin=(0.0, 0.0, angle))
                rows, _ = self.check_winner(n, 27)
                np.testing.assert_allclose([rows[-1]["x"], rows[-1]["y"]], expected, atol=1e-12, rtol=0)

    def test_png_rechecks_pixel_range_and_missing_map(self):
        with tempfile.TemporaryDirectory() as folder:
            n = self.scene(folder, row(27, x=1e8))
            invalid = [row(27, x=1e8, timeout_promoted=True), row(28, y=-1e8, timeout_promoted=True)]
            blank = annotated_map_image(*n.grid_info(), [])
            np.testing.assert_array_equal(annotated_map_image(*n.grid_info(), invalid), blank)
            np.testing.assert_array_equal(
                annotated_map_image(*n.grid_info(), [row(1, x=1e8, confirmed=True)], strict=True), blank
            )
            n.finish("timeout")
            self.assertEqual([r[0] for r in read_outputs(n)[1]], [1, 2])
            self.assertIsNotNone(cv2.imread(str(n.out / "map_with_markers.png")))
        with tempfile.TemporaryDirectory() as folder:
            n = terminal(Path(folder), [row()])
            n.map_msg = None
            n.finish("timeout")
            self.assertEqual(read_outputs(n)[1], [])

    def assert_quarantined(self, n, bad_id=5):
        rows, rviz = self.check_winner(n, 4)
        self.assertEqual([r["id"] for r in rows], [1, 2, 4])
        self.assertFalse(any(k[0] == bad_id for k in rviz))
        mission = strict_json((n.out / "mission.json").read_text())
        self.assertEqual([d["id"] for d in mission["target_diagnostics"]], [bad_id])
        self.assertTrue(mission["target_diagnostics"][0]["field"])

    def test_strict_final_json_for_all_twelve_nonfinite_cases(self):
        cases = 0
        for key, bad in product(("x", "y", "z", "closest_m"), (math.nan, math.inf, -math.inf)):
            with tempfile.TemporaryDirectory() as folder:
                invalid = row(5, observations=7, quality_observations=3, **{key: bad})
                self.assert_quarantined(self.scene(folder, invalid, row(4, x=3.0)))
                cases += 1
        self.assertEqual(cases, 12)

    def test_raw_types_and_negative_distance_before_estimation(self):
        for key in ("x", "y", "z", "closest_m"):
            for v in (True, False, "1", None):
                with tempfile.TemporaryDirectory() as folder:
                    invalid = row(5, observations=7, quality_observations=3, **{key: v})
                    n = self.scene(folder, invalid, row(4, x=3.0))
                    n.point_estimate = Mock(wraps=n.point_estimate)
                    self.assert_quarantined(n)
                    self.assertEqual(n.point_estimate.call_count, 3)
        with tempfile.TemporaryDirectory() as folder:
            bad, good = row(5, closest_m=-1.0), row(4, closest_m=0.2)
            self.assertEqual(_timeout_candidates([bad, good], 1), [good])
            self.assert_quarantined(self.scene(folder, bad, good))
        self.assertEqual(_timeout_candidates([row(closest_m=0.0)], 1), [row(closest_m=0.0)])

    def test_transform_and_odom_input_are_checked_before_cast(self):
        for idx, v in product(range(3), (True, "1", math.inf)):
            with tempfile.TemporaryDirectory() as folder:
                n = self.scene(folder, row(5, x=5.0, observations=7, quality_observations=3), row(4, x=3.0))
                raw = [5.0, 1.0, 0.3]
                raw[idx] = v
                n.tf_point = lambda p, bad=raw: bad if p[0] == 5.0 else p
                self.assert_quarantined(n)
        with tempfile.TemporaryDirectory() as folder:
            n = self.scene(folder, row(5, x=5.0), row(4, x=3.0))
            n.track_odom_reanchor = True
            n.tracks[5]["odom_points"] = [[True, 1.0, 0.2]] * 3
            self.assert_quarantined(n)

    def test_quarantine_preserves_other_reasons_and_no_promotions(self):
        for reason in ("all_targets_found", "clock_stalled", "aborted"):
            with tempfile.TemporaryDirectory() as folder:
                n = self.scene(folder, row(5, closest_m=math.inf, observations=7))
                n.finish(reason)
                rows, submitted, events, rviz = read_outputs(n)
                self.assertEqual([r["id"] for r in rows], [1, 2])
                self.assertEqual([r[0] for r in submitted], [1, 2])
                self.assertEqual(len(events), 1)
                self.assertNotIn((5, "labels"), rviz)


class FinalPreservation(unittest.TestCase):
    @staticmethod
    def observation_node(folder, enabled, anchor):
        import fixtures as f

        n = f.scene(on=False)
        del n._confirm_track
        n.event = Autopilot.event.__get__(n)
        n.get_logger = Mock()
        n.timeout_promote_candidates = enabled
        n.track_odom_reanchor = anchor
        n.confirm_close_gate = False
        n.out = Path(folder)
        n.stop, n.velocity, n.markers, n.status_pub = [Mock() for _ in range(4)]
        n.visibility, n.timings = NS(seen=set(), cell_size=0.1), {}
        n.navigation_readiness = NS(states={})
        return n

    @unittest.skipUnless(REPLAY, "requires the T26 offline fixtures")
    def test_confirmed_history_keeps_finite_estimate(self):
        import fixtures as f

        for anchor, reason, enabled in product(
            (False, True), ("timeout", "aborted", "all_targets_found"), (False, True)
        ):
            with tempfile.TemporaryDirectory() as folder:
                n = self.observation_node(folder, enabled, anchor)
                f.add(n, 1, x=1.2, depth=0.8, count=7)
                tr = f.add(n, 2, x=2.8, depth=0.8, count=7)
                self.assertTrue(tr["confirmed"])
                n.report()
                f.add(n, 2, x=math.nan, start=20.0, quality=False, count=1)
                self.assertEqual((len(tr["points"]), len(tr["quality_points"])), (8, 7))
                live = n.report()["targets"][1]
                expected = [1, 2]
                if reason == "all_targets_found":
                    f.add(n, 3, x=3.4, start=25.0, depth=1.4, count=7)
                    expected.append(3)
                else:
                    f.add(n, 4, x=6.0, start=25.0, count=1)
                Autopilot.finish(n, reason)
                rows, submitted, events, rviz = read_outputs(n)
                self.assertEqual([e["id"] for e in events if e["event"] == "target_confirmed"], expected)
                self.assertEqual([t["id"] for t in rows if t["confirmed"]], expected)
                ids = expected + ([4] if enabled and reason != "all_targets_found" else [])
                self.assertEqual([s[0] for s in submitted], ids)
                self.assertEqual(set(rviz), {(mid, ns) for mid in ids for ns in ("targets", "labels")})
                self.assertTrue(all(m[2] == Marker.ADD for m in rviz.values()))
                self.assertEqual((rows[1]["observations"], rows[1]["quality_observations"]), (8, 7))
                for item in (live, rows[1]):
                    np.testing.assert_allclose([item[k] for k in "xyz"], [2.8, 6.0, 0.4], atol=1e-12, rtol=0)
                self.assertEqual(len(tr["points"]), 8)
                self.assertTrue(np.isnan(tr["points"][-1]).any())
                if enabled:
                    d = strict_json((n.out / "mission.json").read_text())["target_diagnostics"]
                    self.assertIn({"id": 2, "field": "points", "bad_indices": [7]}, d)

    @unittest.skipUnless(REPLAY, "requires the T26 offline fixtures")
    def test_confirmed_rollover_keeps_live_estimate(self):
        import fixtures as f

        for count, anchor, enabled, reason in product(
            (59, 60), (False, True), (False, True), ("timeout", "aborted", "all_targets_found")
        ):
            with tempfile.TemporaryDirectory() as folder:
                n = self.observation_node(folder, enabled, anchor)
                n.close_range_fusion_m, n.close_range_min_samples = 1.25, 4
                n.close_fusion_max_w, n._robot_odom_w, n._robot_still_for_fusion = 0.4, 0.0, False
                f.add(n, 1, x=1.2, depth=0.8, count=7)
                tr = f.add(n, 2, x=2.8, depth=0.8, count=7)
                self.assertTrue(tr["confirmed"])
                n.report()
                f.add(n, 2, x=math.nan, start=20.0, count=count)
                for key in ("points", "quality_points"):
                    self.assertEqual(len(tr[key]), 60)
                    self.assertEqual(np.isnan(np.asarray(tr[key])[:, 0]).sum(), count)
                self.assertEqual(len(tr["close_points"]), 7)
                live = n.report()["targets"][1]
                self.assertIs(live["reanchored"], anchor)
                xyz = [live[k] for k in "xyz"]
                np.testing.assert_allclose(xyz, [2.8, 6.0, 0.4], atol=1e-12, rtol=0)
                if reason == "all_targets_found":
                    f.add(n, 3, x=3.4, start=55.0, depth=1.4, count=7)
                else:
                    f.add(n, 4, x=6.0, start=55.0, count=1)
                Autopilot.finish(n, reason)
                self.assertTrue(
                    all(m.action == Marker.ADD for m in n.markers.publish.call_args.args[0].markers)
                )
                rows, submitted, events, rviz = read_outputs(n)
                ids = [1, 2] + ([3] if reason == "all_targets_found" else [4] if enabled else [])
                self.assertEqual([s[0] for s in submitted], ids)
                self.assertEqual(submitted[1], (2, *xyz[:2]))
                self.assertTrue(rows[1]["confirmed"])
                self.assertIs(rows[1]["reanchored"], anchor)
                self.assertEqual(rows[1]["transform_used"], live["transform_used"])
                self.assertEqual([rows[1][k] for k in "xyz"], xyz)
                self.assertEqual((rows[1]["observations"], rows[1]["quality_observations"]), (60, 60))
                self.assertEqual(
                    [e["id"] for e in events if e["event"] == "target_confirmed"],
                    [t["id"] for t in rows if t["confirmed"]],
                )
                for ns in ("targets", "labels"):
                    self.assertEqual(rviz[2, ns][2:5], (Marker.ADD, *xyz[:2]))
                self.assertEqual(len(tr["close_points"]), 7)

    def test_confirmed_estimator_sources_and_recovery(self):
        # Only one buffer supplies a usable position. Exercise the actual selector,
        # including the cleaned median when the original median is non-finite.
        for prefix in ("still_close_", "close_", "clean_quality_", "quality_", "point_", "recovery"):
            with tempfile.TemporaryDirectory() as folder:
                n = terminal(
                    Path(folder),
                    [row(2, confirmed=True, x=math.nan, observations=60, quality_observations=60)],
                )
                n.irls_marker_fusion = prefix != "recovery"
                n.close_range_fusion_m, n.close_range_min_samples, n.close_fusion_max_w = 1.25, 4, 0.4
                tr = n.tracks[2]
                xyz = [2.8, 6.0, 0.4]
                if prefix == "recovery":
                    tr["points"][-1] = xyz
                    self.assertFalse(np.isfinite(n.point_estimate(tr)).all())
                else:
                    tr["points" if prefix == "point_" else prefix + "points"] = [xyz] * 7
                    tr[prefix + "ranges"] = [0.8] * 7
                    np.testing.assert_allclose(n.point_estimate(tr), xyz, atol=1e-12, rtol=0)
                n.finish("timeout")
                rows, submitted, _, rviz = read_outputs(n)
                self.assertEqual([s[0] for s in submitted], [2], prefix)
                np.testing.assert_allclose([rows[0][k] for k in "xyz"], xyz, atol=1e-12, rtol=0)
                self.assertEqual(rviz[2, "targets"][2], Marker.ADD)
                self.assertEqual(rviz[2, "labels"][2], Marker.ADD)

    def test_confirmed_slot_survives_irrecoverable_samples(self):
        with tempfile.TemporaryDirectory() as folder:
            n = terminal(
                Path(folder),
                [
                    row(1, confirmed=True, x=math.nan),
                    row(2, confirmed=True, closest_m=math.inf),
                    row(3),
                    row(4),
                ],
            )
            n.finish("timeout")
            rows, submitted, _, rviz = read_outputs(n)
            self.assertEqual([s[0] for s in submitted], [2, 3])
            self.assertIsNone(rows[0]["closest_m"])
            self.assertIn((2, "labels"), rviz)
            self.assertTrue(n.tracks[1]["confirmed"])
            self.assertNotIn((1, "labels"), rviz)

    def test_confirmed_padding_matches_legacy_preview(self):
        for mid, shape, r, c, x, y in (
            (178, (402, 246), 403, 83, 398, 58),
            (531, (411, 261), -1, 180, 786, 1710),
        ):
            data = (np.zeros(shape, np.int8), 0.05, [0.0, 0.0, 0.0])
            t = row(mid, x=(c + 0.5) * 0.05, y=(r + 0.5) * 0.05, confirmed=True)
            image = annotated_map_image(*data, [t], strict=True)
            np.testing.assert_array_equal(image, annotated_map_image(*data, [t]))
            self.assertEqual(image[y, x].tolist(), [35, 160, 35])
            self.assertTrue(np.any(np.all(image[y - 32 : y, x + 8 : x + 110] == [25, 105, 25], axis=2)))
            t.update(confirmed=False, timeout_promoted=True)
            np.testing.assert_array_equal(
                annotated_map_image(*data, [t], strict=True), annotated_map_image(*data, [])
            )

    @unittest.skipUnless(REPLAY, "requires the T26 offline fixtures")
    def test_rviz_retracts_both_namespaces(self):
        import fixtures as f

        with tempfile.TemporaryDirectory() as folder:
            n = self.observation_node(folder, True, True)
            f.add(n, 5, x=5.0, count=5)
            n.report()
            self.assertFalse(n.tracks[5]["confirmed"])
            f.add(n, 5, x=math.nan, start=20.0, quality=False, count=1)
            f.add(n, 4, x=6.0, start=25.0, count=1)
            Autopilot.finish(n, "timeout")
            first, last = [call.args[0].markers for call in n.markers.publish.call_args_list]
            keys = {(5, "targets"), (5, "labels")}
            self.assertEqual({(m.id, m.ns) for m in first if m.action == Marker.ADD}, keys)
            self.assertEqual({(m.id, m.ns) for m in last if m.action == Marker.DELETE}, keys)
            for sequence in ((first, last), (last,)):
                display = set()
                for batch in sequence:
                    for m in batch:
                        if m.action == Marker.ADD:
                            display.add((m.id, m.ns))
                        else:
                            self.assertEqual(m.action, Marker.DELETE)
                            display.discard((m.id, m.ns))
                self.assertEqual(display, {(4, "targets"), (4, "labels")})

    @unittest.skipUnless(REPLAY, "requires the T26 offline fixtures")
    def test_parent_boolean_odom_has_no_submission(self):
        import fixtures as f

        for parent, enabled, boolean in product((True, False), (False, True), (True, False)):
            with tempfile.TemporaryDirectory() as folder:
                n = self.observation_node(folder, enabled, True)
                meta = {"obs_odom_xyz": [boolean, 6.0, 0.4], "quiet_zone_passed": True, "minimum_edge_px": 32}
                msg = NS(markers=[f.message(27, 10.0, [5.0, 6.0, 0.4], meta)])
                if parent:
                    Autopilot.observations(n, msg)
                else:
                    n.observations(msg)
                x = float(boolean) if parent else 5.0
                self.assertEqual(n.tracks[27]["odom_points"][0][0], x)
                self.assertEqual(n.report()["targets"][0]["x"], x)
                Autopilot.finish(n, "timeout")
                rows, submitted, _, _ = read_outputs(n)
                self.assertEqual(submitted, [(27, 5.0, 6.0)] if enabled and not parent else [])
                if parent and enabled:
                    self.assertFalse(rows)
                    self.assertEqual(
                        strict_json((n.out / "mission.json").read_text())["target_diagnostics"],
                        [{"id": 27, "field": "obs_odom_xyz"}],
                    )

    @unittest.skipUnless(REPLAY, "requires the T26 offline fixtures")
    def test_parent_boolean_odom_confirmed_first_estimate(self):
        import fixtures as f

        for boolean, bad in product((False, True), (7, 4, 3, 1, 0)):
            with tempfile.TemporaryDirectory() as folder:
                n = self.observation_node(folder, True, True)
                n.cam = np.zeros(2)
                n.close_range_fusion_m, n.close_range_min_samples = 1.25, 4
                n._robot_still_for_fusion, n._robot_odom_w = True, 0.0
                xyz = [1.2, 0.25, 0.4]
                for i in range(7):
                    x = boolean if i >= 7 - bad else xyz[0]
                    meta = {"obs_odom_xyz": [x, *xyz[1:]], "quiet_zone_passed": True, "minimum_edge_px": 32}
                    Autopilot.observations(n, NS(markers=[f.message(27, 10.0 + i * 0.45, xyz, meta)]))
                tr = n.tracks[27]
                self.assertTrue(tr["confirmed"])
                self.assertEqual(tr["odom_points"][-1][0], float(x))
                Autopilot.finish(n, "timeout")
                rows, submitted, events, rviz = read_outputs(n)
                self.assertEqual([r[0] for r in submitted], [27])
                self.assertAlmostEqual(submitted[0][1], 1.2)
                self.assertIs(rows[0]["reanchored"], bad == 0)
                np.testing.assert_allclose(rows[0]["odom_xyz"], xyz, atol=1e-12, rtol=0)
                self.assertEqual((rows[0]["observations"], rows[0]["quality_observations"]), (7, 7))
                np.testing.assert_allclose([rows[0][k] for k in "xyz"], xyz, atol=1e-12, rtol=0)
                for name in ("close_points", "still_close_points"):
                    self.assertEqual(len(tr[name]), 7)
                    self.assertEqual(len(tr["odom_" + name]), 7)
                for ns in ("targets", "labels"):
                    self.assertAlmostEqual(rviz[27, ns][3], 1.2)
                self.assertFalse(any(e["event"] == "timeout_candidate_promoted" for e in events))

    @unittest.skipUnless(REPLAY, "requires the T26 offline fixtures")
    def test_abort_and_timeout_remember_image_failure(self):
        import fixtures as f

        for timeout, name in product((False, True), ("map.pgm", "map_with_markers.png", None)):
            with tempfile.TemporaryDirectory() as folder:
                n = self.observation_node(folder, True, True)
                # Exercise DemoAutopilot.finish and its real parent stop and file writers.
                n.furniture_dwell = n.bump_walls = n.room = n.room_reg = n.batch = n.marker_hints = None
                n.seen_face, n.view_exhausted = {}, {}
                n.depth_skipped_blur = n.goals_lost = n.goals_rejected = n.late_cancelled = 0
                n.nav_outages = n.nav_down_total = n.abort_snapshots = n.scan_repositions = 0
                n.clearance_relaxed = n.room_rejected = n.recoveries = n.bump_recoveries = 0
                n.unblocks = n.no_progress = n.idle_escapes = n.raised_skipped_views = 0
                n.scan_w = n.blur_w = n.seen_range = n.seen_edge = n.scan_clearance = 0
                n.virtual_clearance = n.view_rules = n.face_bins = n.strike_limit = 0
                n.seen_min_distance = n._novel_min_distance = n.scan_half_fov = lambda: 0.0
                f.add(n, 4, x=6.0, count=1)
                if name:
                    (n.out / name).mkdir()
                if timeout:
                    n.last_clock, n.t = 599.0, 601.0
                    Autopilot.tick(n)
                for _ in range(2):
                    response = n.abort_service(None, NS())
                    self.assertIs(response.success, name is None)
                    if name:
                        self.assertIn(name, response.message)
                        self.assertIn("fail", response.message.lower())
                    else:
                        self.assertEqual(response.message, "Stopped and saved current results")
                n.stop.publish.assert_called_once()
                n.velocity.publish.assert_called_once()
                self.assertEqual(getattr(n, "_failed_submission_image", None), name)
                self.assertEqual(
                    next(e["reason"] for e in n.events if e["event"] == "finished"),
                    "timeout" if timeout else "aborted",
                )
                kinds = [e["event"] for e in n.events]
                self.assertEqual(kinds.count("finished"), 1)
                self.assertEqual(kinds.count("submission_image_write_failed"), int(name is not None))
                self.assertEqual(kinds.count("timeout_candidate_promoted"), int(name is None))
        for failure in (OSError("storage unavailable"), cv2.error("codec error")):
            with tempfile.TemporaryDirectory() as folder, patch.object(cv2, "imwrite", side_effect=failure):
                n = terminal(Path(folder), [row()])
                for _ in range(2):
                    response = n.abort_service(None, NS())
                    self.assertFalse(response.success)
                    self.assertIn("map.pgm", response.message)
                self.assertEqual(
                    [e["event"] for e in n.events], ["finished", "submission_image_write_failed"]
                )
        with tempfile.TemporaryDirectory() as folder:
            n = terminal(Path(folder), [row()])
            (n.out / "markers.csv").mkdir()
            with self.assertRaises(IsADirectoryError):
                n.abort_service(None, NS())

    def test_nonfinite_limit_and_event_after_outputs(self):
        for limit in (math.nan, math.inf, -math.inf, 600.0):
            with tempfile.TemporaryDirectory() as folder:
                n = terminal(Path(folder), [row()])
                n.limit = limit
                n.navigation_readiness.states = {"state": math.nan}
                write = n.event

                def event(kind, node=n, original=write, **fields):
                    if kind == "timeout_candidate_promoted":
                        node.status_pub.publish.assert_called_once()
                        node.markers.publish.assert_called_once()
                        for name in ("markers.csv", "mission.json", "markers.json", "map_with_markers.png"):
                            self.assertTrue((node.out / name).is_file())
                    original(kind, **fields)

                n.event = event
                n.finish("aborted")
                rows, submitted, events, rviz = read_outputs(n)
                check_promoted(n, rows[0], events[1], rviz, "aborted")
                self.assertEqual(submitted, [(723, 1.0, 1.0)])
                report = strict_json((n.out / "mission.json").read_text())
                self.assertEqual(report["time_limit_sec"], 600.0 if math.isfinite(limit) else None)
                self.assertIsNone(report["navigation_states"])
                self.assertEqual(len(events), 2)
        with tempfile.TemporaryDirectory() as folder:
            n = terminal(Path(folder), [row()])
            n.now = lambda: math.nan
            n.finish("aborted")
            _, submitted, events, _ = read_outputs(n)
            self.assertEqual(submitted, [(723, 1.0, 1.0)])
            self.assertEqual([e["time"] for e in events], [None, None])
            self.assertIsNone(strict_json((n.out / "mission.json").read_text())["elapsed_sec"])

    def test_imwrite_false_cannot_emit_promotion(self):
        for name, reason in product(("map.pgm", "map_with_markers.png"), ("timeout", "aborted")):
            with tempfile.TemporaryDirectory() as folder:
                n = terminal(Path(folder), [row()])
                # OpenCV returns False for a directory at a valid output filename.
                (n.out / name).mkdir()
                with self.assertRaisesRegex(OSError, name):
                    n.finish(reason)
                events = [strict_json(line) for line in (n.out / "events.jsonl").read_text().splitlines()]
                self.assertEqual(events, n.events)
                self.assertEqual([e["event"] for e in events], ["finished", "submission_image_write_failed"])
                self.assertEqual((events[1]["file"], events[1]["reason"]), (name, reason))
                n.get_logger().error.assert_called_once()
                self.assertIn(name, n.get_logger().error.call_args.args[0])
                if name.endswith(".png"):
                    self.assertTrue((n.out / "map.pgm").is_file())

    def test_failed_write_or_publish_cannot_emit_promotion(self):
        for failure in ("csv", "rviz"):
            with tempfile.TemporaryDirectory() as folder:
                n = terminal(Path(folder), [row()])
                if failure == "csv":
                    (n.out / "markers.csv").mkdir()
                else:
                    n.markers.publish.side_effect = OSError("publisher unavailable")
                with self.assertRaises(OSError):
                    n.finish("aborted")
                self.assertEqual([e["event"] for e in n.events], ["finished"])


class Equivalence(unittest.TestCase):
    def test_opt_in(self):
        class Declared(Exception):
            pass

        for env, override, expected in [
            (None, None, False),
            ("0", None, False),
            ("true", None, False),
            ("1", None, True),
            ("1", False, False),
            ("0", True, True),
        ]:
            with (
                patch.dict(os.environ, {}, clear=True),
                tempfile.TemporaryDirectory() as folder,
                patch.object(Autopilot.__base__, "__init__", return_value=None),
            ):
                n = Autopilot.__new__(Autopilot)
                n.get_parameter = Mock(side_effect=[NS(value=folder), NS(value=600.0), NS(value=3), Declared])
                n.declare_parameter = Mock(
                    side_effect=lambda key, default, value=override: NS(
                        value=default if value is None else value
                    )
                )
                if env is not None:
                    os.environ["TB4_TIMEOUT_PROMOTE_CANDIDATES"] = env
                with self.assertRaises(Declared):
                    n.__init__()
                n.declare_parameter.assert_called_with("timeout_promote_candidates", env == "1")
                self.assertIs(n.timeout_promote_candidates, expected)

    @staticmethod
    def promotion_off(tree, path, removed):
        from v45_off import V46Off

        tree = V46Off().visit(tree)
        guard = "getattr(self, 'timeout_promote_candidates', False) is True"
        clock_guard = ast.unparse(
            ast.parse(
                guard + " and getattr(self, 'finished', False) and not _finite_marker_number(data['time'])",
                mode="eval",
            )
        )
        terminal_guard = ast.unparse(
            ast.parse(
                guard + " and final and self.finished and reason in ('timeout', 'aborted')", mode="eval"
            )
        )

        class Normalize(ast.NodeTransformer):
            def visit_Call(self, n):
                if ast.unparse(n.func) == "self._finish_from_callback":
                    # Only inline the verified OFF pass-through below, at these five sites.
                    removed.append(("callback", ast.literal_eval(n.args[0])))
                    n.func.attr = "finish"
                return self.generic_visit(n)

            def visit_FunctionDef(self, n):
                if n.name == "_finish_from_callback":
                    self.generic_visit(n)
                    expected = ast.parse(
                        "def _finish_from_callback(self, reason):\n"
                        "    try: self.finish(reason)\n"
                        "    except OSError as exc: raise"
                    ).body[0]
                    assert ast.dump(n) == ast.dump(expected)
                    removed.append(n.name)
                    return None
                if n.name in (
                    "_finite_marker_number",
                    "_valid_marker_xyz",
                    "_boolean_odom_sample",
                    "_final_track_issue",
                    "_confirmed_report_inputs",
                    "_aligned_odom_retry",
                    "_confirmed_report_estimate",
                    "_final_tracks",
                    "_sanitize_report_metadata",
                    "_write_submission_image",
                    "_timeout_rank",
                    "_timeout_candidates",
                    "marker_preview_pixel",
                ):
                    removed.append(n.name)
                    return None
                if n.name in ("report", "annotated_map_image"):
                    arg = "final" if n.name == "report" else "strict"
                    assert [a.arg for a in n.args.kwonlyargs] == [arg] and ast.literal_eval(
                        n.args.kw_defaults[0]
                    ) is False
                    n.args.kwonlyargs.clear()
                    n.args.kw_defaults.clear()
                return self.generic_visit(n)

            def visit_Import(self, n):
                if path == APP and ast.unparse(n) == "import os":
                    removed.append("os")
                    return None
                return n

            def visit_Assign(self, n):
                if ast.unparse(n) == ast.unparse(ast.parse("final = final and self.finished and " + guard)):
                    removed.append("final_flag")
                    return None
                if ast.unparse(n.targets[0]) == "self.timeout_promote_candidates":
                    removed.append("param")
                    return None
                return self.generic_visit(n)

            def visit_IfExp(self, n):
                if ast.unparse(n) == "report_tracks if final else self.tracks.items()":
                    removed.append("raw")
                    return n.orelse
                return self.generic_visit(n)

            def visit_keyword(self, n):
                if n.arg == "allow_nan" and ast.unparse(n.value) in (
                    "not final",
                    guard.replace("is True", "is not True"),
                ):
                    removed.append("json_default")
                    return None
                if n.arg == "strict" and ast.unparse(n.value) == guard:
                    removed.append("strict_default")
                    return None
                return self.generic_visit(n)

            def visit_If(self, n):
                test = ast.unparse(n.test)
                if test == guard + " and any((isinstance(v, bool) for v in raw_odom))":
                    removed.append("raw_odom")
                    return n.orelse
                if test in (
                    guard,
                    clock_guard,
                    terminal_guard,
                    "strict or target.get('timeout_promoted') is True",
                ):
                    removed.append(test)
                    return n.orelse
                if test == "final" or (
                    isinstance(n.test, ast.BoolOp)
                    and isinstance(n.test.op, ast.And)
                    and ast.unparse(n.test.values[0]) == "final"
                ):
                    removed.append("final")
                    return self.generic_visit(n).orelse
                # Final is only passed by the enabled finish branch. The new key
                # is never present in a fresh OFF report, including its PNG input.
                if (
                    test
                    == "t['observations'] < 5 and t.get('timeout_promoted') is not True and (not (final and t['confirmed']))"
                ):
                    removed.append("display")
                    n.test = n.test.values[0]
                return self.generic_visit(n)

        return Normalize().visit(tree), guard, clock_guard, terminal_guard

    def test_full_normalized_off(self):
        from test_field_v44_coord10cm import Equivalence as Depth
        from test_teardown_auto import AutoStopOff
        from v45_off import V45Off

        for rev in (S3, C):
            removed = []
            for path in (APP, CORE, DEMO, PULLS):
                tree = ast.parse((ROOT / path).read_bytes())
                if path in (APP, CORE):
                    tree, guard, clock_guard, terminal_guard = self.promotion_off(tree, path, removed)
                    if path == APP:
                        tree = Depth.depth_off(self, tree)
                else:
                    if path == DEMO:
                        tree = AutoStopOff().visit(V45Off().visit(tree))
                    if rev == C:
                        tree = Off().visit(tree)
                self.assertTrue(ast.dump(tree) == ast.dump(ast.parse(pinned(rev, path))), (path, rev))
            self.assertEqual(
                removed,
                [
                    "os",
                    "_finite_marker_number",
                    "_valid_marker_xyz",
                    "_boolean_odom_sample",
                    "_final_track_issue",
                    "_confirmed_report_inputs",
                    "_aligned_odom_retry",
                    "_confirmed_report_estimate",
                    "_final_tracks",
                    "_sanitize_report_metadata",
                    "_write_submission_image",
                    "_timeout_rank",
                    "_timeout_candidates",
                    "param",
                    clock_guard,
                    guard,
                    "_finish_from_callback",
                    ("callback", "aborted"),
                    guard,
                    "raw_odom",
                    "final_flag",
                    "final",
                    "raw",
                    "final",
                    "final",
                    "final",
                    "final",
                    "final",
                    "final",
                    "final",
                    terminal_guard,
                    "final",
                    "final",
                    "json_default",
                    "json_default",
                    "display",
                    guard,
                    guard,
                    guard,
                    guard,
                    "json_default",
                    guard,
                    "strict_default",
                    guard,
                    guard,
                    ("callback", "clock_stalled"),
                    ("callback", "timeout"),
                    ("callback", "timeout"),
                    ("callback", "all_targets_found"),
                    "marker_preview_pixel",
                    "strict or target.get('timeout_promoted') is True",
                ],
            )

    def test_off_finishes_match_both_parents(self):
        rows = [row(1, confirmed=True, observations=8, x=4.0), row(17, observations=5, x=2.0), row()]
        for rev in (S3, C):
            base = load_revision(rev)
            for reason in ("timeout", "aborted", "all_targets_found"):
                results = []
                for cls, modules in ((base.Autopilot, {"osp_tb4.core": base.pinned_core}), (Autopilot, {})):
                    with tempfile.TemporaryDirectory() as folder, patch.dict(sys.modules, modules):
                        n = terminal(Path(folder), rows, False, cls=cls)
                        n.finish(reason)
                        results.append(
                            (
                                read_outputs(n),
                                {p.name: p.read_bytes() for p in n.out.iterdir() if p.suffix != ".npz"},
                            )
                        )
                self.assertEqual(*results)

    @unittest.skipUnless(REPLAY, "offline ROS message fixtures supplied by T26_REPLAY")
    def test_first_departure(self):
        import fixtures as f

        def first(mod, flags, enabled):
            n = f.record(f.wire(f.scene(mod, False)))
            if flags is not None:
                for flag, b in zip(sorted(f.switches), flags, strict=True):
                    setattr(n, flag, b)
                n._stale, n._retraced, n._l1_relaxed = {}, set(), set()
            if enabled is not None:
                n.timeout_promote_candidates = enabled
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
                    f.feed(n, 42, t, [5.0, 6.0, 0.9], {"size_m": 0.19, "depth_z_m": 3.0}, n.cam)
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
            for enabled in (False, True):
                self.assertEqual(first(demo, flags, enabled), ref, (flags, enabled))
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

    core = load(CORE, "t26_core")
    with patch.dict(sys.modules, {"osp_tb4.core": core}):
        parent = load(APP, "t26_parent")
    ledger = load(PULLS, "t26_pulls")
    with (
        patch.object(autopilot_package, "autopilot", parent),
        patch.dict(sys.modules, {"autopilot_package.autopilot": parent, "marker_pulls": ledger}),
    ):
        mod = load(DEMO, "t26_demo")
    assert mod.Autopilot is parent.Autopilot
    mod.pinned_core = core
    return mod
