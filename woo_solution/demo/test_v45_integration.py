"""Exercise the unified final-report path with ROS transports replaced by offline doubles."""

import json
import math
from types import SimpleNamespace as NS
from unittest.mock import Mock

import mac_snapshot
import numpy as np
import pytest
import test_field_v44_coord10cm as depth
import test_field_v44_timeout_promote as promote
from autopilot_package.autopilot import Autopilot, Marker


@pytest.fixture
def run(tmp_path):
    current = tmp_path / "20261214_112233"
    current.mkdir()
    (tmp_path / "current").symlink_to(current)
    return current


def final_node(run, reason, k=0.06, enabled=True):
    rows = [
        promote.row(27, confirmed=True, observations=7, x=2.0, z=0.6),
        promote.row(28, x=4.0, y=2.0, z=0.4, observations=5),
    ]
    if reason == "all_targets_found":
        rows.extend(promote.row(mid, confirmed=True, observations=7, x=x) for mid, x in ((31, 5.0), (32, 6.0)))
    elif enabled:
        # Neither an invalid point nor a failed snap can fill the remaining slot.
        rows.extend((promote.row(29, x=math.nan), promote.row(30, x=120.0)))
    n = depth.configure(promote.terminal(run, rows, enabled), report_depth_inv_bias_k=k)
    n.track_odom_reanchor = True
    n.tf = NS(lookup_transform=Mock(return_value=depth.tf(([0.15, 0.25, 0.0], depth.IDENTITY[1]))))
    for mid, track in n.tracks.items():
        for key in ("points", "quality_points"):
            track["odom_" + key] = list(track[key])
        if track["confirmed"]:
            n.event("target_confirmed", id=mid)
    if k:
        for mid in (27, 28):
            for ns in range(1, 5):
                meta = depth.sample(0.6, ns, ([1.8, 1.1, 0.0], depth.IDENTITY[1]))
                n._store_report_depth(n.tracks[mid], meta, depth.stamp(ns))
    return n


def check_snapshot(n, expected, promoted):
    data = mac_snapshot.snapshot(n.out.parent)
    cached = mac_snapshot.snapshot(n.out.parent, data["map_key"], data["log_key"])
    assert cached["map"] is None
    for result in (data, cached):
        assert result["submission"]["verified"] and result["map_source"] == "official"
        assert {m["id"] for m in result["markers"]} == set(expected)
        for m in result["markers"]:
            mid = m["id"]
            assert m["confirmed"] is (mid not in promoted)
            assert m.get("timeout_promoted", False) is (mid in promoted)
            assert [m["x"], m["y"]] == pytest.approx(expected[mid])


@pytest.mark.parametrize("reason", ["timeout", "aborted"])
@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("k", [0.0, 0.06])
def test_terminal_depth_and_promotion(run, reason, enabled, k):
    n = final_node(run, reason, k, enabled)
    n._report_depth_estimates = Mock(wraps=n._report_depth_estimates)
    n.finish(reason)
    n.finish(reason)
    n.tf.lookup_transform.assert_called_once()
    assert n._report_depth_estimates.call_count == int(bool(k))
    if k:
        assert n._report_depth_estimates.call_args.args[0] is n.tracks[27]
    rows, csv, events, rviz = promote.read_outputs(n)
    targets = {r["id"]: r for r in rows}
    # Correct the optical ray once, then add the camera and map translations.
    point = np.array([0.2, -0.1, 0.6]) / (1.0 + 0.6 * k) + [1.8, 1.1, 0.0]
    assert targets[27]["odom_xyz"] == pytest.approx(point)
    assert targets[27]["confirmed"] is True and "timeout_promoted" not in targets[27]
    expected = {27: (point[0] + 0.15, point[1] + 0.25)}
    promoted = [e for e in events if e["event"] == "timeout_candidate_promoted"]
    assert n.tracks[28]["confirmed"] is False
    if enabled:
        assert 29 not in targets and not targets[30].get("timeout_promoted")
        assert [e["id"] for e in promoted] == [28]
        promote.check_promoted(n, targets[28], promoted[0], rviz, reason)
        expected[28] = (4.15, 2.25)
    else:
        assert not promoted
    assert [mid for mid, *_ in csv] == list(expected)
    for mid, x, y in csv:
        assert (x, y) == pytest.approx(expected[mid])
        assert (x, y) == (targets[mid]["x"], targets[mid]["y"])
        assert all(math.isfinite(targets[mid][a]) for a in "xyz")
        for ns in ("targets", "labels"):
            assert rviz[mid, ns][1:5] == ("map", Marker.ADD, x, y)
    check_snapshot(n, expected, {28} if enabled else set())


def test_all_targets_found_never_submits_candidates(run):
    n = final_node(run, "all_targets_found")
    n.report()
    n.finish("all_targets_found")
    rows, csv, events, rviz = promote.read_outputs(n)
    assert [r["id"] for r in rows] == [27, 31, 32]
    assert all(r["confirmed"] is True and "timeout_promoted" not in r for r in rows)
    assert all(e["event"] != "timeout_candidate_promoted" for e in events)
    assert [mid for mid, *_ in csv] == [27, 31, 32]
    for ns in ("targets", "labels"):
        assert rviz[28, ns][2] == Marker.DELETE
    check_snapshot(n, {mid: (x, y) for mid, x, y in csv}, set())


def test_promotion_cannot_restore_stale_depth_or_overwrite_confirmation(run):
    n = final_node(run, "aborted")
    tr = n.tracks[27]
    n._reset_r1_fallback_state(tr)
    assert depth.BUFFER not in tr
    for ns in range(5, 8):
        n._store_report_depth(tr, depth.sample(0.25, ns), depth.stamp(ns))
    n.finish("aborted")
    rows, csv, events, _ = promote.read_outputs(n)
    assert [mid for mid, *_ in csv] == [27, 28]
    assert csv[0][1:] == pytest.approx((2.15, 1.25))
    assert csv[1][1:] == pytest.approx((4.15, 2.25))
    assert rows[0]["confirmed"] and len(tr[depth.BUFFER]) == 3
    assert [e["id"] for e in events if e["event"] == "timeout_candidate_promoted"] == [28]


@pytest.mark.parametrize("reason", ["timeout", "aborted"])
@pytest.mark.parametrize("boolean", [True, False])
@pytest.mark.parametrize("bad_index", [6, 66])
def test_boolean_odom_with_rollover_retains_confirmed_rows(run, reason, boolean, bad_index):
    """A bool in an older close sample or the newest odom sample must not suppress valid odometry."""
    import fixtures as f

    n = promote.FinalPreservation.observation_node(run, True, True)
    n.irls_marker_fusion = False
    n.cam = np.zeros(2)
    n.close_range_fusion_m, n.close_range_min_samples = 1.25, 4
    n._robot_still_for_fusion, n._robot_odom_w = True, 0.0
    n.grid_info = lambda: (n.grid, 0.1, [0.0, 0.0, 0.0])
    xyz = [1.2, 0.25, 0.4]
    for index in range(67):
        x = boolean if index == bad_index else xyz[0]
        meta = {"obs_odom_xyz": [x, *xyz[1:]], "minimum_edge_px": 32, "quiet_zone_passed": True}
        pose = xyz if index < 7 else [math.nan, *xyz[1:]]
        Autopilot.observations(n, NS(markers=[f.message(27, 10.0 + index * 0.45, pose, meta)]))
    tr = n.tracks[27]
    assert tr["confirmed"] and len(tr["close_points"]) == 7
    assert len(tr["points"]) == len(tr["quality_points"]) == 60
    assert np.isnan(np.asarray(tr["points"])[:, 0]).all()
    assert n.report()["targets"][0]["x"] == pytest.approx(xyz[0])
    buffers = {name: np.array(value) for name, value in tr.items() if name.endswith(("points", "ranges", "reproj"))}
    Autopilot.finish(n, reason)
    rows, csv, events, rviz = promote.read_outputs(n)
    assert [m["id"] for m in events if m["event"] == "target_confirmed"] == [27]
    assert [m["id"] for m in events if m["event"] == "timeout_candidate_promoted"] == []
    assert len(rows) == 1 and rows[0]["reanchored"] and rows[0]["confirmed"]
    assert rows[0]["odom_xyz"] == pytest.approx(xyz)
    assert (rows[0]["observations"], rows[0]["quality_observations"]) == (60, 60)
    assert len(csv) == 1 and csv[0] == pytest.approx((27, *xyz[:2]))
    for ns in ("targets", "labels"):
        assert rviz[27, ns][2] == Marker.ADD and rviz[27, ns][3:5] == pytest.approx(xyz[:2])
    for name, value in buffers.items():
        np.testing.assert_equal(tr[name], value)
    check_snapshot(n, {27: xyz[:2]}, set())


def test_unlogged_promotion_and_missing_confirmation_fail_after_cache_hit(run):
    n = final_node(run, "timeout")
    n.finish("timeout")
    data = mac_snapshot.snapshot(run.parent)
    assert data["submission"]["verified"]
    original = (run / "events.jsonl").read_text()
    events = [json.loads(line) for line in original.splitlines()]
    (run / "events.jsonl").write_text(
        "".join(json.dumps(e) + "\n" for e in events if e["event"] != "timeout_candidate_promoted")
    )
    rejected = mac_snapshot.snapshot(run.parent, data["map_key"], data["log_key"])
    assert not rejected["submission"]["verified"]
    (run / "events.jsonl").write_text(original)
    good = mac_snapshot.snapshot(run.parent, data["map_key"], data["log_key"])
    assert good["submission"]["verified"]
    for name in ("markers.json", "mission.json"):
        path = run / name
        report = json.loads(path.read_text())
        rows = report["targets"] if name == "mission.json" else report
        rows[:] = [r for r in rows if r["id"] != 27]
        path.write_text(json.dumps(report))
    csv = run / "markers.csv"
    csv.write_text("".join(line for line in csv.read_text().splitlines(True) if not line.startswith("27,")))
    missing = mac_snapshot.snapshot(run.parent, good["map_key"], good["log_key"])
    assert not missing["submission"]["verified"] and missing["submission"]["missing_ids"] == [27]
