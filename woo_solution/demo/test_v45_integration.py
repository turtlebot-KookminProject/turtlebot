"""Exercise the unified final-report path with ROS transports replaced by offline doubles."""

import json
import math
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import mac_snapshot
import numpy as np
import pytest
import test_field_v44_coord10cm as depth
import test_field_v44_timeout_promote as promote
from autopilot_package.autopilot import Autopilot, Marker, TransformException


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


@pytest.mark.parametrize("observations", [1, 5])
def test_default_finish_keeps_ordinary_observations_out_of_submission(run, observations):
    n = final_node(run, "all_targets_found", k=0.0, enabled=False)
    for key in ("points", "odom_points"):
        n.tracks[28][key] = n.tracks[28][key][:observations]
    n.finish("all_targets_found")
    rows, csv, events, _ = promote.read_outputs(n)
    (ordinary,) = (r for r in rows if not r["confirmed"])
    assert ordinary["id"] == 28 and ordinary["observations"] == observations
    assert all("timeout_promoted" not in r for r in rows)
    assert not any(e["event"] == "timeout_candidate_promoted" for e in events)
    assert [mid for mid, *_ in csv] == [27, 31, 32]
    check_snapshot(n, {mid: (x, y) for mid, x, y in csv}, set())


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


@pytest.mark.parametrize("reason", ["timeout", "aborted"])
def test_current_rays_without_map_transform_keep_stored_estimate(run, reason):
    n = final_node(run, reason)
    n.tf.lookup_transform.side_effect = TransformException("missing")
    n._report_depth_estimates = Mock(wraps=n._report_depth_estimates)
    n.finish(reason)
    n._report_depth_estimates.assert_not_called()
    rows, csv, _, _ = promote.read_outputs(n)
    assert rows[0]["transform_used"] == "stored_map_fallback" and not rows[0]["reanchored"]
    assert csv[0] == pytest.approx((27, 2.0, 1.0))
    assert [mid for mid, *_ in csv] == [27, 28]
    check_snapshot(n, {mid: (x, y) for mid, x, y in csv}, {28})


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


def confirmed_history(run, *, irls, enabled=True, k=0.0, seventh=None, valid_after_rollover=None):
    """Observe ID 27 through the parent callback, including independent map/odom failures."""
    import fixtures as f

    n = promote.FinalPreservation.observation_node(run, enabled, True)
    depth.configure(n, report_depth_inv_bias_k=k)
    n.irls_marker_fusion = irls
    n.cam = np.zeros(2)
    n.close_range_fusion_m, n.close_range_min_samples = 1.25, 4
    n._robot_still_for_fusion, n._robot_odom_w = True, 0.0
    n.grid_info = lambda: (n.grid, 0.1, [0.0, 0.0, 0.0])
    n.tf = NS(lookup_transform=Mock(return_value=depth.tf(depth.IDENTITY)))
    xyz = [1.2, 0.25, 0.4]
    for i in range(7 if valid_after_rollover is None else 67):
        t = 10.0 + i * 0.45
        pose = xyz if i < 7 else [math.nan, *xyz[1:]]
        meta = {"quiet_zone_passed": True, "minimum_edge_px": 32}
        if k and i < 4:
            meta.update(depth.sample(0.4, round(t * 1e9), ([1.0, 0.35, 0.0], depth.IDENTITY[1])))
        if i == 6 and seventh is not None:
            meta["obs_odom_xyz"] = [seventh, *xyz[1:]]
        elif i < 7 or i - 7 < valid_after_rollover:
            meta["obs_odom_xyz"] = xyz
        # Missing odometry falls back to the raw pose, including its invalid X.
        Autopilot.observations(n, NS(markers=[f.message(27, t, pose, meta)]))
    tr = n.tracks[27]
    assert tr["confirmed"] and len(tr["close_points"]) == 7
    assert len(tr.get(depth.BUFFER, ())) == (4 if k else 0)
    if seventh is not None:
        assert tr["odom_points"][6][0] == float(seventh)
    if valid_after_rollover is not None:
        for key in ("points", "quality_points"):
            assert len(tr[key]) == len(tr["odom_" + key]) == 60
            assert np.isnan(np.asarray(tr[key])[:, 0]).all()
            x = np.asarray(tr["odom_" + key])[:, 0]
            assert np.count_nonzero(x == xyz[0]) == valid_after_rollover
            assert np.count_nonzero(np.isnan(x)) == 60 - valid_after_rollover
    return n


def sample_buffers(tr):
    """Byte comparisons include NaN positions, per-sample weights and the separate ray buffer."""
    arrays = {key: np.asarray(v) for key, v in tr.items() if key.endswith(("points", "ranges", "reproj", "stamps"))}
    arrays[depth.BUFFER] = np.asarray([[z, *p] for z, p in tr.get(depth.BUFFER, ())])
    return {key: (v.dtype, v.shape, v.tobytes()) for key, v in arrays.items()}


def check_confirmed_finish(n, reason, xyz, ray_calls):
    buffers = {mid: sample_buffers(tr) for mid, tr in n.tracks.items()}
    count = len(n.tracks[27]["points"])
    n._report_depth_estimates = Mock(wraps=n._report_depth_estimates)
    Autopilot.finish(n, reason)
    n.tf.lookup_transform.assert_called_once()
    assert n._report_depth_estimates.call_count == ray_calls
    assert buffers == {mid: sample_buffers(tr) for mid, tr in n.tracks.items()}
    rows, csv, events, rviz = promote.read_outputs(n)
    assert [e["id"] for e in events if e["event"] == "target_confirmed"] == [27]
    assert [e["reason"] for e in events if e["event"] == "finished"] == [reason]
    assert not any(e["event"] == "timeout_candidate_promoted" for e in events)
    (row,) = rows
    assert row["id"] == 27 and row["confirmed"] is True and "timeout_promoted" not in row
    assert row["reanchored"] and row["transform_used"] == "latest_map_to_odom"
    assert row["observations"] == row["quality_observations"] == count
    assert [row[axis] for axis in "xyz"] == pytest.approx(xyz, abs=1e-12)
    assert row["odom_xyz"] == pytest.approx(xyz, abs=1e-12)
    assert csv == [(27, row["x"], row["y"])]
    for ns in ("targets", "labels"):
        assert rviz[27, ns][1:5] == ("map", Marker.ADD, row["x"], row["y"])
    check_snapshot(n, {27: xyz[:2]}, set())
    return row, csv, rviz


@pytest.mark.parametrize("reason", ["timeout", "aborted"])
@pytest.mark.parametrize("irls", [False, True], ids=["median", "irls"])
@pytest.mark.parametrize("enabled", [False, True], ids=["depth_only", "depth_and_promotion"])
@pytest.mark.parametrize("damage", ["clean", "nan_rollover", False, True])
def test_current_rays_survive_failed_or_fallback_estimate(run, reason, irls, enabled, damage):
    """T27-P2-B. Four valid rays have priority even when the ordinary estimate cannot re-anchor."""
    n = confirmed_history(
        run, irls=irls, enabled=enabled, k=0.06,
        seventh=damage if isinstance(damage, bool) else None,
        valid_after_rollover=0 if damage == "nan_rollover" else None,
    )
    # Optical (0.2, -0.1, 0.4) / 1.024, then camera translation (1.0, 0.35, 0.0).
    check_confirmed_finish(n, reason, (1.1953125, 0.25234375, 0.390625), ray_calls=1)


@pytest.mark.parametrize("reason", ["timeout", "aborted"])
@pytest.mark.parametrize("irls", [False, True], ids=["median", "irls"])
def test_valid_odom_retry_is_independent_of_other_marker_boolean(tmp_path, reason, irls):
    """T27-P2-C. Keep the same 59 good odom samples for ID 27 with or without a corrupt ID 89."""
    import fixtures as f

    results = []
    for other in (None, False, True):
        run = tmp_path / str(other) / "20261214_112233"
        run.mkdir(parents=True)
        (run.parent / "current").symlink_to(run)
        n = confirmed_history(run, irls=irls, valid_after_rollover=59)
        if other is not None:
            meta = {"obs_odom_xyz": [other, 1.0, 0.4], "minimum_edge_px": 32, "quiet_zone_passed": True}
            Autopilot.observations(n, NS(markers=[f.message(89, 42.0, [3.0, 1.0, 0.4], meta)]))
            assert not n.tracks[89]["confirmed"]
            assert id(n.tracks[89]["odom_points"][0]) in n._boolean_odom_samples
        inputs = sample_buffers(n.tracks[27])
        outputs = check_confirmed_finish(n, reason, (1.2, 0.25, 0.4), ray_calls=0)
        results.append((inputs, outputs))
    assert results[0] == results[1] == results[2]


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


@pytest.mark.parametrize("cpp, promote_candidates", [(None, None), ("0", "1"), ("1", "0")])
def test_v45_all_arm_source(cpp, promote_candidates):
    env = {
        "PATH": os.environ["PATH"],
        "TB4_RGB_RES": "720",
        "TB4_RESEARCH_PROFILE": "R720ShortLocalNearPublishedGuard",
    }
    if cpp is not None:
        env["TB4_CPP_VIS"] = cpp
    if promote_candidates is not None:
        env["TB4_TIMEOUT_PROMOTE_CANDIDATES"] = promote_candidates
    script = r"""
        source ./improved_profile.bash 2>/dev/null
        source ./field_arm_v45_all.bash
        printf '%s\n' "$TB4_FIELD_ARM_NAME" "$TB4_AUTOPILOT_PARAMS" "$TB4_CPP_VIS" \
            "$TB4_TIMEOUT_PROMOTE_CANDIDATES" "$TB4_ROBOT_RADIUS" "$TB4_INFLATION_RADIUS" \
            "$TB4_RGB_RES" "$TB4_RESEARCH_PROFILE" "${TB4_IMPROVED_RUN[*]}"
    """
    result = subprocess.run(
        ["bash", "-ec", script], cwd=Path(__file__).resolve().parent, env=env,
        check=True, capture_output=True, text=True, timeout=10,
    )
    name, raw, vis, promotion, radius, inflation, rgb, profile, args = result.stdout.splitlines()
    assert name == "cand_hc_combo_v113_clean_rp40_v45_all"
    assert len(result.stderr.splitlines()) == 1 and name in result.stderr
    assert (vis, promotion) == (cpp or "1", promote_candidates or "1")
    assert (radius, inflation, rgb, profile) == ("0.22", "0.40", "720", env["TB4_RESEARCH_PROFILE"])
    assert "--max-w 0.40 --scan-w 0.40" in args
    params = json.loads(raw)
    for switch in (
        "track_dead_far_reseed", "pull_preempt_refund", "stale_far_retrace", "toohigh_near_only",
        "flex_hop_bounds", "flex_idle_coverage", "motion_published_retry", "motion_exposure_sync",
        "motion_wiener_gray",
    ):
        assert params[switch] is True
    assert params["timeout_promote_candidates"] is (promotion == "1")
    assert params["marker_hints"] is False
    assert params["report_depth_inv_bias_k"] == 0.0573
    assert params["motion_exposure_sec"] == 0.010
    assert params["nflb_local_escape_streak"] == 5


def test_v45_arm_selector_offline(tmp_path):
    subprocess.run(
        ["bash", "test_field_arm.bash"], cwd=Path(__file__).resolve().parent,
        env={"PATH": os.environ["PATH"], "TMPDIR": str(tmp_path)}, check=True, timeout=30,
    )
