"""Regression cases from the independent review of 381921d4. No ROS actions are sent."""
import json
import math
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest
import sweep_planner as sweep
from exposure_timing import ExposureTiming
from geometry_msgs.msg import PoseStamped
from scipy.spatial.transform import Rotation
from test_far_unexplored_guard import camera, frame

# Run 20261214_230344, observation_samples.jsonl:1 and exposure_timing.jsonl:1.
# Keep the integer header_ns: converting the saved decimal seconds back loses nanoseconds.
STAMP_817 = 1797257084072424993
PROCESSING_817 = 1797257084211186783
ARRIVAL_817 = 1797257084.1364806
CAM_817 = [3.269718098423105, -0.5679364416545531, 0.24962424247983506]
CAM_Q_817 = [-0.11931332527708183, -0.6958116276977563, 0.6971878216726091, 0.12465813444507552]
OPTICAL_817 = [0.9269878712848004, 0.22988002728870885, 5.623727003248774]
NORMAL_817 = [-0.912856140906187, -0.040218919416804666, -0.4062955876339397]
ODOM_817 = [0.48495011857756776, -5.542012231836945, 0.04445582514117585]
MAP_T_817 = [0.05814132036496873, -0.07367157651716091, -0.01430013005303309]
MAP_Q_817 = [0.0032401309717564283, -0.002246376758953036, -0.01758042276230493, 0.9998376788650453]


def timed_camera(tmp_path):
    n = camera()
    n.out = tmp_path
    n.marker_timing = ExposureTiming("correct")
    n.get_clock = Mock()
    n.get_clock().now().to_msg.return_value = PoseStamped().header.stamp
    return n


def reason(n):
    lines = (n.out / "exposure_timing.jsonl").read_text().splitlines()
    return json.loads(lines[-1])["reason"]


def feed_817(n, fault):
    sec, nano = divmod(STAMP_817, 10**9)
    stamp = NS(sec=sec, nanosec=nano)
    n.tf.lookup_transform.return_value = NS(
        header=NS(stamp=stamp, frame_id="map"), child_frame_id="odom",
        transform=NS(translation=NS(**dict(zip("xyz", MAP_T_817))),
                     rotation=NS(**dict(zip("xyzw", MAP_Q_817)))))
    source = {"frame": "oakd_rgb_camera_optical_frame", "rgb_ns": STAMP_817, "depth_ns": STAMP_817,
                  "camera_tf_ns": STAMP_817, "camera_tf_exact": True, "arrival_s": ARRIVAL_817,
                  "odom_camera": [CAM_817.copy(), CAM_Q_817.copy()], "xyz": OPTICAL_817.copy(), "normal": NORMAL_817.copy()}
    proc_ns = PROCESSING_817
    if fault == "zero_quaternion":
        source["odom_camera"][1] = [0.] * 4
    elif fault in ("nan_quaternion", "inf_quaternion"):
        source["odom_camera"][1][0] = math.nan if fault == "nan_quaternion" else math.inf
    elif fault == "inconsistent_pose":
        source["odom_camera"][0][0] += .4
    elif fault == "wrong_depth_stamp":
        source["depth_ns"] -= 1_500_000_000
    elif fault in ("nan_arrival", "inf_arrival"):
        source["arrival_s"] = math.nan if fault == "nan_arrival" else math.inf
    elif fault == "late_processing":
        proc_ns = STAMP_817 + 800_000_000
    elif fault == "nonunit_normal":
        source["normal"] = [0., 0., 0.]
    elif fault == "wrong_optical_xyz":
        source["xyz"][0] += .4
    else:
        assert fault is None
    meta = {"exposure": source, "quiet_zone_passed": True, "quiet_sides": 4, "depth_z_m": OPTICAL_817[2],
                "minimum_edge_px": 15.056907653808594, "size_m": .131878690370788,
                "reproj_err_px": .09794675301829384, "ippe_used": True,
                "normal_odom": Rotation.from_quat(CAM_Q_817).apply(NORMAL_817).tolist()}
    marker = NS(id=817, type=2, action=0, ns="raw_aruco", header=NS(frame_id="odom", stamp=stamp),
                text=json.dumps(meta), pose=NS(position=NS(**dict(zip("xyz", ODOM_817)))))
    n.now = lambda: proc_ns * 1e-9
    n.get_clock().now().nanoseconds = proc_ns
    n.observations(NS(markers=[marker]))
    n.navigate.assert_not_called()
    n._confirm_track.assert_not_called()


def dispatch(n, xy, yaw, terminal_rays=None):
    """Give the real demo and parent navigation paths a goal and capture the outgoing action."""
    del n.navigate  # camera() traps any navigation originating in the observation callback
    n.nav, n.spin = Mock(), Mock()
    n._idle_pairs, n.sweep_queue = [], []
    n._strike_at = n.perimeter_choice = n.surface_route = n.pull_choice = None
    n.furniture_choice = n.furniture_goal = n.local_choice = n.global_choice = None
    n.fast_escape = n.face_coverage = n.face_views = n.transit_tree = n.adaptive = False
    n.frontier_streak, n.plan, n.near_sector = 0, {}, None
    n.travel_speed = .306
    n._pose = lambda: (0., 0., 0.)
    n._publish_plan = Mock()
    if terminal_rays is not None:
        n.global_choice = (xy, 1.1, len(terminal_rays))
        n.map_msg, n.scan_policy, n.drive_by_mode, n.weave = object(), "sector", "adaptive", True
        n.grid_info = lambda: None
        n.scan_half_fov = lambda: math.radians(32.1)
        n._novel = lambda grid, goal: terminal_rays
        n.scan_order_optimal = True
        n._scan_sector_limit = lambda: 2
    n.navigate(xy, yaw, "explore")
    n.nav.send_goal_async.assert_called_once()
    pose = n.nav.send_goal_async.call_args.args[0].pose.pose
    assert (pose.position.x, pose.position.y) == pytest.approx(xy)
    assert n.action_kind == ("explore" if terminal_rays is None else "coverage")
    return 2 * math.atan2(pose.orientation.z, pose.orientation.w)


@pytest.mark.parametrize(("fault", "exposure_reason"), [
    (None, "provisional"),
    ("zero_quaternion", "invalid_observation"), ("nan_quaternion", "invalid_observation"),
    ("inf_quaternion", "invalid_observation"), ("inconsistent_pose", "invalid_observation"),
    ("nonunit_normal", "invalid_observation"), ("wrong_optical_xyz", "invalid_observation"),
    ("wrong_depth_stamp", "stale_or_unverified_tf"), ("nan_arrival", "stale_or_unverified_tf"),
    ("inf_arrival", "stale_or_unverified_tf"), ("late_processing", "stale_or_unverified_tf"),
])
def test_f1_only_valid_provisional_exposure_biases_a_frontier(tmp_path, fault, exposure_reason):
    n = timed_camera(tmp_path)
    feed_817(n, fault)
    assert reason(n) == exposure_reason
    rot = Rotation.from_quat(MAP_Q_817)
    origin = np.array(MAP_T_817)[:2] + rot.apply(CAM_817)[:2]
    delta = rot.apply(np.subtract(ODOM_817, CAM_817))[:2]
    direction = math.atan2(delta[1], delta[0])
    original_yaw = direction + math.radians(10)
    registered = 817 in n._far_bearings.rays
    sent = dispatch(n, tuple(origin + delta / np.linalg.norm(delta)), original_yaw)
    assert sent == pytest.approx(original_yaw - (math.radians(5) if fault is None else 0.))
    assert registered == (fault is None)


def synthetic_observation(n, mid, ts, angle):
    """Independent, internally consistent exposure. The field ID 1 and 80 images were rejected."""
    stamp_ns = round(ts * 1e9)
    n.get_clock().now().nanoseconds = stamp_ns + 10_000_000
    z = 5.7
    y = z * math.tan(angle)
    source = {"frame": "synthetic_optical", "rgb_ns": stamp_ns, "depth_ns": stamp_ns,
                  "camera_tf_ns": stamp_ns, "camera_tf_exact": True, "arrival_s": ts + .005,
                  "odom_camera": [[0., 0., .20], [-.5, .5, -.5, .5]],
                  "xyz": [-y, 0., z], "normal": [0., 0., -1.]}
    frame(n, mid=mid, ts=ts, endpoint=(z, y), exposure=source, normal_odom=[-1., 0., 0.],
          depth_z_m=z, minimum_edge_px=15., quiet_sides=4, quiet_zone_passed=True)
    assert reason(n) == "provisional"


def test_f2_used_ray_blocks_conflicting_id_until_quarantine_expires(tmp_path):
    n = timed_camera(tmp_path)
    first = math.radians(22.718506482463138)
    second = math.radians(22.627895733690004)
    xy = (math.cos(first), math.sin(first))
    yaw = first + math.radians(12)
    synthetic_observation(n, 1, 100., first)
    n.now = lambda: 100.3
    assert n._far_bearings.yaw(n, xy, yaw) == pytest.approx(yaw - math.radians(5))
    assert n._far_bearings.yaw(n, xy, yaw) == yaw
    synthetic_observation(n, 80, 100.6, second)
    assert n._far_bearings.yaw(n, xy, yaw) == yaw
    assert any(e["event"] == "far_bearing_conflict_dropped" for e in n.events)
    synthetic_observation(n, 1, 101., first)
    assert n._far_bearings.yaw(n, xy, yaw) == yaw
    synthetic_observation(n, 1, 114., first)
    assert n._far_bearings.yaw(n, xy, yaw) == pytest.approx(yaw - math.radians(5))


@pytest.mark.parametrize("rays_deg", [(-17., 37.9, 110.), ()], ids=["terminal_sector", "no_sector"])
def test_f3_global_coverage_keeps_the_first_terminal_sweep_heading(tmp_path, monkeypatch, rays_deg):
    n = timed_camera(tmp_path)
    synthetic_observation(n, 817, 100., 0.)
    assert 817 in n._far_bearings.rays
    xy, yaw, half = (1., .1), math.radians(10.), math.radians(28.)
    rays = np.radians(rays_deg)
    expected = sweep.order_headings(sweep.headings(rays, yaw, half)[:2], yaw)
    headings = Mock(wraps=sweep.headings)
    monkeypatch.setattr(sweep, "headings", headings)
    sent = dispatch(n, xy, yaw, terminal_rays=rays)
    headings.assert_called_once()
    angles, approach, fov = headings.call_args.args
    np.testing.assert_array_equal(angles, rays)
    assert (approach, fov) == pytest.approx((yaw, half))
    if rays_deg:
        assert expected[0] == pytest.approx(math.radians(10))
        assert sent == pytest.approx(expected[0])
        assert abs(sweep.wrap(rays[1] - sent)) <= half
    else:
        assert sent == pytest.approx(yaw - math.radians(5))


@pytest.mark.parametrize("fault", ["zero_quaternion", "wrong_depth_stamp", "nan_arrival", "inconsistent_pose"])
def test_f1_validation_is_required_even_without_clock_correction(tmp_path, fault):
    n = timed_camera(tmp_path)
    n.marker_timing = None
    feed_817(n, fault)
    assert not n._far_bearings.rays


@pytest.mark.parametrize("verdict", ["invalid_observation", "stale_or_unverified_tf"])
def test_f1_timing_veto_alone_disallows_a_well_formed_frame(tmp_path, verdict):
    n = timed_camera(tmp_path)
    observe = n.marker_timing.observation

    def reject(*args):
        _, record = observe(*args)
        return None, dict(record, reason=verdict)

    n.marker_timing.observation = reject
    feed_817(n, None)
    assert reason(n) == verdict
    assert not n._far_bearings.rays
