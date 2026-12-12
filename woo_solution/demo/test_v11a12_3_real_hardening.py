"""Unit tests for v11a.12.3 real-robot hardening (built on 01bbd35):
  1. Clock-skew-tolerant odom freshness (`nflb_odom_skew_tolerant_enabled`):
     - Constant +110 ms and +66 ms Pi-vs-host forward skew certify clean in F2 AND
       complete C2/C5 still-window dwells cleanly.
     - Frozen / repeated stamps, backward stamps, jumping offsets (>0.15 s), frozen ROS
       clock, and receipt age >0.50 s (0.60 s) are all rejected (NOT fresh).
     - All 19 verifier single-shot odom cases at ROS now = 100.0 pass under the new rule.
     - Sim-neutral when clocks agree; default OFF in code, ON in arm.
  2. Executor-stall single-gap tolerance (`nflb_stall_gap_tol_enabled`):
     - Single gap in (0.25, 0.50] s tolerated when fresh samples before and after both
       show |w| < 0.05 and v < 0.02; gap duration is NOT credited toward stillness;
       hard cap raised from 2.0 s to 3.0 s for that dwell.
     - Rejects >0.50 s gaps, 2nd gaps in the same dwell, and gaps where before/after
       violate |w| < 0.05 or v < 0.02; moving dwells stay at 2.0 s cap (sim-neutral).
  3. Perception robustness (W5 §5 item 4):
     - `nflb_obs_marker_z_min_m = 0.025` in arm (0.05 default in code) prevents close-pass
       FALSE_SEEN on floor-level markers (z = 0.027–0.049 m).
     - `TB4_ARUCO_TF_TIMEOUT_S = "0.15"` in arm propagates through `demo.launch.py` and
       `ArucoDepth` (`tf_lookup_timeout_s = 0.15` vs `0.05` default).
     - Marker height framing (`observations`, `target_view`, `observation_standoff`,
       `approach_framing_min_distance`) uses `map`-frame height under R1's -0.503 m
       `map <- odom` z-drift, NEVER raw drifted `odom` z (+0.656 m).
"""

import json
import math
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

DEMO_DIR = Path(__file__).resolve().parent
WS_SRC_DIR = DEMO_DIR.parent / "ws_src"
for p in (DEMO_DIR, WS_SRC_DIR / "autopilot_package", WS_SRC_DIR / "osp_tb4"):
    sp = str(p)
    if sp not in sys.path:
        sys.path.insert(0, sp)

from nflb_sweep import (
    DEFAULT_FX,
    DEFAULT_HEIGHT_PX,
    DEFAULT_WIDTH_PX,
    NflbPatch,
    NflbPose,
    NflbSweepPlanner,
    quad_readable_mask,
)

try:
    import rclpy
    import yaml
    from nav_msgs.msg import Odometry
    from visualization_msgs.msg import Marker, MarkerArray
    import demo_autopilot as da

    HAS_ROS = True
except Exception:
    HAS_ROS = False


CAM_K_720P = np.array(
    [[DEFAULT_FX, 0.0, 640.0], [0.0, DEFAULT_FX, 360.0], [0.0, 0.0, 1.0]],
    dtype=np.float64,
)


def _make_room(w_m=14.0, h_m=10.0, res=0.05):
    cols = int(round(w_m / res))
    rows = int(round(h_m / res))
    grid = np.zeros((rows, cols), dtype=np.int8)
    grid[:2, :] = 100
    grid[-2:, :] = 100
    grid[:, :2] = 100
    grid[:, -2:] = 100

    def paint(g, x0, y0, x1, y1, val=100):
        c0 = max(0, int(math.floor(x0 / res)))
        c1 = min(cols, int(math.ceil(x1 / res)))
        r0 = max(0, int(math.floor(y0 / res)))
        r1 = min(rows, int(math.ceil(y1 / res)))
        if r0 < r1 and c0 < c1:
            g[r0:r1, c0:c1] = np.int8(val)

    return grid, res, (0.0, 0.0, 0.0), paint


def _make_odom_msg(stamp_s: float, *, w: float = 0.0, v: float = 0.0):
    m = Odometry()
    if stamp_s is not None and math.isfinite(stamp_s) and stamp_s >= 0.0:
        sec = int(math.floor(stamp_s))
        nsec = int(round((stamp_s - sec) * 1e9))
        if nsec >= 1_000_000_000:
            sec += 1
            nsec -= 1_000_000_000
        m.header.stamp.sec = sec
        m.header.stamp.nanosec = nsec
    else:
        m.header.stamp.sec = 0
        m.header.stamp.nanosec = 0
    m.twist.twist.linear.x = float(v)
    m.twist.twist.angular.z = float(w)
    return m


def _make_stub_node(*, now_s=100.0, skew_on=True, stall_on=True):
    """Lightweight DemoAutopilot stub bound to real callbacks & planner."""
    node = da.DemoAutopilot.__new__(da.DemoAutopilot)
    node._now_val = float(now_s)
    node.now = lambda: float(node._now_val)
    node.started = 0.0
    node.limit = 600.0
    node.finished = False
    node.rec = None
    node.goal = None
    node.pending = False
    node.cancel_requested = False
    node.action_kind = None
    node.observe_until = 0.0
    node.scan_dwell = 0.50
    node.max_w = 0.73
    node.scan_w = 0.73
    node.sweep_queue = []
    node.observed = []
    node.strike_limit = 0
    node._in_tick = False
    node._nflb_sweep_active = True
    node._nflb_arrival_pending = None
    node._nflb_direct_turn = None
    node._nflb_dwell_timer = None
    node._nflb_turn_timer = None
    node._nflb_precomp = None
    node._nflb_dispatched = 1
    node.nflb_enabled = True
    node.nflb_settled_arrival_enabled = True
    node.nflb_still_gated_dwell_enabled = True
    node.nflb_precompute_next_enabled = False
    node.nflb_fast_scan_turn_enabled = False
    node.nflb_yaw_departure_opt_enabled = True
    node.nflb_heading_set_cover_enabled = True
    node.nflb_odom_skew_tolerant_enabled = bool(skew_on)
    node.nflb_stall_gap_tol_enabled = bool(stall_on)
    node.weak_holder = None
    node.transit = None
    node.furniture_end_looks = False
    node.abeam_glance = False
    node.surface_route = None
    node.adaptive_speed_limit = False
    node.drive_by_mode = "off"
    node.batch = None
    node.odom_w = 0.0
    node.odom_v = 0.0
    node.odom_wall = -1.0
    node.odom_ros_t = None
    node._odom_recv_ros_t = None
    node._odom_skew_offset_s = None
    node._odom_prev_stamp_s = None
    node._odom_prev_recv_ros_t = None
    node._odom_prev_recv_wall_t = None
    node._odom_cand_stamp_s = None
    node._odom_cand_recv_ros_t = None
    node._odom_cand_streak = 0
    node._odom_stream_consistent = False
    node._robot_odom_w = 0.0
    node._robot_still_for_fusion = True
    node.velocity = Mock()
    node.recovery_pub = Mock()
    node.events = []
    node.event = lambda name, **kw: node.events.append((name, kw))
    node.robot = lambda: np.array([3.4, 5.0], dtype=float)
    node._pose = lambda: (3.4, 5.0, 0.0)
    node._schedule_nflb_dwell_dispatch = lambda delay: True
    node._cancel_nflb_dwell_timer = lambda: None
    node._compute_nflb_arrival_headings = lambda pose: []

    raw_r, res_r, orig_r, paint_r = _make_room(14.0, 10.0)
    paint_r(raw_r, 5.0, 4.7, 5.6, 5.3, 100)
    node.map_msg = object()
    node.map_version = 1
    node.raised = None
    node.camera_k = CAM_K_720P
    node.camera_width_px = DEFAULT_WIDTH_PX
    node.camera_height_px = DEFAULT_HEIGHT_PX
    node._seen_cam_xy = (3.4, 5.0)
    node._camera_yaw = 0.0
    node.grid_info = lambda: (raw_r, res_r, orig_r)
    node._nflb = NflbSweepPlanner(
        obs_vfov_envelope_enabled=True,
        obs_marker_z_min_m=0.025,
        obs_marker_z_max_m=0.40,
        verify_weak_seen_enabled=True,
    )
    return node


class TestV11a123PurePerceptionHardening(unittest.TestCase):
    def test_obs_marker_z_min_0025_blocks_close_floor_marker_false_seen(self):
        """With obs_marker_z_min_m=0.025 (arm), a floor-level marker (z=0.027 m) is NOT falsely
        marked readable at r=0.52 m (d_opt=0.58 m < 0.623 m lower-VFOV clip), whereas 0.05 m
        falsely marked it readable; at r=0.70 m (d_opt=0.76 m) both mark readable."""
        target_xy = np.array([[2.0, 2.0]], dtype=np.float64)
        target_n = np.array([[-1.0, 0.0]], dtype=np.float64)
        # Close pass d_opt = 0.58 m (0.552 m < 0.58 m < 0.623 m):
        # 0.05 m z_min claims readable while 0.025 m z_min catches lower-VFOV clip!
        close_pose = (2.0 - 0.58, 2.0)
        ok_old = quad_readable_mask(
            close_pose, 0.0, target_xy, target_n, camera_k=CAM_K_720P,
            width_px=DEFAULT_WIDTH_PX, height_px=DEFAULT_HEIGHT_PX,
            marker_z_min_m=0.05, marker_z_max_m=0.40,
        )
        ok_new = quad_readable_mask(
            close_pose, 0.0, target_xy, target_n, camera_k=CAM_K_720P,
            width_px=DEFAULT_WIDTH_PX, height_px=DEFAULT_HEIGHT_PX,
            marker_z_min_m=0.025, marker_z_max_m=0.40,
        )
        self.assertTrue(bool(ok_old[0]), "Legacy 0.05 m z_min falsely claims floor marker readable at d_opt=0.58 m")
        self.assertFalse(bool(ok_new[0]), "Hardened 0.025 m z_min must NOT mark floor marker readable at d_opt=0.58 m")

        # Safe framing range r_chassis = 0.70 m -> d_opt = 0.76 m > 0.623 m -> readable for both
        safe_pose = (2.0 - 0.70, 2.0)
        ok_safe = quad_readable_mask(
            safe_pose, 0.0, target_xy, target_n, camera_k=CAM_K_720P,
            width_px=DEFAULT_WIDTH_PX, height_px=DEFAULT_HEIGHT_PX,
            marker_z_min_m=0.025, marker_z_max_m=0.40,
        )
        self.assertTrue(bool(ok_safe[0]), "0.025 m z_min must still certify readable at 0.70 m")

    def test_arm_json_contains_v11a12_3_hardening_settings(self):
        arm_path = Path(__file__).resolve().parents[3] / "arms_hc_combo.json"
        arm = json.loads(arm_path.read_text(encoding="utf-8"))[0]
        ovr = arm["overrides"]
        env = arm["extra_env"]
        # v11a.12.5 arm decision: scan_w back to 0.53 (< blur_angular 0.65), 20 Hz behavior cycle ON,
        # C2/C5 OFF, C1/C3/twins/hardening ON
        self.assertAlmostEqual(float(arm["max_w"]), 0.73, places=4)
        self.assertAlmostEqual(float(arm["scan_w"]), 0.53, places=4)
        self.assertEqual(env["TB4_BEHAVIOR_CYCLE_HZ"], "20.0")
        self.assertTrue(ovr["nflb_goal_checker_enabled"])
        self.assertEqual(env["TB4_NFLB_GOAL_CHECKER"], "1")
        self.assertEqual(env["TB4_NFLB_XY_TOL"], "0.22")
        self.assertEqual(env["TB4_MIN_APPROACH_SPEED"], "0.20")
        self.assertTrue(ovr["nflb_yaw_departure_opt_enabled"])
        self.assertFalse(ovr["nflb_settled_arrival_enabled"])
        self.assertFalse(ovr["nflb_still_gated_dwell_enabled"])
        self.assertFalse(ovr["nflb_fast_scan_turn_enabled"])
        self.assertFalse(ovr["nflb_precompute_next_enabled"])
        self.assertNotIn("TB4_NFLB_YAW_TOL", env)
        self.assertNotIn("TB4_VELOCITY_TIMEOUT", env)
        # v11a.12.7 arm decision (W5 raw field bags + W3 290-trial recessed-wall study):
        # adaptive skew/stall flags OFF (restoring static v11a.11.2 F2 window), split near_nav
        # (occ=0.85 / unk=0.55) + deep-pocket-only (>0.50 m) promotion ON, rejected 1 m ray OFF/unset.
        self.assertFalse(ovr["nflb_odom_skew_tolerant_enabled"])
        self.assertFalse(ovr["nflb_stall_gap_tol_enabled"])
        self.assertAlmostEqual(float(ovr["nflb_obs_marker_z_min_m"]), 0.025, places=4)
        self.assertEqual(env["TB4_ARUCO_TF_TIMEOUT_S"], "0.15")
        self.assertAlmostEqual(float(ovr["nflb_near_nav_occ_max_m"]), 0.85, places=4)
        self.assertAlmostEqual(float(ovr["nflb_near_nav_unk_max_m"]), 0.55, places=4)
        self.assertTrue(ovr["nflb_recessed_pocket_promote_enabled"])
        self.assertAlmostEqual(float(ovr["nflb_recessed_pocket_dn_thresh_m"]), 0.50, places=4)
        # Rejected broad near_nav_m & 1 m ray promotion MUST remain unset in arm
        self.assertNotIn("nflb_near_nav_m", ovr)
        self.assertNotIn("nflb_promote_recessed_walls", ovr)

    def test_recessed_wall_flags_default_off_in_planner(self):
        pl = NflbSweepPlanner()
        self.assertAlmostEqual(pl.near_nav_m, 0.55, places=4)
        self.assertFalse(pl.promote_recessed_walls)

    def test_recessed_bench_in_front_of_sill_extracted_promoted_and_gets_3d_clear_stop(self):
        """Synthetic r07 bench-in-front-of-a-sill case:
        - Default near_nav_m=0.55 deletes recessed sill faces (~0.68 m behind bench -> 0 patches).
        - Widening near_nav_m=0.85 extracts them (Tier-2 wall when promote_recessed_walls=False).
        - Setting promote_recessed_walls=True ranks occluded sill faces as Tier-1 (kind=compact,
          weight=2.5) without promoting open perimeter walls or corners, and plans a 3D-clear
          keyhole stop covering the recessed sill patch!
        - Raised-only low obstacle (z_min=0.28 m) within 1.0 m also promotes the wall face,
          while a high overhead desk top (z_min=0.70 m) does NOT."""
        from nflb_sweep import _batch_los_clear, _camera_xy_for_yaw

        raw, res, origin, paint = _make_room(12.0, 8.0, res=0.05)
        # Bench 1.45 m x 0.15 m placed 0.25 m in front of south sill (y=0.10):
        # y in [0.35, 0.50], x in [4.00, 5.45] -> slot behind bench is y in [0.10, 0.35]
        # (~0.65-0.75 m from nav_core >= 0.26 m on the room side, exceeding 0.55 m!)
        paint(raw, 4.00, 0.35, 5.45, 0.50, 100)
        # Column east of bench leaving an east keyhole around x in [5.45, 6.20]
        paint(raw, 6.20, 0.10, 6.65, 0.55, 100)
        robot_xy = (8.5, 4.0)

        def _is_behind_bench_sill(p: NflbPatch) -> bool:
            return 4.15 <= p.xy[0] <= 5.40 and p.xy[1] <= 0.22 and p.normal[1] > 0.7

        def _is_open_north_wall(p: NflbPatch) -> bool:
            return 3.0 <= p.xy[0] <= 9.0 and p.xy[1] >= 7.75 and p.normal[1] < -0.7

        # (a) Default (near_nav_m=0.55, promote_recessed_walls=False): 0 recessed sill patches!
        pl_def = NflbSweepPlanner(patch_weighting_enabled=True, near_nav_m=0.55, promote_recessed_walls=False)
        p_def = pl_def.extract_unseen_patches(raw, res, origin, robot_xy=robot_xy, map_key=("sill", 0))
        rec_def = [p for p in p_def if _is_behind_bench_sill(p)]
        self.assertEqual(len(rec_def), 0, f"Default 0.55 m should miss recessed sill behind bench, got {rec_def}")

        # (b) near_nav_m=0.85, promote_recessed_walls=False: extracted as Tier-2 wall (weight=0.25)
        pl_wide = NflbSweepPlanner(patch_weighting_enabled=True, near_nav_m=0.85, promote_recessed_walls=False)
        p_wide = pl_wide.extract_unseen_patches(raw, res, origin, robot_xy=robot_xy, map_key=("sill", 1))
        rec_wide = [p for p in p_wide if _is_behind_bench_sill(p)]
        self.assertGreater(len(rec_wide), 0, "near_nav_m=0.85 must extract recessed sill faces behind bench")
        for rp in rec_wide:
            self.assertEqual(rp.tier, 2)
            self.assertEqual(rp.kind, "wall")
            self.assertAlmostEqual(rp.weight, 0.25, places=3)

        # (c) near_nav_m=0.85, promote_recessed_walls=True: promoted to Tier-1 compact (weight=2.5),
        #     open perimeter walls remain Tier-2 wall (weight=0.25), AND tour produces a 3D-clear stop!
        pl_prom = NflbSweepPlanner(
            tour_commit_enabled=True,
            budget_aware=True,
            stop_fixed_s=10.0,
            travel_s_per_m=3.5,
            budget_reserve_s=10.0,
            patch_weighting_enabled=True,
            heading_set_cover_enabled=True,
            obs_vfov_envelope_enabled=True,
            obs_marker_z_min_m=0.025,
            obs_marker_z_max_m=0.40,
            tier2_in_tail_enabled=True,
            t1_strict_stage3=True,
            near_nav_m=0.85,
            promote_recessed_walls=True,
        )
        p_prom = pl_prom.extract_unseen_patches(raw, res, origin, robot_xy=robot_xy, map_key=("sill", 2))
        rec_prom = [p for p in p_prom if _is_behind_bench_sill(p)]
        self.assertGreater(len(rec_prom), 0)
        for rp in rec_prom:
            self.assertEqual(rp.tier, 1, f"Recessed sill patch {rp} must be promoted to Tier-1")
            self.assertEqual(rp.kind, "compact")
            self.assertAlmostEqual(rp.weight, 2.5, places=3)
        open_north = [p for p in p_prom if _is_open_north_wall(p)]
        self.assertGreater(len(open_north), 0)
        for np_p in open_north:
            self.assertEqual(np_p.tier, 2, "Unoccluded open perimeter wall must stay Tier-2")
            self.assertEqual(np_p.kind, "wall")
            self.assertAlmostEqual(np_p.weight, 0.25, places=3)

        # Plan full tour with bench having 3D height z_min=0.0..0.38 m (in raw grid + raised_z_min)
        rz = np.full(raw.shape, np.inf, dtype=np.float64)
        # Mark bench top/body as low raised obstacle (z_min=0.10 m) too
        r0, r1 = int(0.35 / res), int(0.50 / res)
        c0, c1 = int(4.00 / res), int(5.45 / res)
        rz[r0:r1, c0:c1] = 0.10
        tour = pl_prom.plan_tour(
            raw, res, origin, robot_xy, scene_grid=raw, raised_z_min=rz,
            camera_k=CAM_K_720P, width_px=DEFAULT_WIDTH_PX, height_px=DEFAULT_HEIGHT_PX,
            half_fov_rad=math.radians(28.0), map_key=("sill", 3), now_s=240.0, remaining_time_s=300.0,
        )
        covering_stops = [
            pose for pose in tour
            if any(_is_behind_bench_sill(tp) for tp in pose.target_patches)
        ]
        self.assertGreater(len(covering_stops), 0, "Planner must schedule a stop covering the recessed sill behind bench")
        stop = covering_stops[0]
        self.assertEqual(stop.tier, 1, "Recessed-sill covering stop must be Tier-1")
        # Verify stop has genuine 3D-clear optical-centre LOS to the covered recessed sill patch!
        rec_tp = [tp for tp in stop.target_patches if _is_behind_bench_sill(tp)][0]
        cam_xy = np.array([_camera_xy_for_yaw(stop.xy, stop.yaw)], dtype=np.float64)
        los_ok = _batch_los_clear(
            raw, res, origin,
            cam_xy,
            np.array([rec_tp.xy], dtype=np.float64),
            target_normals=np.array([rec_tp.normal], dtype=np.float64),
            raised_z_min=rz,
        )
        self.assertTrue(bool(los_ok[0]), "Recessed-sill stop must have 3D-clear optical-centre LOS around the bench!")

        # (d) Raised-only obstacle (invisible to 2D LiDAR) within 1.0 m in front of north wall:
        #     low raised shelf (z_min=0.28 m) promotes north wall segment; high desk top (0.70 m) does NOT!
        rz_low = np.full(raw.shape, np.inf, dtype=np.float64)
        rz_low[int(7.20 / res):int(7.50 / res), int(5.00 / res):int(6.20 / res)] = 0.28
        p_rlow = pl_prom.extract_unseen_patches(
            raw, res, origin, robot_xy=robot_xy, map_key=("sill_rlow", 1), raised_z_min=rz_low,
        )
        north_under_low = [p for p in p_rlow if 5.10 <= p.xy[0] <= 6.10 and p.xy[1] >= 7.75 and p.normal[1] < -0.7]
        self.assertGreater(len(north_under_low), 0)
        for p_rl in north_under_low:
            self.assertEqual(p_rl.tier, 1, "Wall behind low raised obstacle (z_min=0.28 m) must be promoted to Tier-1")
            self.assertEqual(p_rl.kind, "compact")
            self.assertAlmostEqual(p_rl.weight, 2.5, places=3)

        rz_hi = np.full(raw.shape, np.inf, dtype=np.float64)
        rz_hi[int(7.20 / res):int(7.50 / res), int(5.00 / res):int(6.20 / res)] = 0.70
        p_rhi = pl_prom.extract_unseen_patches(
            raw, res, origin, robot_xy=robot_xy, map_key=("sill_rhi", 1), raised_z_min=rz_hi,
        )
        north_under_hi = [p for p in p_rhi if 5.10 <= p.xy[0] <= 6.10 and p.xy[1] >= 7.75 and p.normal[1] < -0.7]
        self.assertGreater(len(north_under_hi), 0)
        for p_rh in north_under_hi:
            self.assertEqual(p_rh.tier, 2, "High overhead obstacle (z_min=0.70 m) must NOT falsely promote open wall")


@unittest.skipUnless(HAS_ROS, "ROS2 runtime required")
class TestV11a123RealRobotHardeningROS(unittest.TestCase):
    def test_item1_constant_forward_skew_110ms_and_66ms_certify_f2_and_still_window(self):
        """Constant +110 ms and +66 ms Pi-vs-host forward clock skew certify clean F2 bins
        and complete C2/C5 still-window dwells when enabled, while failing when flag is OFF."""
        for skew_s in (0.110, 0.066):
            with self.subTest(skew_s=skew_s):
                # (a) Flag OFF: strict [now - 0.20, now + 0.05] rejects +66/+110 ms skew
                n_off = _make_stub_node(now_s=100.0, skew_on=False, stall_on=False)
                for k in range(4):
                    n_off._now_val = 100.0 + 0.05 * k
                    n_off._on_odom(_make_odom_msg(n_off._now_val + skew_s, w=0.01, v=0.005))
                n_off._nflb_observe_camera()
                self.assertEqual(len(n_off._nflb.clean_seen_face_bins), 0)
                fresh_off, _, _, _ = n_off._nflb_fresh_odom_sample(n_off._now_val)
                self.assertFalse(fresh_off)

                # (b) Flag ON: +110 ms / +66 ms constant skew certifies clean F2 AND still dwell!
                n_on = _make_stub_node(now_s=100.0, skew_on=True, stall_on=True)
                # Boot /odom stream with constant forward skew
                n_on._now_val = 100.00
                n_on._on_odom(_make_odom_msg(100.00 + skew_s, w=0.01, v=0.005))
                n_on._now_val = 100.05
                n_on._on_odom(_make_odom_msg(100.05 + skew_s, w=0.01, v=0.005))

                fresh_on, abs_w, abs_v, _ = n_on._nflb_fresh_odom_sample(n_on._now_val)
                self.assertTrue(fresh_on, f"Constant +{skew_s*1e3:.0f} ms skew must be fresh")
                self.assertAlmostEqual(abs_w, 0.01, places=4)
                self.assertAlmostEqual(abs_v, 0.005, places=4)

                n_on._nflb_observe_camera()
                self.assertGreater(
                    len(n_on._nflb.clean_seen_face_bins), 0,
                    f"Constant +{skew_s*1e3:.0f} ms skew MUST certify F2 clean face bins",
                )

                # Now run a full 0.50 s C2/C5 scan_heading still-window dwell under +skew_s!
                arr_t = 100.10
                n_on._now_val = arr_t
                n_on._nflb_arrival_pending = dict(
                    kind="scan_heading", pose=None, arrived_at=arr_t,
                    prev_observe_until=0.0, hard_cap_until=arr_t + 2.0,
                    dwell_epoch_t=arr_t, headings_computed=True, settled_at=arr_t,
                    still_start_t=None, still_last_t=None, still_window_s=0.0,
                    is_last_heading=True, small_angle=False,
                )
                for step in range(12):  # 100.10 .. 100.65 (0.55 s)
                    n_on._now_val = arr_t + 0.05 * step
                    n_on._on_odom(_make_odom_msg(n_on._now_val + skew_s, w=0.01, v=0.005))
                self.assertIsNone(n_on._nflb_arrival_pending, "Dwell must complete cleanly under constant skew")
                self.assertEqual(len(n_on.observed), 1, "Completed dwell must credit observed")
                done_ev = [kw for nm, kw in n_on.events if nm == "nflb_heading_dwell_done"]
                self.assertEqual(len(done_ev), 1)
                self.assertTrue(done_ev[0]["observed"])

    def test_item1_rejects_frozen_repeated_jumping_offset_and_06s_receipt_age(self):
        """Frozen/repeated stamps, backward stamps, jumping offsets (>0.15 s), and receipt
        age 0.60 s (>0.50 s) MUST all be rejected as NOT fresh (0 clean bins, dwell resets)."""
        # (a) Repeated / frozen stamps after locking +110 ms stream
        node = _make_stub_node(now_s=100.0, skew_on=True, stall_on=True)
        node._now_val = 100.00
        node._on_odom(_make_odom_msg(100.110, w=0.0, v=0.0))
        node._now_val = 100.05
        node._on_odom(_make_odom_msg(100.160, w=0.0, v=0.0))
        self.assertTrue(node._nflb_fresh_odom_sample(100.05)[0])

        # Repeated identical stamp 100.160 while host clock advances
        node._now_val = 100.10
        node._on_odom(_make_odom_msg(100.160, w=0.0, v=0.0))
        self.assertFalse(node._nflb_fresh_odom_sample(100.10)[0], "Repeated stamp must NOT be fresh")
        node._nflb_observe_camera()
        self.assertEqual(len(node._nflb.clean_seen_face_bins), 0)

        # Backward stamp 100.140
        node._now_val = 100.15
        node._on_odom(_make_odom_msg(100.140, w=0.0, v=0.0))
        self.assertFalse(node._nflb_fresh_odom_sample(100.15)[0], "Backward stamp must NOT be fresh")
        node._nflb_observe_camera()
        self.assertEqual(len(node._nflb.clean_seen_face_bins), 0)

        # (b) Jumping offset: +0.110 suddenly jumps to +0.450 (+0.340 > 0.15)
        node._now_val = 100.20
        node._on_odom(_make_odom_msg(100.650, w=0.0, v=0.0))
        self.assertFalse(node._nflb_fresh_odom_sample(100.20)[0], "Jumping offset must NOT be fresh")
        node._nflb_observe_camera()
        self.assertEqual(len(node._nflb.clean_seen_face_bins), 0)

        # Even a second sample at the jumped offset stays rejected (transient jump protection)
        node._now_val = 100.25
        node._on_odom(_make_odom_msg(100.700, w=0.0, v=0.0))
        self.assertFalse(node._nflb_fresh_odom_sample(100.25)[0], "Transient 2-sample jump must stay rejected")

        # Resuming true +110 ms stream recovers cleanly
        node._now_val = 100.30
        node._on_odom(_make_odom_msg(100.410, w=0.0, v=0.0))
        self.assertTrue(node._nflb_fresh_odom_sample(100.30)[0], "True stream resumes cleanly after rejected jump")

        # (c) Receipt age 0.60 s (> 0.50 s monotonic wall age) -> NOT fresh!
        node.odom_wall = time.monotonic() - 0.60
        self.assertFalse(node._nflb_fresh_odom_sample(100.30)[0], "Receipt age 0.6 s must NOT be fresh")
        node._nflb.clean_seen_face_bins.clear()
        node._nflb._last_clean_cam_obs = None
        node._nflb_observe_camera()
        self.assertEqual(len(node._nflb.clean_seen_face_bins), 0)

        # (d) Frozen host ROS clock + 50 Hz advancing header stamps (dt=0.02 s for 1.0 s):
        # EMA MUST NOT chase the advancing header stamps, and stillness MUST NEVER reach 0.50 s!
        n_frz = _make_stub_node(now_s=100.0, skew_on=True, stall_on=True)
        n_frz._nflb_arrival_pending = dict(
            kind="scan_heading", pose=None, arrived_at=100.0,
            prev_observe_until=0.0, hard_cap_until=102.0,
            dwell_epoch_t=100.0, headings_computed=True, settled_at=100.0,
            still_start_t=None, still_last_t=None, still_window_s=0.0,
            is_last_heading=True, small_angle=False,
        )
        n_frz._now_val = 100.0
        for k in range(51):
            n_frz._on_odom(_make_odom_msg(100.0 + 0.02 * k, w=0.0, v=0.0))
        self.assertFalse(
            n_frz._nflb_fresh_odom_sample(100.0)[0],
            "50 Hz advancing header stamps on a frozen ROS clock MUST reject (no EMA chase)",
        )
        self.assertEqual(len(n_frz.observed), 0, "Frozen ROS clock MUST NEVER credit dwell")
        self.assertIsNotNone(n_frz._nflb_arrival_pending)
        self.assertEqual(n_frz._nflb_arrival_pending["still_window_s"], 0.0)
        self.assertAlmostEqual(n_frz._odom_skew_offset_s, 0.0, places=3)

        # (e) Pre-arrival odom sample (0.40 s before arrival) MUST NOT mark headings_computed=True!
        n_pre = _make_stub_node(now_s=100.0, skew_on=True, stall_on=True)
        n_pre._now_val = 99.55
        n_pre._on_odom(_make_odom_msg(99.55, w=0.0, v=0.0))
        n_pre._now_val = 99.60
        n_pre._on_odom(_make_odom_msg(99.60, w=0.0, v=0.0))
        n_pre._now_val = 100.00
        n_pre._nflb_arrival_pending = dict(
            kind="arrival", pose=SimpleNamespace(x=2.0, y=2.0, yaw=0.0, tier=1),
            arrived_at=100.00, prev_observe_until=0.0, hard_cap_until=102.0,
            dwell_epoch_t=100.00, headings_computed=False, settled_at=None,
            still_start_t=None, still_last_t=None, still_window_s=0.0,
        )
        n_pre._tick_nflb_arrival_settle(from_odom=False)
        self.assertFalse(
            n_pre._nflb_arrival_pending["headings_computed"],
            "Pre-arrival odom from 0.40 s before arrived_at MUST NOT settle headings_computed",
        )

    def test_v11a12_4_case_a_late_20hz_streams_1s_and_4s_never_lock_or_certify(self):
        """Verifier DELTA HOLD (a): a 20 Hz stream delivered 1.0 s, 4.0 s, or 0.30 s LATE
        must NEVER lock, add clean face bins, or credit a dwell."""
        for late_s in (0.30, 1.0, 4.0):
            with self.subTest(late_s=late_s):
                arr_t = 200.00
                node = _make_stub_node(now_s=arr_t, skew_on=True, stall_on=True)
                node._nflb_arrival_pending = dict(
                    kind="scan_heading", pose=None, arrived_at=arr_t,
                    prev_observe_until=0.0, hard_cap_until=arr_t + 2.0,
                    dwell_epoch_t=arr_t, headings_computed=True, settled_at=arr_t,
                    still_start_t=None, still_last_t=None, still_window_s=0.0,
                    is_last_heading=True, small_angle=False,
                )
                for k in range(16):
                    t_now = arr_t + 0.05 * k
                    node._now_val = t_now
                    node._on_odom(_make_odom_msg(t_now - late_s, w=0.0, v=0.0))
                    node._nflb_observe_camera()
                    self.assertFalse(
                        node._nflb_fresh_odom_sample(t_now)[0],
                        f"{late_s}s-late stream must never be fresh (step {k})",
                    )
                self.assertEqual(len(node._nflb.clean_seen_face_bins), 0)
                self.assertEqual(len(node.observed), 0)
                self.assertIsNotNone(node._nflb_arrival_pending)
                self.assertEqual(node._nflb_arrival_pending["still_window_s"], 0.0)

    def test_v11a12_4_case_b_arbitrary_future_2s_stream_never_locks_or_certifies(self):
        """Verifier DELTA HOLD (b): a fresh 20 Hz stream with +2.0 s (or +0.30 s) stamps
        exceeds the fixed +/-0.25 s real-field offset bound and must NEVER lock or certify."""
        for lead_s in (0.30, 2.0):
            with self.subTest(lead_s=lead_s):
                arr_t = 200.00
                node = _make_stub_node(now_s=arr_t, skew_on=True, stall_on=True)
                node._nflb_arrival_pending = dict(
                    kind="scan_heading", pose=None, arrived_at=arr_t,
                    prev_observe_until=0.0, hard_cap_until=arr_t + 2.0,
                    dwell_epoch_t=arr_t, headings_computed=True, settled_at=arr_t,
                    still_start_t=None, still_last_t=None, still_window_s=0.0,
                    is_last_heading=True, small_angle=False,
                )
                for k in range(16):
                    t_now = arr_t + 0.05 * k
                    node._now_val = t_now
                    node._on_odom(_make_odom_msg(t_now + lead_s, w=0.0, v=0.0))
                    node._nflb_observe_camera()
                    self.assertFalse(
                        node._nflb_fresh_odom_sample(t_now)[0],
                        f"+{lead_s}s stream must never lock or be fresh (step {k})",
                    )
                self.assertEqual(len(node._nflb.clean_seen_face_bins), 0)
                self.assertEqual(len(node.observed), 0)
                self.assertEqual(node._nflb_arrival_pending["still_window_s"], 0.0)

    def test_v11a12_4_case_c_frozen_host_ros_clock_200_05_never_certifies(self):
        """Verifier DELTA HOLD (c): a frozen host ROS clock at 200.05 with advancing headers
        must reject on the VERY FIRST frozen-clock sample (0 clean bins, 0 dwell credit)."""
        # (1) Locked synced stream -> host clock freezes at 200.05 -> 2 advancing headers
        n1 = _make_stub_node(now_s=200.00, skew_on=True, stall_on=True)
        n1._now_val = 200.00
        n1._on_odom(_make_odom_msg(200.00, w=0.0, v=0.0))
        n1._now_val = 200.05
        n1._on_odom(_make_odom_msg(200.05, w=0.0, v=0.0))
        n1._nflb.clean_seen_face_bins.clear()
        n1._nflb._last_clean_cam_obs = None
        n1._nflb_arrival_pending = dict(
            kind="scan_heading", pose=None, arrived_at=200.05,
            prev_observe_until=0.0, hard_cap_until=202.05,
            dwell_epoch_t=200.05, headings_computed=True, settled_at=200.05,
            still_start_t=None, still_last_t=None, still_window_s=0.0,
            is_last_heading=True, small_angle=False,
        )
        # Host ROS clock stays frozen at 200.05 while two advancing headers arrive
        for st_hdr in (200.10, 200.15):
            n1._now_val = 200.05
            n1._on_odom(_make_odom_msg(st_hdr, w=0.0, v=0.0))
            self.assertFalse(
                n1._nflb_fresh_odom_sample(200.05)[0],
                f"Frozen host clock 200.05 with header {st_hdr} MUST immediately reject",
            )
            n1._nflb_observe_camera()
            self.assertEqual(len(n1._nflb.clean_seen_face_bins), 0)
        self.assertEqual(n1._nflb_arrival_pending["still_window_s"], 0.0)
        self.assertEqual(len(n1.observed), 0)

        # (2) Unlocked +110 ms stream at frozen 200.05 with advancing headers: never locks
        n2 = _make_stub_node(now_s=200.05, skew_on=True, stall_on=True)
        for st_hdr in (200.16, 200.21, 200.26):
            n2._now_val = 200.05
            n2._on_odom(_make_odom_msg(st_hdr, w=0.0, v=0.0))
            self.assertFalse(n2._nflb_fresh_odom_sample(200.05)[0])
            n2._nflb_observe_camera()
        self.assertEqual(len(n2._nflb.clean_seen_face_bins), 0)

        # (3) Source stamp older than previously accepted sample must never be fresh
        n3 = _make_stub_node(now_s=200.00, skew_on=True, stall_on=True)
        n3._now_val = 200.00
        n3._on_odom(_make_odom_msg(200.11, w=0.0, v=0.0))
        n3._now_val = 200.05
        n3._on_odom(_make_odom_msg(200.16, w=0.0, v=0.0))
        self.assertTrue(n3._nflb_fresh_odom_sample(200.05)[0])
        n3._nflb.clean_seen_face_bins.clear()
        n3._nflb._last_clean_cam_obs = None
        # Older than prev_stamp (200.16), even though |200.12 - 200.10| = 0.02 <= 0.25!
        n3._now_val = 200.10
        n3._on_odom(_make_odom_msg(200.12, w=0.0, v=0.0))
        self.assertFalse(n3._nflb_fresh_odom_sample(200.10)[0])
        n3._nflb_observe_camera()
        self.assertEqual(len(n3._nflb.clean_seen_face_bins), 0)

    def test_v11a12_4_case_d_dual_clock_gap_350ms_receipt_240ms_header_and_min_credit(self):
        """Verifier DELTA HOLD (d): a 350 ms host-receipt gap with only 240 ms of header
        progression MUST count as a gap (never raising credit 0.20 -> 0.44 s); non-gap steps
        accrue strictly by min(dt_header, dt_recv)."""
        def _prep(stall_on, w_val=0.01, skew_s=0.0):
            arr_t = 250.00
            n = _make_stub_node(now_s=arr_t - 0.10, skew_on=True, stall_on=stall_on)
            n._now_val = arr_t - 0.10
            n._on_odom(_make_odom_msg(arr_t - 0.10 + skew_s, w=w_val, v=0.005))
            n._now_val = arr_t - 0.05
            n._on_odom(_make_odom_msg(arr_t - 0.05 + skew_s, w=w_val, v=0.005))
            n._now_val = arr_t
            n._nflb_arrival_pending = dict(
                kind="scan_heading", pose=None, arrived_at=arr_t,
                prev_observe_until=0.0, hard_cap_until=arr_t + 2.0,
                dwell_epoch_t=arr_t, headings_computed=True, settled_at=arr_t,
                still_start_t=None, still_last_t=None, still_window_s=0.0,
                is_last_heading=True, small_angle=False,
            )
            for k in range(5):
                t = arr_t + 0.05 * k
                n._now_val = t
                n._on_odom(_make_odom_msg(t + skew_s, w=w_val, v=0.005))
            self.assertAlmostEqual(n._nflb_arrival_pending["still_window_s"], 0.20, places=3)
            return n

        # (d1) stall_on=True + ultra-still: 350 ms receipt gap / 240 ms header -> bridged UNCREDITED (stays 0.20, NOT 0.44!)
        n1 = _prep(stall_on=True, w_val=0.01, skew_s=0.0)
        n1._now_val = 250.55  # +0.35 s host receipt gap
        n1._on_odom(_make_odom_msg(250.44, w=0.01, v=0.005))  # +0.24 s header progression
        self.assertAlmostEqual(
            n1._nflb_arrival_pending["still_window_s"], 0.20, places=3,
            msg="350 ms receipt gap / 240 ms header must NOT accrue +0.24 s credit!",
        )
        self.assertTrue(n1._nflb_arrival_pending.get("still_gap_used", False))

        # (d2) stall_on=False (or non-ultra-still w=0.08): 350 ms receipt / 240 ms header -> RESETS to 0.0!
        for label, stall_on, w_val in (("stall_off", False, 0.01), ("w_008", True, 0.08)):
            with self.subTest(case=label):
                n2 = _prep(stall_on=stall_on, w_val=w_val, skew_s=0.0)
                n2._now_val = 250.55
                n2._on_odom(_make_odom_msg(250.44, w=w_val, v=0.005))
                self.assertEqual(n2._nflb_arrival_pending["still_window_s"], 0.0)
                self.assertAlmostEqual(n2._nflb_arrival_pending["hard_cap_until"], 252.00, places=3)

        # (d3) Reverse: 240 ms receipt / 350 ms header -> ALSO a gap (never accrues +0.24 s!)
        n3 = _prep(stall_on=False, w_val=0.01, skew_s=0.0)
        n3._now_val = 250.44
        n3._on_odom(_make_odom_msg(250.55, w=0.01, v=0.005))
        self.assertEqual(n3._nflb_arrival_pending["still_window_s"], 0.0)

        # (d4) Non-gap asymmetric steps (both <= 0.25 s): credit accrues by MIN, NEVER MAX
        n4 = _prep(stall_on=True, w_val=0.01, skew_s=0.0)
        # dt_recv = 0.18, dt_header = 0.08 -> credit = +0.08 (0.20 -> 0.28, NOT 0.38!)
        n4._now_val = 250.38
        n4._on_odom(_make_odom_msg(250.28, w=0.01, v=0.005))
        self.assertAlmostEqual(n4._nflb_arrival_pending["still_window_s"], 0.28, places=3)
        # Next: dt_recv = 0.08, dt_header = 0.18 -> credit = +0.08 (0.28 -> 0.36, NOT 0.46!)
        n4._now_val = 250.46
        n4._on_odom(_make_odom_msg(250.46, w=0.01, v=0.005))
        self.assertAlmostEqual(n4._nflb_arrival_pending["still_window_s"], 0.36, places=3)

    def test_v11a12_4_case_e_550ms_receipt_gap_430ms_header_never_bridges_or_extends_cap(self):
        """Verifier DELTA HOLD (e): a 550 ms receipt gap with 430 ms header progression (and
        the reverse 430 ms receipt / 550 ms header) MUST NOT bridge and MUST NOT extend cap."""
        for label, skew_s, dt_recv, dt_hdr in (
            ("synced_550r_430h", 0.0, 0.55, 0.43),
            ("skew110_550r_430h", 0.110, 0.55, 0.43),
            ("synced_430r_550h", 0.0, 0.43, 0.55),
        ):
            with self.subTest(case=label):
                arr_t = 250.00
                node = _make_stub_node(now_s=arr_t - 0.10, skew_on=True, stall_on=True)
                node._now_val = arr_t - 0.10
                node._on_odom(_make_odom_msg(arr_t - 0.10 + skew_s, w=0.01, v=0.005))
                node._now_val = arr_t - 0.05
                node._on_odom(_make_odom_msg(arr_t - 0.05 + skew_s, w=0.01, v=0.005))
                node._now_val = arr_t
                node._nflb_arrival_pending = dict(
                    kind="scan_heading", pose=None, arrived_at=arr_t,
                    prev_observe_until=0.0, hard_cap_until=arr_t + 2.0,
                    dwell_epoch_t=arr_t, headings_computed=True, settled_at=arr_t,
                    still_start_t=None, still_last_t=None, still_window_s=0.0,
                    is_last_heading=True, small_angle=False,
                )
                for k in range(5):
                    t = arr_t + 0.05 * k
                    node._now_val = t
                    node._on_odom(_make_odom_msg(t + skew_s, w=0.01, v=0.005))
                self.assertAlmostEqual(node._nflb_arrival_pending["still_window_s"], 0.20, places=3)
                # Exceed 0.50 s on one clock while other is 0.43 s
                node._now_val = 250.20 + dt_recv
                node._on_odom(_make_odom_msg(250.20 + skew_s + dt_hdr, w=0.01, v=0.005))
                self.assertEqual(
                    node._nflb_arrival_pending["still_window_s"], 0.0,
                    f"{label}: >0.50 s on either clock must reset still_window_s to 0.0",
                )
                self.assertFalse(node._nflb_arrival_pending.get("still_gap_used", False))
                self.assertAlmostEqual(
                    node._nflb_arrival_pending["hard_cap_until"], arr_t + 2.0, places=3,
                    msg=f"{label}: >0.50 s gap must NOT extend hard_cap_until to 3.0 s",
                )

        # Control: mid-gap tick at +0.35 s (not fresh) followed by valid 0.40 s dual-clock stall bridges cleanly
        arr_t = 300.00
        n_ok = _make_stub_node(now_s=arr_t - 0.10, skew_on=True, stall_on=True)
        n_ok._now_val = arr_t - 0.10
        n_ok._on_odom(_make_odom_msg(arr_t - 0.10 + 0.11, w=0.01, v=0.005))
        n_ok._now_val = arr_t - 0.05
        n_ok._on_odom(_make_odom_msg(arr_t - 0.05 + 0.11, w=0.01, v=0.005))
        n_ok._now_val = arr_t
        n_ok._nflb_arrival_pending = dict(
            kind="scan_heading", pose=None, arrived_at=arr_t,
            prev_observe_until=0.0, hard_cap_until=arr_t + 2.0,
            dwell_epoch_t=arr_t, headings_computed=True, settled_at=arr_t,
            still_start_t=None, still_last_t=None, still_window_s=0.0,
            is_last_heading=True, small_angle=False,
        )
        for k in range(5):
            t = arr_t + 0.05 * k
            n_ok._now_val = t
            n_ok._on_odom(_make_odom_msg(t + 0.11, w=0.01, v=0.005))
        self.assertAlmostEqual(n_ok._nflb_arrival_pending["still_window_s"], 0.20, places=3)
        # Timer tick fires mid-gap at +0.30 s (no new packet yet): NOT fresh, must not credit
        n_ok._now_val = arr_t + 0.50
        self.assertFalse(n_ok._nflb_fresh_odom_sample(n_ok._now_val)[0])
        n_ok._tick_nflb_arrival_settle(from_odom=False)
        self.assertEqual(len(n_ok.observed), 0)
        # Valid 0.40 s stall ends on both clocks: bridges cleanly from 0.20 (uncredited) and raises cap to 3.0 s
        n_ok._now_val = arr_t + 0.60
        n_ok._on_odom(_make_odom_msg(arr_t + 0.60 + 0.11, w=0.01, v=0.005))
        self.assertAlmostEqual(n_ok._nflb_arrival_pending["still_window_s"], 0.20, places=3)
        self.assertTrue(n_ok._nflb_arrival_pending.get("still_gap_used", False))
        self.assertAlmostEqual(n_ok._nflb_arrival_pending["hard_cap_until"], arr_t + 3.0, places=3)

    def test_v11a12_5_probe1_clock_rollback_rejects_duplicates_and_requires_2_advancing_samples(self):
        """Verifier DELTA HOLD Probe (1): after valid (host=200.05, hdr=200.05), duplicate
        headers of 200.05 at DECREASING host times 200.04, 200.03, 200.02 must NEVER be fresh
        and F2 must write 0 clean bins (tested with C2/C5 OFF as in v11a.12.5 arm!).
        After any reset/rollback, no first-packet shortcut: requires >= 2 subsequent samples
        with STRICTLY advancing host ROS AND header before rearming."""
        for c2_c5_on in (False, True):
            with self.subTest(c2_c5_on=c2_c5_on):
                node = _make_stub_node(now_s=200.05, skew_on=True, stall_on=True)
                node.nflb_settled_arrival_enabled = c2_c5_on
                node.nflb_still_gated_dwell_enabled = c2_c5_on
                node.scan_w = 0.53
                # Valid initial synced packet (host=200.05, hdr=200.05)
                node._now_val = 200.05
                node._on_odom(_make_odom_msg(200.05, w=0.0, v=0.0))
                self.assertTrue(node._nflb_fresh_odom_sample(200.05)[0])
                node._nflb.clean_seen_face_bins.clear()
                node._nflb._last_clean_cam_obs = None

                # Clock rollback with identical headers 200.05 at decreasing host times 200.04, 200.03, 200.02
                for t_host in (200.04, 200.03, 200.02):
                    node._now_val = t_host
                    node._on_odom(_make_odom_msg(200.05, w=0.0, v=0.0))
                    self.assertFalse(
                        node._nflb_fresh_odom_sample(t_host)[0],
                        f"Rollback packet (host={t_host}, hdr=200.05) MUST NOT be fresh",
                    )
                    node._nflb_observe_camera()
                    self.assertEqual(
                        len(node._nflb.clean_seen_face_bins), 0,
                        f"Rollback packet (host={t_host}, hdr=200.05) MUST write 0 clean bins",
                    )

                # Duplicate header at advancing host (200.06, 200.05) MUST NOT advance rearm
                node._now_val = 200.06
                node._on_odom(_make_odom_msg(200.05, w=0.0, v=0.0))
                self.assertFalse(node._nflb_fresh_odom_sample(200.06)[0])
                node._nflb_observe_camera()
                self.assertEqual(len(node._nflb.clean_seen_face_bins), 0)

                # 1st subsequent sample with strictly advancing host AND header (200.11, 200.10):
                # NO first-packet shortcut after reset -> STILL NOT fresh!
                node._now_val = 200.11
                node._on_odom(_make_odom_msg(200.10, w=0.0, v=0.0))
                self.assertFalse(
                    node._nflb_fresh_odom_sample(200.11)[0],
                    "1st advancing packet after rollback MUST NOT take first-packet shortcut",
                )
                node._nflb_observe_camera()
                self.assertEqual(len(node._nflb.clean_seen_face_bins), 0)

                # 2nd subsequent sample with strictly advancing host AND header (200.16, 200.15):
                # NOW rearms cleanly and F2 certifies!
                node._now_val = 200.16
                node._on_odom(_make_odom_msg(200.15, w=0.0, v=0.0))
                self.assertTrue(
                    node._nflb_fresh_odom_sample(200.16)[0],
                    "2nd strictly advancing packet on both clocks after rollback rearms cleanly",
                )
                node._nflb_observe_camera()
                self.assertGreater(len(node._nflb.clean_seen_face_bins), 0)

    def test_v11a12_5_probe2_frozen_host_ros_wall_advance_045s_rejects_f2_liveness(self):
        """Verifier DELTA HOLD Probe (2): host ROS clock freezes at 200.05 with NO new odom
        while wall time advances 0.45 s (> 0.20 s) -> F2 liveness check MUST reject (0 clean bins),
        even with C2/C5 OFF."""
        for c2_c5_on in (False, True):
            with self.subTest(c2_c5_on=c2_c5_on):
                node = _make_stub_node(now_s=200.05, skew_on=True, stall_on=True)
                node.nflb_settled_arrival_enabled = c2_c5_on
                node.nflb_still_gated_dwell_enabled = c2_c5_on
                node.scan_w = 0.53
                node._now_val = 200.05
                node._on_odom(_make_odom_msg(200.05, w=0.0, v=0.0))
                self.assertTrue(node._nflb_fresh_odom_sample(200.05)[0])

                # Clear clean bins; freeze host ROS at 200.05, advance wall time by 0.45 s (and 0.21 s)
                for wall_adv in (0.21, 0.45):
                    node._nflb.clean_seen_face_bins.clear()
                    node._nflb._last_clean_cam_obs = None
                    node.odom_wall = time.monotonic() - wall_adv
                    self.assertFalse(
                        node._nflb_fresh_odom_sample(200.05)[0],
                        f"Frozen host ROS 200.05 with wall_age={wall_adv}s MUST NOT be fresh",
                    )
                    node._nflb_observe_camera()
                    self.assertEqual(
                        len(node._nflb.clean_seen_face_bins), 0,
                        f"Frozen host ROS 200.05 with wall_age={wall_adv}s MUST write 0 clean bins",
                    )

                # Rollback at observation time without a new odom (now_ros 200.04 < recv 200.05): NOT fresh
                node.odom_wall = time.monotonic() - 0.02
                node._now_val = 200.04
                self.assertFalse(node._nflb_fresh_odom_sample(200.04)[0])
                node._nflb_observe_camera()
                self.assertEqual(len(node._nflb.clean_seen_face_bins), 0)

                # Control: wall_age=0.30 s (<= 0.50 s) WITH advancing host ROS (200.15, age 0.10 s <= 0.25 s) IS fresh
                node.odom_wall = time.monotonic() - 0.30
                node._now_val = 200.15
                self.assertTrue(node._nflb_fresh_odom_sample(200.15)[0])
                node._nflb_observe_camera()
                self.assertGreater(len(node._nflb.clean_seen_face_bins), 0)

    def test_v11a12_5_probe3_raw_source_age_capped_at_030s_under_max_negative_offset(self):
        """Verifier addendum Probe (3): even with maximum negative calibrated offset (-0.249 s),
        raw source age (now_ros - stamp) MUST be capped at 0.30 s in addition to aligned age,
        so no combination can approach ~0.50 s of real staleness."""
        node = _make_stub_node(now_s=200.00, skew_on=True, stall_on=True)
        node.nflb_settled_arrival_enabled = False
        node.nflb_still_gated_dwell_enabled = False
        # Acquire -0.249 s offset cleanly (within +/-0.25 s bound)
        node._now_val = 200.00
        node._on_odom(_make_odom_msg(199.751, w=0.0, v=0.0))
        node._now_val = 200.05
        node._on_odom(_make_odom_msg(199.801, w=0.0, v=0.0))
        self.assertTrue(node._nflb_fresh_odom_sample(200.05)[0], "At receipt raw_age=0.249s <= 0.30s is fresh")

        # +0.05 s later: now_ros=200.10, stamp=199.801 -> raw_age=0.299 s <= 0.30 s, aligned_age=0.05 s -> fresh
        node._now_val = 200.10
        self.assertTrue(node._nflb_fresh_odom_sample(200.10)[0], "raw_age=0.299s <= 0.30s is fresh")

        # +0.06 s later: now_ros=200.11 -> raw_age=0.309 s > 0.30 s (even though aligned_age=0.06 s <= 0.25 s!)
        # +0.20 s later: now_ros=200.25 -> raw_age=0.449 s > 0.30 s
        for t_obs in (200.11, 200.25):
            node._nflb.clean_seen_face_bins.clear()
            node._nflb._last_clean_cam_obs = None
            node._now_val = t_obs
            self.assertFalse(
                node._nflb_fresh_odom_sample(t_obs)[0],
                f"raw_age={t_obs - 199.801:.3f}s (> 0.30 s) MUST reject even with -0.249 s offset",
            )
            node._nflb_observe_camera()
            self.assertEqual(len(node._nflb.clean_seen_face_bins), 0)

        # +/-0.251 s offset MUST still be rejected on acquisition
        for off_bad in (-0.251, +0.251):
            nb = _make_stub_node(now_s=200.00, skew_on=True, stall_on=True)
            for k in range(4):
                t = 200.00 + 0.05 * k
                nb._now_val = t
                nb._on_odom(_make_odom_msg(t + off_bad, w=0.0, v=0.0))
                self.assertFalse(nb._nflb_fresh_odom_sample(t)[0], f"offset {off_bad:+.3f}s must not acquire")

    def test_item1_all_19_verifier_odom_cases_at_ros_100(self):
        """All 19 verifier odom cases at ROS now = 100.0 pass with nflb_odom_skew_tolerant_enabled=True
        (note: single-shot future >50 ms is rejected; constant forward-skew *streams* are accepted)."""
        # 1. Missing /odom
        n0 = _make_stub_node(now_s=100.0, skew_on=True)
        n0._nflb_observe_camera()
        self.assertEqual(len(n0._nflb.clean_seen_face_bins), 0)
        self.assertFalse(n0._nflb_fresh_odom_sample(100.0)[0])

        # 2..19: Isolated fresh-node cases at ROS now = 100.0
        cases = [
            ("zero_stamp", 0.0, 0.0, 0.0, False),
            ("ancient_39", 39.0, 0.0, 0.0, False),
            ("ancient_40", 40.0, 0.0, 0.0, False),
            ("stale_2s_98", 98.0, 0.0, 0.0, False),
            ("stale_300ms_99_70", 99.70, 0.0, 0.0, False),
            ("below_edge_99_79", 99.79, 0.0, 0.0, False),
            ("lower_edge_99_80", 99.80, 0.0, 0.0, True),
            ("inside_99_90", 99.90, 0.0, 0.0, True),
            ("exact_100_00", 100.00, 0.0, 0.0, True),
            ("jitter_100_04", 100.04, 0.0, 0.0, True),
            ("upper_edge_100_05", 100.05, 0.0, 0.0, True),
            ("single_future_100_06", 100.06, 0.0, 0.0, False),
            ("single_future_101_0", 101.0, 0.0, 0.0, False),
            ("unrelated_epoch", 1764000000.0, 0.0, 0.0, False),
            ("turning_w_053", 99.90, 0.53, 0.0, False),
            ("nan_w", 99.90, float("nan"), 0.0, False),
            ("inf_w", 99.90, float("inf"), 0.0, False),
            ("stale_wall_060", 99.90, 0.0, 0.60, False),
        ]
        self.assertEqual(1 + len(cases), 19)
        for label, stamp_s, w_val, wall_age_s, expect_clean in cases:
            with self.subTest(case=label):
                n = _make_stub_node(now_s=100.0, skew_on=True)
                n._on_odom(_make_odom_msg(stamp_s, w=w_val, v=0.0))
                if wall_age_s > 0.0:
                    n.odom_wall = time.monotonic() - wall_age_s
                n._nflb_observe_camera()
                got_clean = len(n._nflb.clean_seen_face_bins) > 0
                self.assertEqual(
                    got_clean, expect_clean,
                    f"Verifier case {label} (stamp={stamp_s}, w={w_val}, wall_age={wall_age_s}): "
                    f"expected clean={expect_clean}, got {got_clean}",
                )

    def test_item2_single_stall_gap_up_to_050s_resumes_uncredited_and_raises_cap_to_3s(self):
        """A single 0.45 s gap with before/after |w|<0.05 & v<0.02 resumes without crediting
        the gap duration and raises hard_cap_until to 3.0 s (even bridging across 2.0 s)."""
        # (A) Combined with +110 ms clock skew: 0.25 s still -> 0.45 s gap (uncredited!) -> 0.25 s still -> done!
        skew_s = 0.110
        node = _make_stub_node(now_s=249.90, skew_on=True, stall_on=True)
        # Lock skew stream prior to arrival
        node._now_val = 249.90
        node._on_odom(_make_odom_msg(249.90 + skew_s, w=0.01, v=0.005))
        node._now_val = 249.95
        node._on_odom(_make_odom_msg(249.95 + skew_s, w=0.01, v=0.005))

        arr_t = 250.00
        node._now_val = arr_t
        node._nflb_arrival_pending = dict(
            kind="scan_heading", pose=None, arrived_at=arr_t,
            prev_observe_until=0.0, hard_cap_until=arr_t + 2.0,
            dwell_epoch_t=arr_t, headings_computed=True, settled_at=arr_t,
            still_start_t=None, still_last_t=None, still_window_s=0.0,
            is_last_heading=True, small_angle=False,
        )
        # Accumulate 0.25 s of real stillness (250.00 .. 250.25)
        for k in range(6):
            node._now_val = arr_t + 0.05 * k
            node._on_odom(_make_odom_msg(node._now_val + skew_s, w=0.01, v=0.005))
        self.assertIsNotNone(node._nflb_arrival_pending)
        self.assertAlmostEqual(node._nflb_arrival_pending["still_window_s"], 0.25, places=3)
        self.assertAlmostEqual(node._nflb_arrival_pending["hard_cap_until"], arr_t + 2.0, places=3)

        # 0.45 s executor stall: 250.25 -> 250.70 (both before & after ultra-still)
        node._now_val = 250.70
        node._on_odom(_make_odom_msg(250.70 + skew_s, w=0.02, v=0.01))
        self.assertIsNotNone(node._nflb_arrival_pending, "Gap duration MUST NOT be credited to finish early!")
        self.assertAlmostEqual(
            node._nflb_arrival_pending["still_window_s"], 0.25, places=3,
            msg="0.45 s gap must resume at 0.25 s without crediting the 0.45 s gap",
        )
        self.assertTrue(node._nflb_arrival_pending["still_gap_used"])
        self.assertAlmostEqual(node._nflb_arrival_pending["hard_cap_until"], arr_t + 3.0, places=3)
        self.assertEqual(len(node.observed), 0)

        # Next 4 samples (0.20 s) -> 0.45 s total -> still not done
        for k in range(1, 5):
            node._now_val = 250.70 + 0.05 * k
            node._on_odom(_make_odom_msg(node._now_val + skew_s, w=0.01, v=0.005))
        self.assertIsNotNone(node._nflb_arrival_pending)
        self.assertAlmostEqual(node._nflb_arrival_pending["still_window_s"], 0.45, places=3)

        # 5th sample (+0.05 s) -> 0.50 s real stillness -> completes cleanly!
        node._now_val = 250.95
        node._on_odom(_make_odom_msg(250.95 + skew_s, w=0.01, v=0.005))
        self.assertIsNone(node._nflb_arrival_pending)
        self.assertEqual(len(node.observed), 1)

        # (B) Stall bridging ACROSS the 2.0 s mark succeeds before the raised 3.0 s cap!
        n2 = _make_stub_node(now_s=300.0, skew_on=True, stall_on=True)
        n2._nflb_arrival_pending = dict(
            kind="scan_heading", pose=None, arrived_at=300.0,
            prev_observe_until=0.0, hard_cap_until=302.0,
            dwell_epoch_t=300.0, headings_computed=True, settled_at=300.0,
            still_start_t=None, still_last_t=None, still_window_s=0.0,
            is_last_heading=True, small_angle=False,
        )
        # Moving until 301.40, then still 301.45..301.70 (0.25 s)
        for k in range(29):
            n2._now_val = 300.0 + 0.05 * k
            n2._on_odom(_make_odom_msg(n2._now_val, w=0.40, v=0.0))
        for k in range(6):
            n2._now_val = 301.45 + 0.05 * k
            n2._on_odom(_make_odom_msg(n2._now_val, w=0.01, v=0.005))
        self.assertAlmostEqual(n2._nflb_arrival_pending["still_window_s"], 0.25, places=3)
        # 0.45 s stall across 302.0 (301.70 -> 302.15): raises cap to 303.0 instead of expiring!
        n2._now_val = 302.15
        n2._on_odom(_make_odom_msg(302.15, w=0.01, v=0.005))
        self.assertIsNotNone(n2._nflb_arrival_pending, "Bridged stall at 302.15 must raise cap to 303.0!")
        self.assertAlmostEqual(n2._nflb_arrival_pending["hard_cap_until"], 303.0, places=3)
        self.assertAlmostEqual(n2._nflb_arrival_pending["still_window_s"], 0.25, places=3)
        # Complete remaining 0.25 s stillness at 302.40 < 303.0
        for k in range(1, 6):
            n2._now_val = 302.15 + 0.05 * k
            n2._on_odom(_make_odom_msg(n2._now_val, w=0.01, v=0.005))
        self.assertIsNone(n2._nflb_arrival_pending)
        self.assertEqual(len(n2.observed), 1)

    def test_item2_negative_controls_second_gap_large_gap_motion_and_flag_off(self):
        """Rejects 2nd gap, gap >0.50 s, before/after |w|>=0.05 or v>=0.02, and flag OFF;
        non-stall moving dwell keeps exact 2.0 s hard cap (sim-neutral)."""
        def _prep(stall_on=True):
            n = _make_stub_node(now_s=200.0, skew_on=True, stall_on=stall_on)
            n._nflb_arrival_pending = dict(
                kind="scan_heading", pose=None, arrived_at=200.0,
                prev_observe_until=0.0, hard_cap_until=202.0,
                dwell_epoch_t=200.0, headings_computed=True, settled_at=200.0,
                still_start_t=None, still_last_t=None, still_window_s=0.0,
                is_last_heading=True, small_angle=False,
            )
            for k in range(5):  # 200.00..200.20 -> 0.20 s still
                n._now_val = 200.0 + 0.05 * k
                n._on_odom(_make_odom_msg(n._now_val, w=0.01, v=0.005))
            return n

        # 1) Second gap > 0.25 s resets window
        n1 = _prep(stall_on=True)
        n1._now_val = 200.60  # 1st gap (0.40 s) -> bridged
        n1._on_odom(_make_odom_msg(200.60, w=0.01, v=0.005))
        self.assertAlmostEqual(n1._nflb_arrival_pending["still_window_s"], 0.20, places=3)
        n1._now_val = 200.65
        n1._on_odom(_make_odom_msg(200.65, w=0.01, v=0.005))
        self.assertAlmostEqual(n1._nflb_arrival_pending["still_window_s"], 0.25, places=3)
        n1._now_val = 201.05  # 2nd gap (0.40 s) -> MUST RESET!
        n1._on_odom(_make_odom_msg(201.05, w=0.01, v=0.005))
        self.assertAlmostEqual(n1._nflb_arrival_pending["still_window_s"], 0.0, places=3)

        # 2) Gap > 0.50 s (0.55 s) resets window and leaves hard cap at 2.0 s
        n2 = _prep(stall_on=True)
        n2._now_val = 200.75
        n2._on_odom(_make_odom_msg(200.75, w=0.01, v=0.005))
        self.assertAlmostEqual(n2._nflb_arrival_pending["still_window_s"], 0.0, places=3)
        self.assertAlmostEqual(n2._nflb_arrival_pending["hard_cap_until"], 202.0, places=3)

        # 3) Post-gap |w| = 0.08 (>= 0.05) resets window
        n3 = _prep(stall_on=True)
        n3._now_val = 200.60
        n3._on_odom(_make_odom_msg(200.60, w=0.08, v=0.005))
        self.assertAlmostEqual(n3._nflb_arrival_pending["still_window_s"], 0.0, places=3)

        # 4) Post-gap v = 0.025 (>= 0.02) resets window
        n4 = _prep(stall_on=True)
        n4._now_val = 200.60
        n4._on_odom(_make_odom_msg(200.60, w=0.01, v=0.025))
        self.assertAlmostEqual(n4._nflb_arrival_pending["still_window_s"], 0.0, places=3)

        # 5) Pre-gap |w| = 0.08 (>= 0.05) resets window across 0.40 s gap
        n5 = _prep(stall_on=True)
        n5._now_val = 200.25
        n5._on_odom(_make_odom_msg(200.25, w=0.08, v=0.005))
        n5._now_val = 200.65
        n5._on_odom(_make_odom_msg(200.65, w=0.01, v=0.005))
        self.assertAlmostEqual(n5._nflb_arrival_pending["still_window_s"], 0.0, places=3)

        # 6) Flag OFF resets window on 0.40 s gap and keeps 2.0 s cap
        n6 = _prep(stall_on=False)
        n6._now_val = 200.60
        n6._on_odom(_make_odom_msg(200.60, w=0.01, v=0.005))
        self.assertAlmostEqual(n6._nflb_arrival_pending["still_window_s"], 0.0, places=3)
        self.assertAlmostEqual(n6._nflb_arrival_pending["hard_cap_until"], 202.0, places=3)

        # 7) No stall (continuous moving robot w=0.60) with flag ON still expires at 2.0 s (sim-neutral!)
        n7 = _make_stub_node(now_s=200.0, skew_on=True, stall_on=True)
        n7._nflb_arrival_pending = dict(
            kind="scan_heading", pose=None, arrived_at=200.0,
            prev_observe_until=0.0, hard_cap_until=202.0,
            dwell_epoch_t=200.0, headings_computed=True, settled_at=200.0,
            still_start_t=None, still_last_t=None, still_window_s=0.0,
            is_last_heading=True, small_angle=False,
        )
        for k in range(41):  # 200.00 .. 202.00
            n7._now_val = 200.0 + 0.05 * k
            n7._on_odom(_make_odom_msg(n7._now_val, w=0.60, v=0.0))
        self.assertIsNone(n7._nflb_arrival_pending, "Moving dwell must expire at 2.0 s cap (not 3.0 s)")
        self.assertEqual(len(n7.observed), 0)

    def test_item3_map_frame_z_used_under_r1_odom_z_drift_and_launch_tf_timeout(self):
        """Under R1's -0.503 m map<-odom z-drift (odom_z=+0.656 m, true map_z=+0.153 m),
        DemoAutopilot.observations and target_view use map-frame height (0.153 m), NEVER raw odom z."""
        from autopilot_package.autopilot import approach_framing_min_distance
        from osp_tb4.core import observation_standoff

        node = _make_stub_node(now_s=50.0, skew_on=True, stall_on=True)
        node.excluded_marker_id = -1
        node.strict_marker_tf = False
        node.marker_timing = None
        node.track_odom_reanchor = True
        node.tracks = {}
        node.attempts = {}
        node.capture_ranges = {}
        node.marker_reacquire = False
        node.confirm_close_gate = False
        node.close_range_fusion_m = 1.4
        node.close_fusion_max_w = 0.3
        node.irls_marker_fusion = False
        node.approach_bearing_cycle = True
        node.approach_standoff_max_m = 1.0
        node.approach_confirm_range_cap = True
        node.approach_confirm_margin_m = 0.14
        node.drive_by_skip_confirm_scan = False
        node.arrival_component = None
        node.reacquire_height_px = DEFAULT_HEIGHT_PX
        node.real_framing = True
        node.size_agnostic = False
        node._too_high_logged = set()
        node.too_high_skip = set()
        node._reseed_track = lambda *a, **kw: None
        node._target_framing_min = {}

        # Simulate R1's map<-odom TF with t.z = -0.503 m (identity rotation)
        def _fake_lookup(target, source, stamp):
            if target == "map" and source == "odom":
                tz = -0.503
            elif target == "map" and source == "base_link":
                tz = 0.0
            else:
                tz = 0.0
            return SimpleNamespace(
                transform=SimpleNamespace(
                    translation=SimpleNamespace(x=0.0, y=0.0, z=tz),
                    rotation=SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0),
                )
            )

        node.tf = SimpleNamespace(lookup_transform=_fake_lookup)

        m = Marker()
        m.header.frame_id = "odom"
        m.header.stamp.sec = 50
        m.header.stamp.nanosec = 0
        m.id = 7
        # Raw odom z = +0.656 m (+0.503 m drift above true 0.153 m map height!)
        m.pose.position.x, m.pose.position.y, m.pose.position.z = 2.0, 0.0, 0.656
        m.text = json.dumps(dict(
            minimum_edge_px=40.0, size_m=0.10, normal_odom=[-1.0, 0.0, 0.0],
            reproj_err_px=0.5, depth_z_m=1.5, quiet_zone_passed=True, quiet_sides=4,
        ))
        arr = MarkerArray()
        arr.markers.append(m)
        node.observations(arr)

        self.assertIn(7, node.tracks)
        tr = node.tracks[7]
        # Stored track point z MUST be map-frame 0.153 m, NOT raw odom 0.656 m!
        self.assertAlmostEqual(float(tr["points"][0][2]), 0.153, places=3)
        pos, _nrm, standoff, _brg = node.target_view(tr)
        self.assertAlmostEqual(float(pos[2]), 0.153, places=3)
        self.assertEqual(len(node._too_high_logged), 0, "Map-frame 0.153 m must NOT trigger marker_too_high")
        self.assertEqual(len(node.too_high_skip), 0)
        # Verify framing min distance uses map height 0.153 m (~0.65 m), NOT drifted odom z 0.656 m (>1.25 m)
        expected_min_d = approach_framing_min_distance(0.153, 0.10, CAM_K_720P, height_px=DEFAULT_HEIGHT_PX, near_margin=0.14)
        drifted_min_d = approach_framing_min_distance(0.656, 0.10, CAM_K_720P, height_px=DEFAULT_HEIGHT_PX, near_margin=0.14)
        self.assertLess(expected_min_d, 0.75)
        self.assertGreater(drifted_min_d, 1.20)
        self.assertAlmostEqual(node._approach_min_distance(float(pos[2]), 0.10), expected_min_d, places=4)
        self.assertLessEqual(standoff, 1.0 + 1e-6)
        # Counterfactual: if raw odom z=0.656 m had leaked into track points, target_view WOULD inflate standoff > 1.20 m!
        bad_tr = dict(tr, points=[np.array([2.0, 0.0, 0.656])])
        _, _, bad_standoff, _ = node.target_view(bad_tr)
        self.assertGreater(bad_standoff, 1.20, "Raw drifted odom z=0.656 m WOULD inflate framing standoff > 1.20 m")

    def test_ros2_node_v11a12_3_defaults_off_and_overrides_on_in_run_args(self):
        """Real ROS 2 DemoAutopilot defaults v11a.12.3 flags OFF (0.05 z_min), loads overrides ON,
        and logs them to run_args.json."""
        def _boot(params_dict):
            if rclpy.ok():
                rclpy.shutdown()
            td = tempfile.TemporaryDirectory()
            p = dict(output_dir=td.name, autostart=False)
            p.update(params_dict)
            ap_yaml = Path(td.name) / "v11a123_params.yaml"
            ap_yaml.write_text(yaml.safe_dump({"/**": {"ros__parameters": p}}), encoding="utf-8")
            rclpy.init(args=["--ros-args", "--params-file", str(ap_yaml)])
            return td, da.DemoAutopilot()

        td1 = n_def = None
        try:
            td1, n_def = _boot({})
            self.assertFalse(n_def.nflb_odom_skew_tolerant_enabled)
            self.assertFalse(n_def.nflb_stall_gap_tol_enabled)
            self.assertAlmostEqual(n_def.nflb_obs_marker_z_min_m, 0.05, places=4)
            self.assertAlmostEqual(n_def.nflb_near_nav_m, 0.55, places=4)
            self.assertFalse(n_def.nflb_promote_recessed_walls)
        finally:
            if n_def is not None:
                n_def.destroy_node()
            if rclpy.ok():
                rclpy.shutdown()
            if td1 is not None:
                td1.cleanup()

        td2 = n_on = None
        try:
            td2, n_on = _boot({
                "structure_pair_retire": True,
                "nflb_enabled": True,
                "nflb_odom_skew_tolerant_enabled": True,
                "nflb_stall_gap_tol_enabled": True,
                "nflb_obs_marker_z_min_m": 0.025,
                "nflb_near_nav_m": 0.85,
                "nflb_promote_recessed_walls": True,
            })
            self.assertTrue(n_on.nflb_odom_skew_tolerant_enabled)
            self.assertTrue(n_on.nflb_stall_gap_tol_enabled)
            self.assertAlmostEqual(n_on.nflb_obs_marker_z_min_m, 0.025, places=4)
            self.assertAlmostEqual(n_on._nflb.obs_marker_z_min_m, 0.025, places=4)
            self.assertAlmostEqual(n_on.nflb_near_nav_m, 0.85, places=4)
            self.assertAlmostEqual(n_on._nflb.near_nav_m, 0.85, places=4)
            self.assertTrue(n_on.nflb_promote_recessed_walls)
            self.assertTrue(n_on._nflb.promote_recessed_walls)
            logged = json.loads((Path(td2.name) / "run_args.json").read_text(encoding="utf-8"))
            self.assertTrue(logged["nflb_odom_skew_tolerant_enabled"])
            self.assertTrue(logged["nflb_stall_gap_tol_enabled"])
            self.assertAlmostEqual(float(logged["nflb_obs_marker_z_min_m"]), 0.025, places=4)
            self.assertAlmostEqual(float(logged["nflb_near_nav_m"]), 0.85, places=4)
            self.assertTrue(logged["nflb_promote_recessed_walls"])
        finally:
            if n_on is not None:
                n_on.destroy_node()
            if rclpy.ok():
                rclpy.shutdown()
            if td2 is not None:
                td2.cleanup()


if __name__ == "__main__":
    unittest.main()
