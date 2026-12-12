"""Unit tests for v11a.12.7 (built on 4cdfc82 / combo-v11a.12.5):
  1. Split near_nav gate in `_extract_boundary_faces`:
     - `nflb_near_nav_occ_max_m = 0.85` keeps occupied wall faces recessed ~0.68 m behind
       furniture (r07 #89 geometry) that default 0.55 m deletes.
     - `nflb_near_nav_unk_max_m = 0.55` still drops unknown (-1) frontiers at 0.70 m (avoiding
       the furniture-crack shadow bloat that regressed broad widening in W3's 290-trial study).
  2. Deep-pocket-only T1 compact promotion (`nflb_recessed_pocket_promote_enabled = True`,
     `nflb_recessed_pocket_dn_thresh_m = 0.50`):
     - Deep recessed wall pockets (dist_to_nav > 0.50 m, e.g. 0.68 m behind bench) are promoted
       to Tier-1 `compact` (weight 2.5) and get a 3D-clear Tier-1 tour stop.
     - Shallow pockets (dist_to_nav <= 0.50 m) and walls behind furniture within 1.0 m whose
       front is <= 0.50 m from nav_comp are NOT promoted (stay Tier-2 `wall`, weight 0.25).
  3. Flags-OFF exact equivalence to v11a.12.5 (`4cdfc82`):
     - Code defaults (`near_nav_occ_max_m=0.55`, `near_nav_unk_max_m=0.55`,
       `recessed_pocket_promote_enabled=False`, `promote_recessed_walls=False`) produce
       identical boundary patches, tiers, weights, planned tours, and `next_pose` selections.
  4. Arm config & static v11a.11.2 F2 freshness restoration:
     - `arms_hc_combo.json` turns `nflb_odom_skew_tolerant_enabled=false` and
       `nflb_stall_gap_tol_enabled=false`, restoring the static `[now - 0.20, now + 0.05]`
       F2 freshness window (zero new clock code), turns on the occ/unk split & pocket-only
       promotion, keeps rejected broad widening / 1 m ray OFF, and preserves all 12.5 settings.
"""

import json
import math
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy import ndimage

DEMO_DIR = Path(__file__).resolve().parent
WS_SRC_DIR = DEMO_DIR.parent / "ws_src"
for _p in (DEMO_DIR, WS_SRC_DIR / "autopilot_package", WS_SRC_DIR / "osp_tb4"):
    _sp = str(_p)
    if _sp not in sys.path:
        sys.path.insert(0, _sp)

from nflb_sweep import (
    DEFAULT_FX,
    DEFAULT_HEIGHT_PX,
    DEFAULT_WIDTH_PX,
    NflbSweepPlanner,
    _batch_los_clear,
    _bordered_clearance_m,
    _camera_xy_for_yaw,
    _reachable_free_mask,
    _world_to_rc,
)

try:
    import rclpy
    import yaml
    from nav_msgs.msg import Odometry
    import demo_autopilot as da

    HAS_ROS = True
except Exception:
    HAS_ROS = False


CAM_K_720P = np.array(
    [[DEFAULT_FX, 0.0, 640.0], [0.0, DEFAULT_FX, 360.0], [0.0, 0.0, 1.0]],
    dtype=np.float64,
)


def _make_room(w_m=12.0, h_m=8.0, res=0.05):
    cols = int(round(w_m / res))
    rows = int(round(h_m / res))
    g = np.zeros((rows, cols), dtype=np.int16)
    g[:2, :] = 100
    g[-2:, :] = 100
    g[:, :2] = 100
    g[:, -2:] = 100

    def paint(x0, x1, y0, y1, val=100):
        c0 = max(0, int(round(x0 / res)))
        c1 = min(cols, int(round(x1 / res)))
        r0 = max(0, int(round(y0 / res)))
        r1 = min(rows, int(round(y1 / res)))
        g[r0:r1, c0:c1] = val

    return g, res, (0.0, 0.0, 0.0), paint


def _compute_dist_to_nav(grid, res, origin, robot_xy):
    free_mask = _reachable_free_mask(grid, res, origin, robot_xy)
    clr = _bordered_clearance_m(free_mask, res)
    nav_core = clr >= 0.26
    h, w = grid.shape[:2]
    r_a, c_a = _world_to_rc(np.array([[robot_xy[0], robot_xy[1]]]), res, origin)
    rr, cc = int(r_a[0]), int(c_a[0])
    nlab, _ = ndimage.label(nav_core)
    nav_comp = nlab == nlab[rr, cc]
    return ndimage.distance_transform_edt(~nav_comp) * res, free_mask


class TestV11a127RecessedSplitPure(unittest.TestCase):
    def test_code_defaults_are_off_and_match_12_5(self):
        pl = NflbSweepPlanner()
        self.assertAlmostEqual(pl.near_nav_m, 0.55, places=4)
        self.assertAlmostEqual(pl.near_nav_occ_max_m, 0.55, places=4)
        self.assertAlmostEqual(pl.near_nav_unk_max_m, 0.55, places=4)
        self.assertFalse(pl.recessed_pocket_promote_enabled)
        self.assertAlmostEqual(pl.recessed_pocket_dn_thresh_m, 0.50, places=4)
        self.assertFalse(pl.promote_recessed_walls)

    def test_recessed_068m_kept_and_promoted_unknown_070m_dropped_shallow_le050m_not_promoted(self):
        """Core W3 290-trial geometry checks in a single deterministic room:
        1. Occupied south-sill wall recessed ~0.68 m behind bench (r07 #89 geometry):
           - Default OFF (0.55/0.55): dropped (0 patches).
           - 12.7 split + pocket promotion (occ=0.85, unk=0.55, dn>0.50): extracted, promoted
             to Tier-1 compact (wt=2.5), and receives a 3D-clear Tier-1 tour stop.
        2. Unknown (-1) frontier inside a furniture crack at ~0.70 m from nav_comp:
           - Broad near_nav_m=0.85 (rejected): extracts phantom T1 shadow (wt=4.0) patch(es).
           - 12.7 split (occ=0.85, unk=0.55): STILL DROPPED (0 unknown patches at 0.70 m)!
           - Control: unknown frontier at ~0.30 m (<= 0.55 m) IS still extracted as T1 shadow.
        3. Shallow pocket / wall behind obstacle with front dist_to_nav <= 0.50 m:
           - 12.7 pocket-only promotion (dn>0.50, 1 m ray OFF): NOT promoted (stays T2 wall 0.25).
           - Control: rejected 1 m ray (`promote_recessed_walls=True`) WOULD falsely promote it.
        """
        raw, res, origin, paint = _make_room(12.0, 8.0, res=0.05)
        robot_xy = (6.0, 4.0)

        # (1) Deep recessed south sill (r07 #89 geometry):
        #     South perimeter wall at y in [0.00, 0.10]. Bench (1.45 m wide, matching r07 bench1128_south_sill)
        #     occupies y in [0.35, 0.50], x in [4.00, 5.45] (0.25 m slot behind bench -> nav_core starts
        #     at y >= 0.76 m -> wall boundary at y=0.075 has dist_to_nav ~0.68 m, front_pt y=0.20 has
        #     dist_to_nav ~0.58-0.60 m, strictly > 0.55 m and <= 0.85 m, with keyhole LOS around bench ends!).
        paint(4.00, 5.45, 0.35, 0.50, 100)

        # (2a) Deep unknown (-1) crack at exact ~0.70 m from nav_comp (west side, x in [0.10, 0.35], y in [3.40, 4.40]):
        #      Baffle wall at x in [0.55, 0.85], y in [2.60, 5.20] extends past both ends so EVERY
        #      cell of the unknown (-1) frontier sits at dist_to_nav ~ 0.70 m (> 0.55 m, <= 0.85 m)!
        paint(0.10, 0.35, 3.40, 4.40, -1)
        paint(0.55, 0.85, 2.60, 5.20, 100)

        # (2b) Control near unknown (-1) frontier at ~0.30 m from nav_comp (east side, x in [11.65, 11.90], y in [3.50, 4.30]):
        paint(11.65, 11.90, 3.50, 4.30, -1)

        # (3) Shallow obstacle in front of north wall (y in [7.90, 8.00]):
        #     Desk leg / table edge at y in [7.20, 7.35], x in [2.00, 3.40] sits 0.55 m in front of
        #     north wall -> gap is 0.55 m >= 0.52 m, so nav_core fits inside OR dist_to_nav at
        #     north wall front_pt (y=7.78) is <= 0.48 m (shallow <= 0.50 m!), while a 1.0 m ray hits it!
        #     Also place a thin shallow rail at y in [7.65, 7.70], x in [7.00, 7.90] (0.20 m from north wall
        #     -> dist_to_nav at front_pt y=7.805 is ~0.45 m, strictly > 0.30 m and <= 0.50 m!).
        paint(2.00, 3.40, 7.20, 7.35, 100)
        paint(7.00, 7.90, 7.65, 7.70, 100)

        dn, free_mask = _compute_dist_to_nav(raw, res, origin, robot_xy)

        # Verify exact geometric dist_to_nav values directly on the grid!
        r_sill_wall, c_sill_wall = _world_to_rc(np.array([[4.75, 0.075]]), res, origin)
        dn_sill_wall = float(dn[int(r_sill_wall[0]), int(c_sill_wall[0])])
        self.assertGreater(dn_sill_wall, 0.62, f"Expected deep recessed sill wall ~0.68 m, got {dn_sill_wall:.3f} m")
        self.assertLess(dn_sill_wall, 0.80, f"Expected deep recessed sill wall <= 0.80 m, got {dn_sill_wall:.3f} m")
        r_sill_fp, c_sill_fp = _world_to_rc(np.array([[4.75, 0.195]]), res, origin)
        dn_sill_fp = float(dn[int(r_sill_fp[0]), int(c_sill_fp[0])])
        self.assertGreater(dn_sill_fp, 0.55, f"Expected deep recessed sill front_pt > 0.55 m, got {dn_sill_fp:.3f} m")

        r_unk70, c_unk70 = _world_to_rc(np.array([[0.40, 3.90]]), res, origin)
        dn_unk70 = float(dn[int(r_unk70[0]), int(c_unk70[0])])
        self.assertTrue(bool(free_mask[int(r_unk70[0]), int(c_unk70[0])]))
        self.assertGreater(dn_unk70, 0.58, f"Expected deep unknown crack ~0.70 m, got {dn_unk70:.3f} m")
        self.assertLess(dn_unk70, 0.82, f"Expected deep unknown crack <= 0.82 m, got {dn_unk70:.3f} m")

        r_sh1, c_sh1 = _world_to_rc(np.array([[2.70, 7.805]]), res, origin)
        dn_sh1 = float(dn[int(r_sh1[0]), int(c_sh1[0])])
        self.assertLessEqual(dn_sh1, 0.50, f"Expected shallow wall behind 0.70 m obstacle <= 0.50 m, got {dn_sh1:.3f} m")

        r_sh2, c_sh2 = _world_to_rc(np.array([[7.25, 7.805]]), res, origin)
        dn_sh2 = float(dn[int(r_sh2[0]), int(c_sh2[0])])
        self.assertGreater(dn_sh2, 0.30, f"Expected shallow pocket > 0.30 m, got {dn_sh2:.3f} m")
        self.assertLessEqual(dn_sh2, 0.50, f"Expected shallow pocket <= 0.50 m, got {dn_sh2:.3f} m")

        common_kw = dict(
            patch_weighting_enabled=True,
            heading_set_cover_enabled=True,
            tier2_in_tail_enabled=True,
            t1_strict_stage3=True,
            yaw_departure_opt_enabled=True,
        )
        pl_def = NflbSweepPlanner(**common_kw)
        pl_broad = NflbSweepPlanner(**common_kw, near_nav_m=0.85, promote_recessed_walls=True)
        pl_127 = NflbSweepPlanner(
            **common_kw,
            near_nav_occ_max_m=0.85,
            near_nav_unk_max_m=0.55,
            recessed_pocket_promote_enabled=True,
            recessed_pocket_dn_thresh_m=0.50,
        )

        p_def = pl_def.extract_unseen_patches(raw, res, origin, robot_xy=robot_xy, map_key=("t127", "def"))
        p_broad = pl_broad.extract_unseen_patches(raw, res, origin, robot_xy=robot_xy, map_key=("t127", "broad"))
        p_127 = pl_127.extract_unseen_patches(raw, res, origin, robot_xy=robot_xy, map_key=("t127", "127"))

        # Check (1): deep recessed sill (~0.68 m behind bench)
        def _sill_patches(ps):
            return [p for p in ps if 4.15 <= p.xy[0] <= 5.10 and p.xy[1] <= 0.25 and p.normal[1] > 0.7]

        self.assertEqual(len(_sill_patches(p_def)), 0, "Default 0.55 m deletes recessed ~0.68 m sill")
        sill_127 = _sill_patches(p_127)
        self.assertGreater(len(sill_127), 0, "12.7 occ=0.85 MUST keep recessed ~0.68 m sill")
        for sp in sill_127:
            self.assertEqual(sp.tier, 1, "Deep recessed sill (dn > 0.50 m) MUST be promoted to Tier-1")
            self.assertEqual(sp.kind, "compact")
            self.assertAlmostEqual(sp.weight, 2.5, places=3)

        # Check (2): unknown frontier at ~0.70 m STILL DROPPED under split (while broad 0.85 extracts it!)
        def _deep_unk_patches(ps):
            return [p for p in ps if p.is_unknown_edge and p.xy[0] <= 0.50 and 3.10 <= p.xy[1] <= 4.70]

        self.assertGreater(len(_deep_unk_patches(p_broad)), 0, "Broad near_nav=0.85 extracts phantom 0.70 m crack shadow")
        self.assertEqual(
            len(_deep_unk_patches(p_127)), 0,
            "12.7 split (unk=0.55) MUST drop unknown frontier at ~0.70 m!",
        )
        # Near unknown frontier (~0.30 m <= 0.55 m) IS still extracted as T1 shadow (4.0)
        near_unk_127 = [p for p in p_127 if p.is_unknown_edge and p.xy[0] >= 11.40 and 3.40 <= p.xy[1] <= 4.40]
        self.assertGreater(len(near_unk_127), 0, "Unknown frontier within 0.55 m MUST still be extracted")
        for np_u in near_unk_127:
            self.assertEqual(np_u.tier, 1)
            self.assertEqual(np_u.kind, "shadow")
            self.assertAlmostEqual(np_u.weight, 4.0, places=3)

        # Check (3): shallow pocket (<= 0.50 m) and wall 0.70 m behind obstacle are NOT promoted in 12.7!
        def _shallow_wall_behind_070(ps):
            return [p for p in ps if 2.15 <= p.xy[0] <= 3.25 and p.xy[1] >= 7.75 and p.normal[1] < -0.7]

        def _shallow_pocket_046(ps):
            return [p for p in ps if 7.10 <= p.xy[0] <= 7.80 and p.xy[1] >= 7.75 and p.normal[1] < -0.7]

        # Rejected 1 m ray WOULD falsely promote the wall behind the 0.70 m obstacle!
        broad_sh1 = _shallow_wall_behind_070(p_broad)
        self.assertGreater(len(broad_sh1), 0)
        self.assertTrue(any(p.tier == 1 for p in broad_sh1), "Control: rejected 1 m ray promotes shallow wall behind 0.70 m desk")

        # 12.7 deep-pocket-only promotion keeps BOTH shallow pockets at Tier-2 wall (0.25)!
        sh1_127 = _shallow_wall_behind_070(p_127)
        self.assertGreater(len(sh1_127), 0)
        for p in sh1_127:
            self.assertEqual(p.tier, 2, "Wall with dist_to_nav <= 0.50 m must NOT be promoted in 12.7")
            self.assertEqual(p.kind, "wall")
            self.assertAlmostEqual(p.weight, 0.25, places=3)

        sh2_127 = _shallow_pocket_046(p_127)
        self.assertGreater(len(sh2_127), 0)
        for p in sh2_127:
            self.assertEqual(p.tier, 2, f"Shallow pocket (dn={dn_sh2:.3f} <= 0.50 m) must NOT be promoted in 12.7")
            self.assertEqual(p.kind, "wall")
            self.assertAlmostEqual(p.weight, 0.25, places=3)

        # Check (4): 12.7 plans a 3D-clear Tier-1 tour stop covering the deep recessed sill
        tour = pl_127.plan_tour(
            raw, res, origin, robot_xy,
            scene_grid=raw, reach_clearance=0.28,
            camera_k=CAM_K_720P, width_px=DEFAULT_WIDTH_PX, height_px=DEFAULT_HEIGHT_PX,
            map_key=("t127", "127"), now_s=260.0, remaining_time_s=300.0,
        )
        sill_keys = {pl_127._patch_key(sp) for sp in sill_127}
        cover_poses = [
            pose for pose in tour
            if any(pl_127._patch_key(tp) in sill_keys for tp in pose.target_patches)
        ]
        self.assertGreater(len(cover_poses), 0, "12.7 MUST plan a stop covering the deep recessed sill")
        self.assertEqual(cover_poses[0].tier, 1)
        cam_xy = _camera_xy_for_yaw(cover_poses[0].xy, cover_poses[0].yaw)
        covered_sill = [tp for tp in cover_poses[0].target_patches if pl_127._patch_key(tp) in sill_keys]
        los_ok = _batch_los_clear(
            raw, res, origin, cam_xy,
            np.array([tp.xy for tp in covered_sill], dtype=np.float64),
            target_normals=np.array([tp.normal for tp in covered_sill], dtype=np.float64),
        )
        self.assertTrue(bool(np.all(los_ok)), "Planned stop for deep recessed sill must have clear LOS around bench")

    def test_flags_off_exact_equivalence_to_v11a12_5(self):
        """With 12.7 flags OFF (code defaults: occ=0.55, unk=0.55, pocket_promote=False),
        boundary extraction, patch tiers/weights, tour planning, and next_pose MUST be
        bit-for-bit identical to v11a.12.5 (`near_nav_m=0.55`, `promote_recessed_walls=False`)."""
        raw, res, origin, paint = _make_room(12.0, 8.0, res=0.05)
        paint(4.00, 5.45, 0.35, 0.55, 100)       # bench in front of south sill
        paint(0.10, 0.35, 3.20, 4.60, -1)        # deep unknown crack
        paint(0.45, 0.65, 3.20, 4.60, 100)       # baffle
        paint(7.50, 8.30, 3.00, 3.80, 100)       # compact freestanding box
        paint(11.65, 11.90, 3.50, 4.30, -1)      # near unknown frontier

        v12_5_kw = dict(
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
            latency_order_enabled=True,
            prefix_cliff_guard_enabled=True,
            t1_strict_stage3=True,
            latency_first_orienteering=True,
            lfo_alpha=1.0,
            verify_weak_seen_enabled=True,
            t3_opportunistic_heading_enabled=True,
            yaw_departure_opt_enabled=True,
        )
        # Explicit 12.5 baseline kwargs vs 12.7 code defaults (no new kwargs passed)
        pl_125 = NflbSweepPlanner(**v12_5_kw, near_nav_m=0.55, promote_recessed_walls=False)
        pl_def = NflbSweepPlanner(**v12_5_kw)
        # Explicit 12.7 OFF kwargs
        pl_off = NflbSweepPlanner(
            **v12_5_kw,
            near_nav_occ_max_m=0.55,
            near_nav_unk_max_m=0.55,
            recessed_pocket_promote_enabled=False,
            recessed_pocket_dn_thresh_m=0.50,
        )

        robot_xy = (6.0, 4.0)
        b_125 = pl_125._extract_boundary_faces(raw, res, origin, robot_xy=robot_xy, map_key=("eq", 1))
        b_def = pl_def._extract_boundary_faces(raw, res, origin, robot_xy=robot_xy, map_key=("eq", 1))
        b_off = pl_off._extract_boundary_faces(raw, res, origin, robot_xy=robot_xy, map_key=("eq", 1))

        def _sig_patches(bdict):
            return [
                (round(p.xy[0], 6), round(p.xy[1], 6), round(p.normal[0], 6), round(p.normal[1], 6),
                 p.face_bin, p.tier, p.kind, round(p.weight, 6), p.is_unknown_edge, p.cell_keys)
                for p in bdict["all_patches"]
            ]

        self.assertEqual(_sig_patches(b_def), _sig_patches(b_125))
        self.assertEqual(_sig_patches(b_off), _sig_patches(b_125))

        # Step through observe_camera + next_pose for 3 steps and confirm exact equivalence
        for step, (rxy, yaw, rem_s) in enumerate([
            ((6.0, 4.0), 0.0, 300.0),
            ((6.0, 4.0), 1.57, 260.0),
            ((5.0, 5.0), -1.57, 120.0),
        ]):
            for pl in (pl_125, pl_def, pl_off):
                pl.observe_camera(
                    rxy, yaw, raw, res, origin,
                    scene_grid=raw, camera_k=CAM_K_720P,
                    width_px=DEFAULT_WIDTH_PX, height_px=DEFAULT_HEIGHT_PX,
                    w_speed_rad_s=0.0,
                )
            p125 = pl_125.next_pose(
                raw, res, origin, rxy, scene_grid=raw, reach_clearance=0.28,
                camera_k=CAM_K_720P, width_px=DEFAULT_WIDTH_PX, height_px=DEFAULT_HEIGHT_PX,
                map_key=("eq", step + 2), now_s=260.0 + 20.0 * step, remaining_time_s=rem_s,
            )
            pdef = pl_def.next_pose(
                raw, res, origin, rxy, scene_grid=raw, reach_clearance=0.28,
                camera_k=CAM_K_720P, width_px=DEFAULT_WIDTH_PX, height_px=DEFAULT_HEIGHT_PX,
                map_key=("eq", step + 2), now_s=260.0 + 20.0 * step, remaining_time_s=rem_s,
            )
            poff = pl_off.next_pose(
                raw, res, origin, rxy, scene_grid=raw, reach_clearance=0.28,
                camera_k=CAM_K_720P, width_px=DEFAULT_WIDTH_PX, height_px=DEFAULT_HEIGHT_PX,
                map_key=("eq", step + 2), now_s=260.0 + 20.0 * step, remaining_time_s=rem_s,
            )

            def _sig_pose(pose):
                if pose is None:
                    return None
                return (round(pose.xy[0], 6), round(pose.xy[1], 6), round(pose.yaw, 6), pose.tier, pose.patch_count)

            self.assertEqual(_sig_pose(pdef), _sig_pose(p125))
            self.assertEqual(_sig_pose(poff), _sig_pose(p125))
            self.assertEqual(pl_def.seen_face_bins, pl_125.seen_face_bins)
            self.assertEqual(pl_def.clean_seen_face_bins, pl_125.clean_seen_face_bins)
            self.assertEqual(pl_off.seen_face_bins, pl_125.seen_face_bins)
            self.assertEqual(pl_off.clean_seen_face_bins, pl_125.clean_seen_face_bins)

    def test_v11a12_7_arm_json_exact_settings(self):
        arm_path = Path(__file__).resolve().parents[3] / "arms_hc_combo.json"
        arm = json.loads(arm_path.read_text(encoding="utf-8"))[0]
        ovr = arm["overrides"]
        env = arm["extra_env"]
        # Adaptive clock skew & stall gap OFF (restoring static v11a.11.2 F2 window)
        self.assertFalse(ovr["nflb_odom_skew_tolerant_enabled"])
        self.assertFalse(ovr["nflb_stall_gap_tol_enabled"])
        # W3 recessed-wall split + deep-pocket-only promotion ON
        self.assertAlmostEqual(float(ovr["nflb_near_nav_occ_max_m"]), 0.85, places=4)
        self.assertAlmostEqual(float(ovr["nflb_near_nav_unk_max_m"]), 0.55, places=4)
        self.assertTrue(ovr["nflb_recessed_pocket_promote_enabled"])
        self.assertAlmostEqual(float(ovr["nflb_recessed_pocket_dn_thresh_m"]), 0.50, places=4)
        # Rejected broad widening & 1 m ray OFF / unset
        self.assertNotIn("nflb_near_nav_m", ovr)
        self.assertNotIn("nflb_promote_recessed_walls", ovr)
        # Everything else identical to v11a.12.5
        self.assertAlmostEqual(float(arm["max_w"]), 0.73, places=4)
        self.assertAlmostEqual(float(arm["scan_w"]), 0.53, places=4)
        self.assertTrue(ovr["nflb_goal_checker_enabled"])
        self.assertEqual(env["TB4_NFLB_GOAL_CHECKER"], "1")
        self.assertEqual(env["TB4_NFLB_XY_TOL"], "0.22")
        self.assertEqual(env["TB4_MIN_APPROACH_SPEED"], "0.20")
        self.assertEqual(env["TB4_BEHAVIOR_CYCLE_HZ"], "20.0")
        self.assertTrue(ovr["nflb_yaw_departure_opt_enabled"])
        self.assertTrue(ovr["approach_retry_cap_enabled"])
        self.assertTrue(ovr["pinched_start_retrace_enabled"])
        self.assertEqual(env["TB4_ARUCO_TF_TIMEOUT_S"], "0.15")
        self.assertAlmostEqual(float(ovr["nflb_obs_marker_z_min_m"]), 0.025, places=4)
        self.assertFalse(ovr["nflb_settled_arrival_enabled"])
        self.assertFalse(ovr["nflb_fast_scan_turn_enabled"])
        self.assertEqual(env["TB4_SCAN_FAST_TURN"], "0")
        self.assertFalse(ovr["nflb_still_gated_dwell_enabled"])
        self.assertFalse(ovr["nflb_precompute_next_enabled"])
        self.assertEqual(env["TB4_NAV2_C6_RPP_SMAC_TRIM"], "0")
        self.assertNotIn("TB4_NFLB_YAW_TOL", env)
        self.assertNotIn("TB4_VELOCITY_TIMEOUT", env)


@unittest.skipUnless(HAS_ROS, "ROS2 runtime required")
class TestV11a127RecessedSplitROS(unittest.TestCase):
    def test_static_v11a11_2_f2_freshness_window_restored_when_skew_flag_off(self):
        """With `nflb_odom_skew_tolerant_enabled=False` (v11a.12.7 arm), `_nflb_observe_camera`
        uses the untouched static v11a.11.2 `[now - 0.20, now + 0.05]` & `wall_age <= 1.0 s` window,
        which accepts W5's real-bag max offset (+35.6 ms) and rejects outside [-0.20, +0.05]."""
        raw, res, origin, _ = _make_room(10.0, 8.0, res=0.05)

        def _check(stamp_s, wall_age_s=0.0):
            node = da.DemoAutopilot.__new__(da.DemoAutopilot)
            node.nflb_enabled = True
            node.nflb_odom_skew_tolerant_enabled = False
            node.nflb_stall_gap_tol_enabled = False
            node._nflb = NflbSweepPlanner(verify_weak_seen_enabled=True, obs_vfov_envelope_enabled=True)
            node.map_msg = object()
            node.map_version = 1
            node.raised = None
            node.camera_k = CAM_K_720P
            node.camera_width_px = DEFAULT_WIDTH_PX
            node.camera_height_px = DEFAULT_HEIGHT_PX
            node.scan_half_fov = lambda: 0.56
            node._seen_cam_xy = (8.0, 4.0)
            node._camera_yaw = 0.0
            node.grid_info = lambda: (raw, res, origin)
            node.now = lambda: 100.0
            node.odom_w = 0.0
            node.odom_v = 0.0
            node.odom_ros_t = stamp_s
            node.odom_wall = time.monotonic() - wall_age_s
            node._nflb_observe_camera()
            return len(node._nflb.clean_seen_face_bins) > 0

        self.assertTrue(_check(99.80), "Lower edge now - 0.20 s accepted")
        self.assertTrue(_check(100.0356), "Real raw-bag max +35.6 ms accepted")
        self.assertTrue(_check(100.05), "Upper edge now + 0.05 s accepted")
        self.assertFalse(_check(99.79), "Below now - 0.20 s rejected")
        self.assertFalse(_check(100.06), "Above now + 0.05 s rejected")
        self.assertFalse(_check(100.0, wall_age_s=1.05), "wall_age > 1.0 s rejected")
        self.assertFalse(_check(0.0), "Zero stamp rejected")

    def test_ros2_node_v11a12_7_defaults_off_and_arm_overrides_logged(self):
        """Real ROS 2 DemoAutopilot defaults all 12.7 recessed-wall split/pocket params OFF,
        loads the 12.7 arm overrides onto `_nflb`, and logs them into `run_args.json`."""
        arm_path = Path(__file__).resolve().parents[3] / "arms_hc_combo.json"
        arm = json.loads(arm_path.read_text(encoding="utf-8"))[0]

        def _boot(params_dict):
            if rclpy.ok():
                rclpy.shutdown()
            td = tempfile.TemporaryDirectory()
            p = dict(output_dir=td.name, autostart=False, structure_pair_retire=True)
            p.update(params_dict)
            ap_yaml = Path(td.name) / "v11a127_params.yaml"
            ap_yaml.write_text(yaml.safe_dump({"/**": {"ros__parameters": p}}), encoding="utf-8")
            rclpy.init(args=["--ros-args", "--params-file", str(ap_yaml)])
            node = da.DemoAutopilot()
            return td, node

        # (1) Code defaults OFF
        td_d, n_d = _boot({"nflb_enabled": True})
        try:
            self.assertAlmostEqual(n_d.nflb_near_nav_occ_max_m, 0.55, places=4)
            self.assertAlmostEqual(n_d.nflb_near_nav_unk_max_m, 0.55, places=4)
            self.assertFalse(n_d.nflb_recessed_pocket_promote_enabled)
            self.assertAlmostEqual(n_d.nflb_recessed_pocket_dn_thresh_m, 0.50, places=4)
            self.assertFalse(n_d.nflb_promote_recessed_walls)
            self.assertAlmostEqual(n_d._nflb.near_nav_occ_max_m, 0.55, places=4)
            self.assertAlmostEqual(n_d._nflb.near_nav_unk_max_m, 0.55, places=4)
            self.assertFalse(n_d._nflb.recessed_pocket_promote_enabled)
        finally:
            n_d.destroy_node()
            rclpy.shutdown()
            td_d.cleanup()

        # (2) 12.7 Arm overrides ON
        td_a, n_a = _boot({
            "max_angular": float(arm["max_w"]),
            "scan_angular": float(arm["scan_w"]),
            **arm["overrides"],
        })
        try:
            self.assertFalse(n_a.nflb_odom_skew_tolerant_enabled)
            self.assertFalse(n_a.nflb_stall_gap_tol_enabled)
            self.assertAlmostEqual(n_a.nflb_near_nav_occ_max_m, 0.85, places=4)
            self.assertAlmostEqual(n_a.nflb_near_nav_unk_max_m, 0.55, places=4)
            self.assertTrue(n_a.nflb_recessed_pocket_promote_enabled)
            self.assertAlmostEqual(n_a.nflb_recessed_pocket_dn_thresh_m, 0.50, places=4)
            self.assertFalse(n_a.nflb_promote_recessed_walls)
            self.assertAlmostEqual(n_a._nflb.near_nav_occ_max_m, 0.85, places=4)
            self.assertAlmostEqual(n_a._nflb.near_nav_unk_max_m, 0.55, places=4)
            self.assertTrue(n_a._nflb.recessed_pocket_promote_enabled)
            self.assertAlmostEqual(n_a._nflb.recessed_pocket_dn_thresh_m, 0.50, places=4)
            self.assertFalse(n_a._nflb.promote_recessed_walls)
            ra = json.loads((Path(td_a.name) / "run_args.json").read_text(encoding="utf-8"))
            self.assertFalse(ra["nflb_odom_skew_tolerant_enabled"])
            self.assertFalse(ra["nflb_stall_gap_tol_enabled"])
            self.assertAlmostEqual(float(ra["nflb_near_nav_occ_max_m"]), 0.85, places=4)
            self.assertAlmostEqual(float(ra["nflb_near_nav_unk_max_m"]), 0.55, places=4)
            self.assertTrue(ra["nflb_recessed_pocket_promote_enabled"])
            self.assertAlmostEqual(float(ra["nflb_recessed_pocket_dn_thresh_m"]), 0.50, places=4)
            self.assertFalse(ra["nflb_promote_recessed_walls"])
        finally:
            n_a.destroy_node()
            rclpy.shutdown()
            td_a.cleanup()


if __name__ == "__main__":
    unittest.main()
