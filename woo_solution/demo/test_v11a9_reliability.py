"""Unit tests for v11a.9 reliability fixes:
  Part (a): `nflb_obs_vfov_envelope_enabled` — observe_camera / quad_readable_mask whole marker
            height envelope [0.05, 0.40] m VFOV + min_range_m + obs_max_incidence_deg FALSE_SEEN fix.
  Part (b): `nflb_tier2_in_tail_enabled` — Tier-2 wall patches always placed in TAIL and no tier
            permanently excluded across plan_tour, cheapest_insert, and next_pose.
"""

import math
import sys
from pathlib import Path
import unittest

import numpy as np

DEMO_DIR = Path(__file__).resolve().parent
WS_SRC_DIR = DEMO_DIR.parent / "ws_src"
for p in (DEMO_DIR, WS_SRC_DIR / "autopilot_package", WS_SRC_DIR / "osp_tb4"):
    sp = str(p)
    if sp not in sys.path:
        sys.path.insert(0, sp)

from nflb_sweep import (
    CAM_BACK_M,
    DEFAULT_FX,
    DEFAULT_HEIGHT_PX,
    DEFAULT_WIDTH_PX,
    NflbPatch,
    NflbPose,
    NflbSweepPlanner,
    _camera_xy_for_yaw,
    optimize_min_latency_order,
    quad_readable_mask,
    select_budget_open_tsp,
)


def _make_room(w_m=12.0, h_m=10.0, res=0.05):
    cols = int(round(w_m / res))
    rows = int(round(h_m / res))
    grid = np.zeros((rows, cols), dtype=np.int8)
    grid[:2, :] = 100
    grid[-2:, :] = 100
    grid[:, :2] = 100
    grid[:, -2:] = 100

    def paint(x0, y0, x1, y1, val=100):
        c0 = max(0, int(math.floor(x0 / res)))
        c1 = min(cols, int(math.ceil(x1 / res)))
        r0 = max(0, int(math.floor(y0 / res)))
        r1 = min(rows, int(math.ceil(y1 / res)))
        if r0 < r1 and c0 < c1:
            grid[r0:r1, c0:c1] = np.int8(val)

    return grid, res, (0.0, 0.0, 0.0), paint


CAM_K_720P = np.array(
    [[DEFAULT_FX, 0.0, 640.0], [0.0, DEFAULT_FX, 360.0], [0.0, 0.0, 1.0]],
    dtype=np.float64,
)
SCAN_HF_720P = math.atan(640.0 / DEFAULT_FX) - math.radians(4.0)


class TestV11a9ReliabilityFixes(unittest.TestCase):
    def test_default_flags_off_and_independent_toggle(self):
        """Both v11a.9 flags default False in code and toggle independently."""
        mgr_def = NflbSweepPlanner()
        self.assertFalse(mgr_def.obs_vfov_envelope_enabled)
        self.assertFalse(mgr_def.tier2_in_tail_enabled)
        self.assertFalse(mgr_def.latency_order_enabled)

        grid, res, origin, paint = _make_room(10.0, 8.0)
        paint(5.0, 3.6, 5.6, 4.4, 100)  # Tier-1 box

        # Part (a) ON, Part (b) OFF: close pass blocked, Tier-2 still excluded when Tier-1 exists
        mgr_a = NflbSweepPlanner(obs_vfov_envelope_enabled=True, tier2_in_tail_enabled=False)
        added_a = mgr_a.observe_camera(
            (4.55, 4.0), 0.0, grid, res, origin,
            camera_k=CAM_K_720P, width_px=DEFAULT_WIDTH_PX, height_px=DEFAULT_HEIGHT_PX,
        )
        self.assertEqual(added_a, 0)
        tour_a = mgr_a.plan_tour(grid, res, origin, (2.0, 4.0), include_walls_tail=False)
        self.assertTrue(tour_a)
        self.assertTrue(all(p.tier == 1 for p in tour_a))

        # Part (a) OFF, Part (b) ON: legacy close pass still marks SEEN, Tier-2 included in TAIL
        mgr_b = NflbSweepPlanner(obs_vfov_envelope_enabled=False, tier2_in_tail_enabled=True)
        added_b = mgr_b.observe_camera(
            (4.55, 4.0), 0.0, grid, res, origin,
            camera_k=CAM_K_720P, width_px=DEFAULT_WIDTH_PX, height_px=DEFAULT_HEIGHT_PX,
        )
        self.assertGreater(added_b, 0)
        tour_b = mgr_b.plan_tour(grid, res, origin, (2.0, 4.0), include_walls_tail=False)
        self.assertTrue(any(p.tier == 2 and p.is_tail for p in tour_b))

    def test_part_a_quad_readable_mask_vfov_envelope_and_uninflated_proj_h(self):
        """Whole [0.05, 0.40] m envelope rejects close VFOV-clipping faces without inflating proj_h at far range."""
        face_xy = np.array([[2.0, 0.0]], dtype=np.float64)
        face_n = np.array([[-1.0, 0.0]], dtype=np.float64)

        # At r = 0.40 m and 0.54 m (720p): legacy reference z in [0.14, 0.24] m passes,
        # while true marker envelope z in [0.05, 0.40] m clips vertical FOV (needs z >= 0.552 m) -> False!
        for r_close in (0.40, 0.54):
            cam_close = (2.0 - r_close, 0.0)
            self.assertTrue(
                bool(quad_readable_mask(cam_close, 0.0, face_xy, face_n, camera_k=CAM_K_720P, width_px=1280, height_px=720)[0]),
                f"Legacy baseline should pass at r={r_close}",
            )
            self.assertFalse(
                bool(quad_readable_mask(
                    cam_close, 0.0, face_xy, face_n,
                    min_range_m=0.25,
                    marker_z_min_m=0.05,
                    marker_z_max_m=0.40,
                    camera_k=CAM_K_720P, width_px=1280, height_px=720,
                )[0]),
                f"Full [0.05, 0.40] m VFOV envelope MUST reject r={r_close} m even without min_range_m!",
            )

        # Narrow vertical FOV lens (fy=2000, H=720 -> z_min=0.05 needs z_cam >= 1.084 m):
        # r = 0.95 m (> min_range_m=0.80 m!) MUST still be rejected by vertical FOV envelope!
        cam_k_narrow = np.array([[1018.552, 0.0, 640.0], [0.0, 2000.0, 360.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        self.assertFalse(
            bool(quad_readable_mask(
                (2.0 - 0.95, 0.0), 0.0, face_xy, face_n,
                min_range_m=0.80, marker_z_min_m=0.05, marker_z_max_m=0.40,
                camera_k=cam_k_narrow, width_px=1280, height_px=720,
            )[0])
        )
        self.assertTrue(
            bool(quad_readable_mask(
                (2.0 - 1.25, 0.0), 0.0, face_xy, face_n,
                min_range_m=0.80, marker_z_min_m=0.05, marker_z_max_m=0.40,
                camera_k=cam_k_narrow, width_px=1280, height_px=720,
            )[0])
        )

        # Valid 720p pass at r = 1.50 m passes cleanly
        self.assertTrue(
            bool(quad_readable_mask(
                (0.50, 0.0), 0.0, face_xy, face_n,
                min_range_m=0.80, max_incidence_deg=50.0,
                marker_z_min_m=0.05, marker_z_max_m=0.40,
                camera_k=CAM_K_720P, width_px=1280, height_px=720,
            )[0])
        )

        # CRITICAL regression: proj_h MUST still measure the 0.10 m marker quad, NOT the 0.35 m height envelope!
        # At r = 5.0 m (with max_range_m=6.0), 0.10 m marker projects to 20.37 px < 22.0 px -> MUST be False!
        self.assertFalse(
            bool(quad_readable_mask(
                (-3.0, 0.0), 0.0, face_xy, face_n,
                max_range_m=6.0, min_range_m=0.80,
                marker_size_m=0.10, min_edge_px=22.0,
                marker_z_min_m=0.05, marker_z_max_m=0.40,
                camera_k=CAM_K_720P, width_px=1280, height_px=720,
            )[0]),
            "proj_h must NOT be inflated by [z_min, z_max] envelope height!",
        )

    def test_part_a_observe_camera_blocks_close_and_oblique_false_seen(self):
        """observe_camera with obs_vfov_envelope_enabled rejects close VFOV-clipping passes (<0.552 m head-on)
        while preserving 60 deg incidence readability (and honoring optional obs_min_range/obs_max_inc overrides)."""
        grid, res, origin, paint = _make_room(12.0, 10.0)
        paint(6.0, 4.4, 6.8, 5.6, 100)  # West face sits at x ~ 6.0, normal (-1, 0)

        mgr_old = NflbSweepPlanner(obs_vfov_envelope_enabled=False)
        mgr_new = NflbSweepPlanner(obs_vfov_envelope_enabled=True)

        # 1) Close passes at 0.39 m and 0.54 m (< 0.5522 m physical VFOV minimum depth for z in [0.05, 0.40] m):
        #    entire west center cell stays UNSEEN under VFOV envelope!
        for d in (0.39, 0.54):
            cam_xy = (6.025 - d, 5.025)
            mgr_new.observe_camera(
                cam_xy, 0.0, grid, res, origin,
                camera_k=CAM_K_720P, width_px=1280, height_px=720, force=True,
            )
            kx_c = int(math.floor(6.025 / mgr_new.cell_size))
            ky_c = int(math.floor(5.025 / mgr_new.cell_size))
            self.assertFalse(
                mgr_new.is_cell_seen(kx_c, ky_c, 4),
                f"Close pass d={d} m (<0.5522 m VFOV floor) must NOT mark west face cell SEEN",
            )
        # Legacy marks the 0.54 m close pass SEEN (demonstrating the FALSE_SEEN bug being fixed)
        n_old_close = mgr_old.observe_camera(
            (6.0 - 0.54, 5.0), 0.0, grid, res, origin,
            camera_k=CAM_K_720P, width_px=1280, height_px=720, force=True,
        )
        self.assertGreater(n_old_close, 0)

        # 2) Optional explicit overrides (obs_min_range_m=0.80, obs_max_incidence_deg=50.0) still work cleanly
        mgr_strict = NflbSweepPlanner(
            obs_vfov_envelope_enabled=True, obs_min_range_m=0.80, obs_max_incidence_deg=50.0,
        )
        ang55 = math.radians(55.0)
        cam55 = (6.0 - 1.50 * math.cos(ang55), 5.0 - 1.50 * math.sin(ang55))
        yaw55 = math.atan2(5.0 - cam55[1], 6.0 - cam55[0])
        mgr_strict.observe_camera(
            cam55, yaw55, grid, res, origin,
            camera_k=CAM_K_720P, width_px=1280, height_px=720, force=True,
        )
        west_unseen_55 = [
            p for p in mgr_strict.extract_unseen_patches(grid, res, origin, robot_xy=cam55)
            if p.tier == 1 and abs(p.xy[0] - 6.0) < 0.20 and abs(p.xy[1] - 5.0) < 0.30 and p.normal[0] < -0.7
        ]
        self.assertTrue(west_unseen_55, "55 deg oblique pass must be blocked when obs_max_incidence_deg=50.0")

        # 3) Under W3 05:10 spec default (obs_max_incidence_deg=60.0), valid 1.50 m head-on & 55 deg passes work
        n_new_ok = mgr_new.observe_camera(
            (4.50, 5.0), 0.0, grid, res, origin,
            camera_k=CAM_K_720P, width_px=1280, height_px=720, force=True,
        )
        self.assertGreater(n_new_ok, 0)
        west_unseen_after = [
            p for p in mgr_new.extract_unseen_patches(grid, res, origin, robot_xy=(4.50, 5.0))
            if p.tier == 1 and abs(p.xy[0] - 6.0) < 0.20 and abs(p.xy[1] - 5.0) < 0.30 and p.normal[0] < -0.7
        ]
        self.assertEqual(west_unseen_after, [], "Valid 1.50 m head-on pass must mark west face SEEN")

    def test_part_a_planned_stop_is_observable_and_tight_aisle_falls_back(self):
        """Planned viewpoints under Part (a) can mark their target patches SEEN, while tight aisles stay coverable."""
        grid, res, origin, paint = _make_room(10.0, 8.0)
        paint(5.0, 3.6, 5.6, 4.4, 100)

        mgr = NflbSweepPlanner(obs_vfov_envelope_enabled=True, heading_set_cover_enabled=True)
        tour = mgr.plan_tour(
            grid, res, origin, (2.0, 4.0),
            camera_k=CAM_K_720P, width_px=1280, height_px=720, half_fov_rad=SCAN_HF_720P,
        )
        self.assertTrue(tour)
        # Observing from every planned stop's arrival + follow-up headings must mark its assigned patches SEEN!
        for pose in tour:
            hs = [pose.yaw] + mgr.arrival_scan_headings(
                pose, pose.xy, pose.yaw, SCAN_HF_720P,
                grid=grid, resolution=res, origin=origin,
                camera_k=CAM_K_720P, width_px=1280, height_px=720,
            )
            for h in hs:
                mgr.observe_camera(
                    _camera_xy_for_yaw(pose.xy, h), h, grid, res, origin,
                    camera_k=CAM_K_720P, width_px=1280, height_px=720, force=True,
                )
            for tp in pose.target_patches:
                self.assertTrue(
                    mgr.is_patch_seen(tp),
                    f"Assigned patch {tp.xy} was NOT marked SEEN from its own planned stop {pose.xy}",
                )

    def test_part_b_tier2_always_in_tail_never_excluded_and_never_preempts_tier1_prefix(self):
        """Tier-2 patches are ALWAYS in TAIL (even with huge budget slack) and never excluded."""
        grid, res, origin, paint = _make_room(10.0, 8.0)
        paint(4.6, 3.6, 5.4, 4.4, 100)  # Single interior Tier-1 box

        # Legacy OFF (include_walls_tail=False): Tier-2 completely excluded while Tier-1 exists
        mgr_off = NflbSweepPlanner(
            budget_aware=True, patch_weighting_enabled=True,
            heading_set_cover_enabled=True, tier2_in_tail_enabled=False,
        )
        tour_off = mgr_off.plan_tour(
            grid, res, origin, (2.0, 4.0),
            include_walls_tail=False, remaining_time_s=350.0,
        )
        self.assertTrue(any(p.tier == 1 for p in tour_off))
        self.assertFalse(any(p.tier == 2 for p in tour_off))

        # Part (b) ON (even with include_walls_tail=False and huge 350 s budget slack!):
        mgr_on = NflbSweepPlanner(
            budget_aware=True, patch_weighting_enabled=True,
            heading_set_cover_enabled=True, tier2_in_tail_enabled=True,
        )
        tour_on = mgr_on.plan_tour(
            grid, res, origin, (2.0, 4.0),
            include_walls_tail=False, remaining_time_s=350.0,
        )
        t1_poses = [p for p in tour_on if p.tier == 1]
        t2_poses = [p for p in tour_on if p.tier == 2]
        self.assertTrue(t1_poses, "Expected Tier-1 poses")
        self.assertTrue(t2_poses, "Expected Tier-2 poses (no tier permanently excluded)")
        self.assertTrue(all(not p.is_tail for p in t1_poses), "All affordable Tier-1 stops should be in PREFIX")
        self.assertTrue(all(p.is_tail for p in t2_poses), "EVERY Tier-2 pose MUST be in TAIL (is_tail=True)")
        # All Tier-1 stops precede all Tier-2 stops
        last_t1 = max(i for i, p in enumerate(tour_on) if p.tier == 1)
        first_t2 = min(i for i, p in enumerate(tour_on) if p.tier == 2)
        self.assertLess(last_t1, first_t2)

        # Also verify every coverable Tier-2 wall patch is assigned to a Tier-2 pose (not dropped by t2_covered_by_t1)
        t2_keys_in_tour = {mgr_on._patch_key(tp) for p in t2_poses for tp in p.target_patches}
        raw_t2 = [p for p in mgr_on.extract_unseen_patches(grid, res, origin, robot_xy=(2.0, 4.0)) if p.tier == 2]
        self.assertGreater(len(t2_keys_in_tour), 0)
        if len(tour_on) < mgr_on.max_poses:
            raw_t2_keys = {mgr_on._patch_key(p) for p in raw_t2}
            # Every Tier-2 wall face on all 4 perimeter walls must be represented
            self.assertEqual(len(raw_t2_keys - t2_keys_in_tour), 0)

    def test_part_b_tier2_wall_starvation_resolved_and_tier1_precedence_kept(self):
        """Reproduces wall starvation: affordable Tier-2 wall dispatches when Tier-1 is over-budget or finished,
        while affordable Tier-1 TAIL stops always beat Tier-2 TAIL stops."""
        grid, res, origin, paint = _make_room(18.0, 10.0)
        paint(14.5, 4.5, 15.3, 5.5, 100)  # Far Tier-1 box (~12 m east -> ~85 s > 25 s net budget)
        robot_xy = (2.0, 5.0)

        # 1) Far Tier-1 box over budget (net_bud=30 s < ~104 s), nearby perimeter wall affordable (~25 s <= 30 s):
        #    MUST promote and dispatch an affordable Tier-2 wall stop (no starvation, INV1 satisfied!)
        mgr1 = NflbSweepPlanner(
            budget_aware=True, stop_fixed_s=7.5, travel_s_per_m=6.5, budget_reserve_s=10.0,
            patch_weighting_enabled=True, tour_commit_enabled=True, tier2_in_tail_enabled=True,
        )
        p0 = mgr1.next_pose(
            grid, res, origin, robot_xy,
            now_s=560.0, remaining_time_s=40.0, map_key=("starve1", 0),
        )
        self.assertIsNotNone(p0)
        self.assertEqual(p0.tier, 2, "Affordable Tier-2 wall must be promoted when all Tier-1 stops exceed net budget")
        self.assertFalse(p0.is_tail)
        self.assertFalse(mgr1.last_best_effort)

        # 2) Affordable Tier-1 stop finishes -> very next next_pose transitions smoothly to Tier-2 walls
        grid2, res2, origin2, paint2 = _make_room(10.0, 8.0)
        paint2(4.6, 3.6, 5.2, 4.4, 100)
        mgr2 = NflbSweepPlanner(
            budget_aware=True, stop_fixed_s=7.5, travel_s_per_m=6.5, budget_reserve_s=10.0,
            patch_weighting_enabled=True, tour_commit_enabled=True, tier2_in_tail_enabled=True,
        )
        p_first = mgr2.next_pose(
            grid2, res2, origin2, (2.0, 4.0),
            now_s=300.0, remaining_time_s=300.0, map_key=("starve2", 0),
        )
        self.assertIsNotNone(p_first)
        self.assertEqual(p_first.tier, 1, "Tier-1 PREFIX must run before Tier-2 TAIL")
        # Mark all Tier-1 patches SEEN and complete Tier-1 poses
        for tp in [p for p in mgr2.extract_unseen_patches(grid2, res2, origin2, robot_xy=(2.0, 4.0)) if p.tier == 1]:
            for kx, ky in tp.cell_keys:
                mgr2.seen_face_bins.add((int(kx), int(ky), int(tp.face_bin)))
        p_next = mgr2.next_pose(
            grid2, res2, origin2, (2.0, 4.0),
            now_s=320.0, remaining_time_s=280.0, map_key=("starve2", 1),
        )
        self.assertIsNotNone(p_next)
        self.assertEqual(p_next.tier, 2, "Must transition seamlessly to Tier-2 wall stops once Tier-1 finishes")
        self.assertEqual(mgr2.active_tier, 2, "active_tier must sync to 2 on Tier-2 transition")
        self.assertFalse(mgr2.last_best_effort)

        # 3) Stage 3 TAIL promotion precedence: affordable Tier-1 TAIL stop beats cheaper/higher-vpc Tier-2 TAIL stop
        mgr3 = NflbSweepPlanner(
            budget_aware=True, stop_fixed_s=7.5, travel_s_per_m=6.5, budget_reserve_s=10.0,
            patch_weighting_enabled=True, tour_commit_enabled=True, tier2_in_tail_enabled=True,
        )
        p_t1_patch = NflbPatch(xy=(5.0, 4.0), normal=(-1.0, 0.0), face_bin=4, tier=1, cell_keys=((100, 80),), cell_count=4, kind="compact", weight=2.5)
        p_t2_patch = NflbPatch(xy=(0.2, 4.0), normal=(1.0, 0.0), face_bin=0, tier=2, cell_keys=((4, 80),), cell_count=4, kind="wall", weight=0.25)
        pose_t2_near = NflbPose(xy=(2.2, 4.0), yaw=math.pi, tier=2, target_patches=(p_t2_patch,), patch_count=1, weighted_yield=10.0, is_tail=True)
        pose_t1_mid = NflbPose(xy=(3.5, 4.0), yaw=0.0, tier=1, target_patches=(p_t1_patch,), patch_count=1, weighted_yield=2.5, is_tail=True)
        mgr3.tour = [pose_t2_near, pose_t1_mid]
        mgr3.plan_free_cells = int(np.count_nonzero((grid2 >= 0) & (grid2 < 25)))
        mgr3.plan_occ_cells = int(np.count_nonzero(grid2 >= 65))
        mgr3.last_full_plan_t = 300.0
        p_chosen = mgr3.next_pose(
            grid2, res2, origin2, (2.0, 4.0),
            now_s=310.0, remaining_time_s=100.0, map_key=("starve3", 0),
        )
        self.assertIsNotNone(p_chosen)
        self.assertEqual(p_chosen.tier, 1, "Affordable Tier-1 TAIL stop must beat Tier-2 TAIL stop")
        self.assertAlmostEqual(p_chosen.xy[0], 3.5, places=2)

    def test_part_b_map_growth_inserts_new_tier2_walls_into_tail_never_excluded(self):
        """Newly mapped Tier-2 perimeter walls during active Tier-1 tour are inserted into TAIL, never excluded."""
        # Start with left half mapped, right half unknown (-1)
        grid1, res, origin, paint1 = _make_room(14.0, 8.0)
        grid1[:, int(round(8.0 / res)):] = -1
        paint1(4.2, 3.5, 4.8, 4.5, 100)  # Interior Tier-1 box in mapped left half

        mgr = NflbSweepPlanner(
            budget_aware=True, stop_fixed_s=7.5, travel_s_per_m=6.5, budget_reserve_s=10.0,
            patch_weighting_enabled=True, tour_commit_enabled=True,
            replan_stable_checks=2, min_new_patches_replan=4, full_replan_min_s=90.0,
            tier2_in_tail_enabled=True,
        )
        p0 = mgr.next_pose(grid1, res, origin, (2.0, 4.0), now_s=250.0, remaining_time_s=350.0, map_key=("g", 0))
        self.assertIsNotNone(p0)
        self.assertEqual(mgr.active_tier, 1)
        replans_0 = mgr.replan_count
        t2_before = [p for p in mgr.tour if p.tier == 2]
        prefix_before = [p.xy for p in mgr.tour if not p.is_tail]

        # Reveal right half of the room (pure Tier-2 perimeter walls at x=13.9, y=0.1, y=7.9; NO new Tier-1!)
        grid2, _, _, paint2 = _make_room(14.0, 8.0)
        paint2(4.2, 3.5, 4.8, 4.5, 100)

        # Two consecutive stability checks within full_replan_min_s=90s -> triggers _cheapest_insert_new_patches!
        mgr.next_pose(grid2, res, origin, (2.0, 4.0), now_s=255.0, remaining_time_s=345.0, map_key=("g", 1))
        p2 = mgr.next_pose(grid2, res, origin, (2.0, 4.0), now_s=260.0, remaining_time_s=340.0, map_key=("g", 2))
        self.assertIsNotNone(p2)
        self.assertEqual(mgr.replan_count, replans_0, "Should use cheapest_insert, not full replan")
        self.assertGreater(mgr.insert_count, 0, "Newly mapped Tier-2 walls must trigger cheapest_insert")
        t2_after = [p for p in mgr.tour if p.tier == 2]
        self.assertGreater(len(t2_after), len(t2_before), "New Tier-2 wall poses must be added to tour")
        self.assertTrue(all(p.is_tail for p in t2_after), "Inserted Tier-2 walls must ALWAYS stay in TAIL")
        self.assertEqual(
            [p.xy for p in mgr.tour if not p.is_tail],
            prefix_before,
            "Inserted Tier-2 walls must NEVER enter or displace Tier-1 PREFIX",
        )

    def test_t3_stronger_contract_incidence_aware_repair_and_min_step_0075(self):
        """Verifier v11a.9 T3 contract: +0.13 m 60.017 deg incidence-boundary repair + >= 0.075 rad min step."""
        from hub_sweep import wrap_angle
        from nflb_sweep import _batch_direct_readable_mask

        mgr = NflbSweepPlanner(patch_size_m=0.50, marker_size_m=0.10, heading_set_cover_enabled=True)

        # 1) Exact +0.13 m incidence boundary: in frame at ryaw, fails 60.017 deg incidence at ryaw,
        #    directly readable at h_dir, repaired by executable >= 0.075 rad heading correction!
        py = 0.85
        ryaw_inc = math.atan2(py, 1.30) - 0.14
        cam_inc = _camera_xy_for_yaw((0.0, 0.0), ryaw_inc)
        qx_13 = cam_inc[0] + (py - cam_inc[1]) * math.tan(math.radians(60.017))
        px_inc = qx_13 - 0.13
        p_inc = NflbPatch(xy=(px_inc, py), normal=(0.0, -1.0), face_bin=6, tier=1, cell_keys=((1, 1),), cell_count=10)
        pose_inc = NflbPose(xy=(0.0, 0.0), yaw=ryaw_inc, tier=1, target_patches=(p_inc,), patch_count=1)
        q13 = np.array([[px_inc + 0.13, py]], dtype=np.float64)
        n13 = np.array([[0.0, -1.0]], dtype=np.float64)
        h_dir13 = math.atan2(py, px_inc + 0.13)
        self.assertTrue(
            bool(quad_readable_mask(_camera_xy_for_yaw((0.0, 0.0), h_dir13), h_dir13, q13, n13, camera_k=CAM_K_720P, width_px=1280, height_px=720)[0])
        )
        self.assertFalse(
            bool(quad_readable_mask(cam_inc, ryaw_inc, q13, n13, camera_k=CAM_K_720P, width_px=1280, height_px=720)[0])
        )
        hs_inc = mgr.arrival_scan_headings(pose_inc, (0.0, 0.0), ryaw_inc, SCAN_HF_720P, camera_k=CAM_K_720P, width_px=1280, height_px=720)
        self.assertGreaterEqual(len(hs_inc), 1)
        prev = ryaw_inc
        for h in hs_inc:
            self.assertGreaterEqual(abs(wrap_angle(h - prev)), 0.075 - 1e-9)
            prev = h
        self.assertTrue(
            any(
                bool(quad_readable_mask(_camera_xy_for_yaw((0.0, 0.0), h), h, q13, n13, camera_k=CAM_K_720P, width_px=1280, height_px=720)[0])
                for h in [ryaw_inc] + list(hs_inc)
            )
        )

        # 2) Sampled-position stress check (300 randomized incidence/close/range boundary stops):
        #    0 directly-readable misses across 0.01 m dense planar sampling and 0 steps < 0.075 rad!
        import random
        rng = random.Random(20261209)
        s_dense = np.linspace(-0.20, 0.20, 41)
        for t in range(300):
            rx, ry = rng.uniform(-2.0, 2.0), rng.uniform(-2.0, 2.0)
            n_p = rng.randint(1, 3)
            patches = []
            for j in range(n_p):
                b = rng.uniform(-math.pi, math.pi)
                d = rng.choice([rng.uniform(0.28, 0.65), rng.uniform(0.65, 2.5), rng.uniform(3.8, 4.32)])
                inc = math.radians(rng.choice([-1, 1]) * rng.uniform(52.0, 62.0))
                px = rx + d * math.cos(b)
                py_t = ry + d * math.sin(b)
                n_ang = b + math.pi + inc
                patches.append(
                    NflbPatch(xy=(px, py_t), normal=(math.cos(n_ang), math.sin(n_ang)), face_bin=j % 8, tier=1, cell_keys=((t, j),), cell_count=10)
                )
            b0 = math.atan2(patches[0].xy[1] - ry, patches[0].xy[0] - rx)
            ryaw_t = float(wrap_angle(b0 + rng.uniform(-0.30, 0.30)))
            pose_t = NflbPose(xy=(rx, ry), yaw=ryaw_t, tier=1, target_patches=tuple(patches), patch_count=len(patches))
            hs = mgr.arrival_scan_headings(pose_t, (rx, ry), ryaw_t, SCAN_HF_720P, camera_k=CAM_K_720P, width_px=1280, height_px=720)
            prev_h = ryaw_t
            for hv in hs:
                self.assertGreaterEqual(abs(wrap_angle(hv - prev_h)), 0.075 - 1e-9)
                prev_h = hv
            pts_m = np.vstack([
                np.column_stack((pj.xy[0] + s_dense * (-pj.normal[1]), pj.xy[1] + s_dense * pj.normal[0]))
                for pj in patches
            ])
            nrm_m = np.vstack([np.repeat(np.array([pj.normal]), len(s_dense), axis=0) for pj in patches])
            dok, _ = _batch_direct_readable_mask((rx, ry), pts_m, nrm_m, camera_k=CAM_K_720P, width_px=1280, height_px=720)
            if not np.any(dok):
                continue
            cov = np.zeros(int(np.count_nonzero(dok)), dtype=bool)
            for h in [ryaw_t] + list(hs):
                cov |= quad_readable_mask(_camera_xy_for_yaw((rx, ry), h), h, pts_m[dok], nrm_m[dok], camera_k=CAM_K_720P, width_px=1280, height_px=720)
            self.assertTrue(bool(np.all(cov)), f"Trial {t}: {int(np.count_nonzero(~cov))} directly-readable miss(es)")

    def test_min_latency_full_tour_fits_and_budgeted_prefix(self):
        """Min-latency ordering reduces sum(w_i * t_i) when full tour fits AND on budgeted PREFIX, keeping est <= budget."""
        # Geometry along x-axis: robot at x=0.0.
        # West branch (slightly closer at -1.5, -2.5, -3.5 m): 3 low-weight stops (w=1.0 each).
        # East branch (slightly farther at +2.0, +3.0, +4.0 m): 3 high-weight compact clusters (w=25.0 each).
        pts = [(-1.5, 0.0), (-2.5, 0.0), (-3.5, 0.0), (2.0, 0.0), (3.0, 0.0), (4.0, 0.0)]
        sd = np.array([abs(x) for x, _ in pts], dtype=np.float64)
        pd = np.array([[abs(x1 - x2) for x2, _ in pts] for x1, _ in pts], dtype=np.float64)
        weights = np.array([1.0, 1.0, 1.0, 25.0, 25.0, 25.0], dtype=np.float64)
        counts = np.array([1, 1, 1, 5, 5, 5], dtype=np.int32)
        fixed, spm = 10.0, 3.5

        def _lat_and_est(seq):
            t = 0.0
            lat = 0.0
            for idx_r, u in enumerate(seq):
                t += fixed + spm * (float(sd[u]) if idx_r == 0 else float(pd[seq[idx_r - 1], u]))
                lat += float(weights[u]) * t
            return lat, t

        # 1) Full tour fits (budget = 150 s >> full_est ~ 91.5 s):
        #    Legacy OFF short-circuits to pure Open-TSP (starts West low-weight: 0,1,2 -> 3,4,5).
        #    Latency ON visits East high-weight FIRST (3,4,5 -> 0,1,2), keeps ALL 6 stops, est <= 150 s!
        ord_off, est_off = select_budget_open_tsp(
            sd, pd, weights, counts, 150.0,
            stop_fixed_s=fixed, travel_s_per_m=spm, latency_order_enabled=False,
        )
        ord_on, est_on = select_budget_open_tsp(
            sd, pd, weights, counts, 150.0,
            stop_fixed_s=fixed, travel_s_per_m=spm, latency_order_enabled=True,
        )
        self.assertEqual(sorted(ord_off), list(range(6)))
        self.assertEqual(sorted(ord_on), list(range(6)), "Min-latency must NEVER drop stops")
        self.assertLessEqual(est_on, 150.0 + 1e-6)
        self.assertEqual(ord_off[:3], [0, 1, 2], "Legacy Open-TSP should start with closer West low-weight branch")
        self.assertEqual(ord_on[:3], [3, 4, 5], "Min-latency should visit high-weight East branch first")
        lat_off, chk_off = _lat_and_est(ord_off)
        lat_on, chk_on = _lat_and_est(ord_on)
        self.assertAlmostEqual(est_off, chk_off, places=6)
        self.assertAlmostEqual(est_on, chk_on, places=6)
        self.assertLess(lat_on, lat_off * 0.65, "Expected dramatic weighted-latency reduction")

        # 2) Tight budget barrier (budget = est_off + 0.5 s):
        #    East-first reversal costs +1.75 s (excess > 0.5 s) -> MUST stay within budget, never violate!
        tight_bud = est_off + 0.5
        ord_tight, est_tight = select_budget_open_tsp(
            sd, pd, weights, counts, tight_bud,
            stop_fixed_s=fixed, travel_s_per_m=spm, latency_order_enabled=True,
        )
        self.assertEqual(sorted(ord_tight), list(range(6)))
        self.assertLessEqual(est_tight, tight_bud + 1e-6)
        lat_tight, chk_tight = _lat_and_est(ord_tight)
        self.assertAlmostEqual(est_tight, chk_tight, places=6)
        self.assertLessEqual(lat_tight, lat_off + 1e-6)

        # 3) Budgeted PREFIX (add a 7th far stop at x=+20 m so full_est ~ 166 s > budget = 105 s):
        #    [0,1,2,3,4,5] costs 98.5 s; naive reversal [5,4,3,2,1,0] costs 107.25 s (> 105 s!),
        #    while Or-opt/2-opt finds [3,4,5,0,1,2] at 100.25 s <= 105 s and slashes latency!
        pts7 = pts + [(20.0, 0.0)]
        sd7 = np.array([abs(x) for x, _ in pts7], dtype=np.float64)
        pd7 = np.array([[abs(x1 - x2) for x2, _ in pts7] for x1, _ in pts7], dtype=np.float64)
        w7 = np.array([1.0, 1.0, 1.0, 25.0, 25.0, 25.0, 0.5], dtype=np.float64)
        c7 = np.array([1, 1, 1, 5, 5, 5, 1], dtype=np.int32)
        pref_off, pest_off = select_budget_open_tsp(
            sd7, pd7, w7, c7, 105.0,
            stop_fixed_s=fixed, travel_s_per_m=spm, latency_order_enabled=False,
        )
        pref_on, pest_on = select_budget_open_tsp(
            sd7, pd7, w7, c7, 105.0,
            stop_fixed_s=fixed, travel_s_per_m=spm, latency_order_enabled=True,
        )
        self.assertEqual(sorted(pref_on), sorted(pref_off), "Latency ordering must preserve selected PREFIX stops")
        self.assertLessEqual(pest_on, 105.0 + 1e-6)
        self.assertEqual(pref_on[:3], [3, 4, 5], "Budgeted PREFIX must lead with high-weight cluster via Or-opt/2-opt")
        lat_poff = sum(float(w7[u]) * t for u, t in zip(
            pref_off,
            np.cumsum([fixed + spm * (sd7[pref_off[0]] if i == 0 else pd7[pref_off[i - 1], pref_off[i]]) for i in range(len(pref_off))])
        ))
        lat_pon = sum(float(w7[u]) * t for u, t in zip(
            pref_on,
            np.cumsum([fixed + spm * (sd7[pref_on[0]] if i == 0 else pd7[pref_on[i - 1], pref_on[i]]) for i in range(len(pref_on))])
        ))
        self.assertLess(lat_pon, lat_poff)

    def test_min_latency_end_to_end_and_32_stop_bounded_cpu(self):
        """End-to-end NflbSweepPlanner with 10.0+3.5 cost & latency_order_enabled + 32-stop exactness/speed check."""
        import time

        # 1) End-to-end room: robot at (6.0, 4.0); West has single thin long obstacle (low weight, closer);
        #    East has 3 compact boxes (high weight, slightly farther). Full tour fits in 300 s!
        grid, res, origin, paint = _make_room(14.0, 8.0)
        paint(3.6, 2.2, 4.0, 5.8, 100)  # West long interior barrier (lower weight per patch, closer at x~4.0)
        paint(8.4, 2.2, 8.9, 2.7, 100)  # East compact box #1
        paint(8.4, 3.8, 8.9, 4.3, 100)  # East compact box #2
        paint(8.4, 5.4, 8.9, 5.9, 100)  # East compact box #3

        kw_base = dict(
            budget_aware=True,
            stop_fixed_s=10.0,
            travel_s_per_m=3.5,
            budget_reserve_s=10.0,
            patch_weighting_enabled=True,
            heading_set_cover_enabled=True,
            obs_vfov_envelope_enabled=True,
            tier2_in_tail_enabled=True,
        )
        mgr_off = NflbSweepPlanner(latency_order_enabled=False, **kw_base)
        mgr_on = NflbSweepPlanner(latency_order_enabled=True, **kw_base)
        t_off = mgr_off.plan_tour(grid, res, origin, (6.0, 4.0), remaining_time_s=300.0)
        t_on = mgr_on.plan_tour(grid, res, origin, (6.0, 4.0), remaining_time_s=300.0)

        p1_off = [p for p in t_off if p.tier == 1]
        p1_on = [p for p in t_on if p.tier == 1]
        self.assertEqual(len(p1_on), len(p1_off), "Latency ordering must preserve exact Tier-1 stop count")
        self.assertTrue(all(not p.is_tail for p in p1_on), "All Tier-1 stops should fit in PREFIX under 10.0+3.5")
        self.assertTrue(all(p.is_tail for p in t_on if p.tier == 2), "Tier-2 walls stay in TAIL")
        self.assertLessEqual(mgr_on.last_tour_est_s, 290.0 + 1e-6)

        # 2) 32-stop randomized exactness, budget enforcement, monotonicity, and bounded CPU
        rng = np.random.default_rng(20261209)
        pts32 = rng.uniform(0.0, 12.0, size=(32, 2))
        sd32 = np.hypot(pts32[:, 0] - 6.0, pts32[:, 1] - 6.0)
        pd32 = np.hypot(pts32[:, None, 0] - pts32[None, :, 0], pts32[:, None, 1] - pts32[None, :, 1])
        w32 = rng.choice([0.5, 1.0, 2.5, 6.0, 15.0], size=32)
        seed32 = list(range(32))

        def _eval32(seq):
            t = 0.0
            lat = 0.0
            for idx_r, u in enumerate(seq):
                t += 10.0 + 3.5 * (float(sd32[u]) if idx_r == 0 else float(pd32[seq[idx_r - 1], u]))
                lat += float(w32[u]) * t
            return lat, t

        lat0, est0 = _eval32(seed32)
        bud32 = est0 + 15.0
        hb_calls = [0]
        t0 = time.perf_counter()
        out32, out_est = optimize_min_latency_order(
            seed32, sd32, pd32, w32,
            stop_fixed_s=10.0, travel_s_per_m=3.5, budget_s=bud32,
            heartbeat=lambda: hb_calls.__setitem__(0, hb_calls[0] + 1),
        )
        dt_ms = (time.perf_counter() - t0) * 1000.0
        lat1, est1 = _eval32(out32)
        self.assertEqual(sorted(out32), list(range(32)))
        self.assertAlmostEqual(out_est, est1, places=6)
        self.assertLessEqual(est1, bud32 + 1e-6)
        self.assertLess(lat1, lat0)
        self.assertLess(dt_ms, 500.0, f"32-stop min-latency took {dt_ms:.1f} ms")
        self.assertGreaterEqual(hb_calls[0], 1)

    def test_part_b_tier2_retention_across_growth_insertion_and_4_unchanged_dispatches(self):
        """Verifier v11a.9 delta hold #1: 22x12 m map, 12 walls -> 1 growth insertion at 32-stop cap
        -> 4 unchanged-map dispatches; wall reserve R is retained throughout & refilled if under-filled."""
        # 22 x 12 m room with right strip [17.5, 22.0] initially unknown (-1)
        grid1, res, origin, paint1 = _make_room(22.0, 12.0)
        # Paint 18 interior Tier-1 boxes in mapped west/central region so plan hits 32-stop cap
        boxes_init = [
            (2.4, 2.2), (2.4, 5.4), (2.4, 8.6),
            (5.2, 2.2), (5.2, 5.4), (5.2, 8.6),
            (8.0, 2.2), (8.0, 5.4), (8.0, 8.6),
            (10.8, 2.2), (10.8, 5.4), (10.8, 8.6),
            (13.6, 2.2), (13.6, 5.4), (13.6, 8.6),
            (16.0, 2.2), (16.0, 5.4), (16.0, 8.6),
        ]
        for bx, by in boxes_init:
            paint1(bx, by, bx + 0.55, by + 0.55, 100)
        grid1[:, int(round(17.2 / res)):] = -1

        mgr = NflbSweepPlanner(
            budget_aware=True,
            stop_fixed_s=10.0,
            travel_s_per_m=3.5,
            budget_reserve_s=10.0,
            patch_weighting_enabled=True,
            tour_commit_enabled=True,
            heading_set_cover_enabled=True,
            obs_vfov_envelope_enabled=True,
            tier2_in_tail_enabled=True,
            latency_order_enabled=True,
            replan_stable_checks=1,
            min_new_patches_replan=4,
            full_replan_min_s=180.0,
            max_poses=32,
        )
        # Tight budget (120 s remaining -> ~4-6 PREFIX stops, huge Tier-1 TAIL + Tier-2 walls)
        p0 = mgr.next_pose(grid1, res, origin, (1.2, 6.0), now_s=480.0, remaining_time_s=120.0, map_key=("w22", 0))
        self.assertIsNotNone(p0)
        t2_init = [p for p in mgr.tour if p.tier == 2]
        pref_init = sum(1 for p in mgr.tour if not p.is_tail)
        r_init = mgr._tier2_tail_reserve(pref_init)
        self.assertGreaterEqual(len(t2_init), min(12, r_init), f"Initial plan should retain Tier-2 walls (got {len(t2_init)}, R={r_init})")

        # Force exact 12-wall + 18-Tier-1-tail + 2-prefix = 32-stop state if initial map produced a different split
        if len(t2_init) < 12:
            # Pad with synthetic valid wall poses from the same perimeter so we explicitly test 12 walls -> insertion
            wall_extra = []
            for wi in range(12 - len(t2_init)):
                wx = 1.5 + 1.2 * wi
                wp = NflbPatch(xy=(wx, 0.15), normal=(0.0, 1.0), face_bin=2, tier=2, cell_keys=((int(wx / 0.05), 3),), cell_count=8, kind="wall", weight=0.25)
                wall_extra.append(NflbPose(xy=(wx, 1.15), yaw=-0.5 * math.pi, tier=2, target_patches=(wp,), patch_count=1, weighted_yield=0.25, is_tail=True))
            t1_pref_now = [p for p in mgr.tour if not p.is_tail][:2]
            t1_tail_now = [replace_p for replace_p in mgr.tour if replace_p.is_tail and replace_p.tier == 1][:18]
            mgr.tour = t1_pref_now + t1_tail_now + (t2_init + wall_extra)[:12]
        n_walls_before = sum(1 for p in mgr.tour if p.tier == 2)
        self.assertGreaterEqual(n_walls_before, 5)

        # Reveal eastern wing with 6 brand-new high-yield Tier-1 boxes -> triggers ONE growth insertion at 32-stop cap!
        grid2, _, _, paint2 = _make_room(22.0, 12.0)
        for bx, by in boxes_init + [(18.4, 2.2), (18.4, 5.4), (18.4, 8.6), (20.2, 2.2), (20.2, 5.4), (20.2, 8.6)]:
            paint2(bx, by, bx + 0.55, by + 0.55, 100)
        replans_before = mgr.replan_count
        p_ins = mgr.next_pose(grid2, res, origin, (1.2, 6.0), now_s=485.0, remaining_time_s=115.0, map_key=("w22", 1))
        self.assertIsNotNone(p_ins)
        self.assertEqual(mgr.replan_count, replans_before, "Growth should use incremental insertion, not full replan")
        pref_after = sum(1 for p in mgr.tour if not p.is_tail)
        r_after = mgr._tier2_tail_reserve(pref_after)
        walls_after_ins = [p for p in mgr.tour if p.tier == 2]
        self.assertGreaterEqual(
            len(walls_after_ins), min(n_walls_before, r_after),
            f"Incremental insertion evicted walls below reserve! got {len(walls_after_ins)} < min({n_walls_before}, {r_after})",
        )
        self.assertTrue(all(p.is_tail for p in walls_after_ins))

        # 4 subsequent dispatches on the UNCHANGED map (completing head pose each time): walls MUST stay present!
        cur_xy = (1.2, 6.0)
        cur_p = p_ins
        for step_k in range(1, 5):
            mgr.mark_pose_completed(cur_p)
            cur_xy = cur_p.xy
            cur_p = mgr.next_pose(
                grid2, res, origin, cur_xy,
                now_s=485.0 + 15.0 * step_k,
                remaining_time_s=115.0 - 15.0 * step_k,
                map_key=("w22", 1),
            )
            self.assertIsNotNone(cur_p)
            pref_k = sum(1 for p in mgr.tour if not p.is_tail)
            r_k = mgr._tier2_tail_reserve(pref_k)
            walls_k = [p for p in mgr.tour if p.tier == 2]
            self.assertGreaterEqual(
                len(walls_k), min(n_walls_before, r_k),
                f"Dispatch #{step_k} on unchanged map lost wall reserve (got {len(walls_k)}, R={r_k})",
            )

        # Also verify under-filled reserve refill on unchanged map: drop all walls manually -> next_pose refills them!
        mgr.tour = [p for p in mgr.tour if p.tier == 1]
        self.assertEqual(sum(1 for p in mgr.tour if p.tier == 2), 0)
        p_refill = mgr.next_pose(grid2, res, origin, cur_xy, now_s=550.0, remaining_time_s=50.0, map_key=("w22", 1))
        self.assertIsNotNone(p_refill)
        pref_rf = sum(1 for p in mgr.tour if not p.is_tail)
        r_rf = mgr._tier2_tail_reserve(pref_rf)
        walls_rf = [p for p in mgr.tour if p.tier == 2]
        self.assertGreaterEqual(
            len(walls_rf), min(1, r_rf),
            f"Under-filled wall reserve MUST refill on unchanged map next_pose (got {len(walls_rf)}, R={r_rf})",
        )

        # Also verify beyond-reservation eviction uses lowest value-per-cost across ALL tiers (never class first):
        # Set max_poses=6, prefix=1 (R = max(1, 5//4) = 1), 2 nearby higher-VPC wall stops + 3 far lower-VPC Tier-1
        # tail stops + 1 new Tier-1 stop -> eviction MUST drop a far lower-VPC Tier-1 stop BEFORE a higher-VPC wall!
        mgr_vpc = NflbSweepPlanner(
            budget_aware=True, stop_fixed_s=10.0, travel_s_per_m=3.5, budget_reserve_s=10.0,
            patch_weighting_enabled=True, tour_commit_enabled=True, tier2_in_tail_enabled=True,
            max_poses=6,
        )
        g_v, r_v, o_v, paint_v = _make_room(18.0, 8.0)
        paint_v(14.5, 3.6, 15.1, 4.4, 100)  # Far Tier-1 box
        p_head = NflbPatch(xy=(3.5, 4.0), normal=(-1.0, 0.0), face_bin=4, tier=1, cell_keys=((70, 80),), cell_count=4, kind="compact", weight=2.5)
        pose_h = NflbPose(xy=(2.2, 4.0), yaw=0.0, tier=1, target_patches=(p_head,), patch_count=1, weighted_yield=2.5, is_tail=False)
        # 2 nearby Tier-2 walls with high VPC (wy=5.0 at d~1.0m -> cost~13.5s -> vpc~0.37)
        w_poses = [
            NflbPose(
                xy=(1.5 + 0.5 * i, 1.2), yaw=-0.5 * math.pi, tier=2,
                target_patches=(NflbPatch(xy=(1.5 + 0.5 * i, 0.15), normal=(0.0, 1.0), face_bin=2, tier=2, cell_keys=((30 + 10 * i, 3),), cell_count=6, kind="wall", weight=5.0),),
                patch_count=1, weighted_yield=5.0, is_tail=True,
            )
            for i in range(2)
        ]
        # 3 far Tier-1 tail stops with much lower VPC (wy=0.5 at d~14m -> cost~59s -> vpc~0.0085)
        t1_far = [
            NflbPose(
                xy=(15.5, 2.0 + 1.8 * i), yaw=0.0, tier=1,
                target_patches=(NflbPatch(xy=(16.5, 2.0 + 1.8 * i), normal=(-1.0, 0.0), face_bin=4, tier=1, cell_keys=((330, 40 + 36 * i),), cell_count=4, kind="interior_long", weight=0.5),),
                patch_count=1, weighted_yield=0.5, is_tail=True,
            )
            for i in range(3)
        ]
        mgr_vpc.tour = [pose_h] + t1_far + w_poses  # 6 stops: 1 prefix + 3 far T1 tail + 2 high-VPC walls (> R=1)
        new_p = [NflbPatch(xy=(14.5, 4.0), normal=(-1.0, 0.0), face_bin=4, tier=1, cell_keys=((290, 80),), cell_count=6, kind="compact", weight=2.5)]
        ins_n = mgr_vpc._cheapest_insert_new_patches(g_v, r_v, o_v, (1.5, 4.0), new_p, budget_s=20.0)
        self.assertGreaterEqual(ins_n, 1)
        self.assertEqual(len(mgr_vpc.tour), 6)
        self.assertEqual(
            sum(1 for p in mgr_vpc.tour if p.tier == 2), 2,
            "Beyond wall reserve R=1, higher-VPC wall stops MUST NOT be evicted before lower-VPC Tier-1 tail stops!",
        )

    def test_t3_5mm_and_1mm_interstitial_boundary_zero_misses(self):
        """Verifier v11a.9 delta hold #2: 0 directly-readable misses at BOTH 5 mm and 1 mm spacing + >=0.075 rad step."""
        import random
        from hub_sweep import wrap_angle
        from nflb_sweep import _batch_direct_readable_mask

        mgr = NflbSweepPlanner(patch_size_m=0.50, marker_size_m=0.10, heading_set_cover_enabled=True)
        rng = random.Random(20261291)
        s_5mm = np.linspace(-0.20, 0.20, 81)
        s_1mm = np.linspace(-0.20, 0.20, 401)
        for t in range(150):
            rx, ry = rng.uniform(-2.0, 2.0), rng.uniform(-2.0, 2.0)
            n_p = rng.randint(1, 3)
            patches = []
            for j in range(n_p):
                b = rng.uniform(-math.pi, math.pi)
                d = rng.choice([rng.uniform(0.28, 0.65), rng.uniform(0.65, 2.5), rng.uniform(3.8, 4.33)])
                inc = math.radians(rng.choice([-1, 1]) * rng.uniform(50.0, 62.5))
                px = rx + d * math.cos(b)
                py_t = ry + d * math.sin(b)
                n_ang = b + math.pi + inc
                patches.append(
                    NflbPatch(xy=(px, py_t), normal=(math.cos(n_ang), math.sin(n_ang)), face_bin=j % 8, tier=1, cell_keys=((t, j),), cell_count=10)
                )
            b0 = math.atan2(patches[0].xy[1] - ry, patches[0].xy[0] - rx)
            ryaw_t = float(wrap_angle(b0 + rng.uniform(-0.35, 0.35)))
            pose_t = NflbPose(xy=(rx, ry), yaw=ryaw_t, tier=1, target_patches=tuple(patches), patch_count=len(patches))
            hs = mgr.arrival_scan_headings(pose_t, (rx, ry), ryaw_t, SCAN_HF_720P, camera_k=CAM_K_720P, width_px=1280, height_px=720)
            prev_h = ryaw_t
            for hv in hs:
                self.assertGreaterEqual(abs(wrap_angle(hv - prev_h)), 0.075 - 1e-9)
                prev_h = hv
            for lbl_sp, s_grid in (("5mm", s_5mm), ("1mm", s_1mm)):
                pts_m = np.vstack([
                    np.column_stack((pj.xy[0] + s_grid * (-pj.normal[1]), pj.xy[1] + s_grid * pj.normal[0]))
                    for pj in patches
                ])
                nrm_m = np.vstack([np.repeat(np.array([pj.normal]), len(s_grid), axis=0) for pj in patches])
                dok, _ = _batch_direct_readable_mask((rx, ry), pts_m, nrm_m, camera_k=CAM_K_720P, width_px=1280, height_px=720)
                if not np.any(dok):
                    continue
                cov = np.zeros(int(np.count_nonzero(dok)), dtype=bool)
                for h in [ryaw_t] + list(hs):
                    cov |= quad_readable_mask(_camera_xy_for_yaw((rx, ry), h), h, pts_m[dok], nrm_m[dok], camera_k=CAM_K_720P, width_px=1280, height_px=720)
                self.assertTrue(bool(np.all(cov)), f"Trial {t} ({lbl_sp}): {int(np.count_nonzero(~cov))} miss(es)")

    def test_min_latency_hard_wall_clock_deadline_honored(self):
        """Verifier v11a.9 delta hold #3: hard wall-clock deadline falls back to seed on 0 ms and bounds m=32."""
        import time

        rng = np.random.default_rng(20261299)
        pts32 = rng.uniform(0.0, 14.0, size=(32, 2))
        sd32 = np.hypot(pts32[:, 0] - 7.0, pts32[:, 1] - 7.0)
        pd32 = np.hypot(pts32[:, None, 0] - pts32[None, :, 0], pts32[:, None, 1] - pts32[None, :, 1])
        w32 = rng.choice([0.25, 1.0, 2.5, 6.0, 15.0], size=32)
        seed32 = list(rng.permutation(32))

        def _eval32(seq):
            t = 0.0
            lat = 0.0
            for idx_r, u in enumerate(seq):
                t += 10.0 + 3.5 * (float(sd32[u]) if idx_r == 0 else float(pd32[seq[idx_r - 1], u]))
                lat += float(w32[u]) * t
            return lat, t

        lat0, est0 = _eval32(seed32)

        # 1) Zero deadline -> immediate fallback to exact seed_order
        out_zero, est_zero = optimize_min_latency_order(
            seed32, sd32, pd32, w32, stop_fixed_s=10.0, travel_s_per_m=3.5, budget_s=est0 + 20.0, max_wall_ms=0.0,
        )
        self.assertEqual(out_zero, seed32)
        self.assertAlmostEqual(est_zero, est0, places=6)

        # 2) Tight 1.5 ms deadline on scrambled m=32 -> returns promptly, valid permutation, <= budget, <= seed latency
        t0 = time.perf_counter()
        out_tight, est_tight = optimize_min_latency_order(
            seed32, sd32, pd32, w32, stop_fixed_s=10.0, travel_s_per_m=3.5, budget_s=est0 + 20.0, max_wall_ms=1.5,
        )
        dt_tight_ms = (time.perf_counter() - t0) * 1000.0
        lat_t, chk_t = _eval32(out_tight)
        self.assertEqual(sorted(out_tight), list(range(32)))
        self.assertAlmostEqual(est_tight, chk_t, places=6)
        self.assertLessEqual(est_tight, est0 + 20.0 + 1e-6)
        self.assertLessEqual(lat_t, lat0 + 1e-6)
        self.assertLess(dt_tight_ms, 15.0, f"1.5 ms deadline ran for {dt_tight_ms:.2f} ms")

        # 3) Default 25 ms deadline on scrambled m=32 -> finishes cleanly under 35 ms and improves latency
        t1 = time.perf_counter()
        out_def, est_def = optimize_min_latency_order(
            seed32, sd32, pd32, w32, stop_fixed_s=10.0, travel_s_per_m=3.5, budget_s=est0 + 20.0, max_wall_ms=25.0,
        )
        dt_def_ms = (time.perf_counter() - t1) * 1000.0
        lat_d, chk_d = _eval32(out_def)
        self.assertEqual(sorted(out_def), list(range(32)))
        self.assertAlmostEqual(est_def, chk_d, places=6)
        self.assertLessEqual(est_def, est0 + 20.0 + 1e-6)
        self.assertLess(lat_d, lat0)
        self.assertLess(dt_def_ms, 35.0, f"25 ms deadline ran for {dt_def_ms:.2f} ms")

    def test_v11a92_wall_refill_recovers_after_raised_barrier_removed_on_unchanged_raw_map(self):
        """v11a.9.2: negative wall-refill cache invalidates immediately when a raised barrier is removed
        on an unchanged raw map (both with eligibility_key update and even with unchanged map_key/eligibility_key),
        recovering Tier-2 walls immediately with NO full replan and NO head change."""
        # 18 x 14 m room: interior Tier-1 boxes inside [5.5, 12.5] x [5.5, 8.5]; initially a closed raised
        # barrier frame in scene_grid at [4.8, 13.2] x [4.8, 9.2] seals off ALL 4 perimeter walls beyond the
        # 4.3 m camera readability range (while the raw SLAM grid is completely unchanged).
        grid_raw, res, origin, paint_raw = _make_room(18.0, 14.0)
        paint_raw(9.2, 6.6, 9.8, 7.4, 100)  # Interior Tier-1 box inside the central enclosure

        def _make_closed_scene(g_raw):
            sc = g_raw.copy()
            r_lo = int(round(4.8 / res))
            r_hi = int(round(9.2 / res))
            c_lo = int(round(4.8 / res))
            c_hi = int(round(13.2 / res))
            sc[r_lo:r_lo + 4, c_lo:c_hi] = 100
            sc[r_hi - 4:r_hi, c_lo:c_hi] = 100
            sc[r_lo:r_hi, c_lo:c_lo + 4] = 100
            sc[r_lo:r_hi, c_hi - 4:c_hi] = 100
            return sc

        scene_closed = _make_closed_scene(grid_raw)
        scene_open = grid_raw.copy()

        for bump_keys in (True, False):
            mgr = NflbSweepPlanner(
                budget_aware=True,
                stop_fixed_s=10.0,
                travel_s_per_m=3.5,
                budget_reserve_s=10.0,
                patch_weighting_enabled=True,
                tour_commit_enabled=True,
                heading_set_cover_enabled=True,
                obs_vfov_envelope_enabled=True,
                tier2_in_tail_enabled=True,
                latency_order_enabled=True,
            )
            robot_xy = (7.2, 7.0)
            # Initial plan with raised barrier closed -> Tier-1 interior stops only, 0 walls reachable
            p0 = mgr.next_pose(
                grid_raw, res, origin, robot_xy,
                scene_grid=scene_closed,
                now_s=400.0, remaining_time_s=180.0,
                map_key=(1, 1), eligibility_key=("barrier_closed", 1),
            )
            self.assertIsNotNone(p0)
            self.assertEqual(p0.tier, 1)
            self.assertEqual(sum(1 for p in mgr.tour if p.tier == 2), 0)

            # Dispatch while barrier is STILL closed -> populates negative refill cache (_t2_refill_exhausted_key)
            p1 = mgr.next_pose(
                grid_raw, res, origin, robot_xy,
                scene_grid=scene_closed,
                now_s=402.0, remaining_time_s=178.0,
                map_key=(1, 1), eligibility_key=("barrier_closed", 1),
            )
            self.assertIsNotNone(p1)
            self.assertEqual(sum(1 for p in mgr.tour if p.tier == 2), 0)
            self.assertIsNotNone(mgr._t2_refill_exhausted_key, "Expected negative refill cache to be populated")

            # Verify negative cache suppresses redundant _cheapest_insert_new_patches while state is unchanged
            ins_calls = [0]
            orig_ins = mgr._cheapest_insert_new_patches
            def _counted_ins(*args, **kwargs):
                ins_calls[0] += 1
                return orig_ins(*args, **kwargs)
            mgr._cheapest_insert_new_patches = _counted_ins
            p1b = mgr.next_pose(
                grid_raw, res, origin, robot_xy,
                scene_grid=scene_closed,
                now_s=404.0, remaining_time_s=176.0,
                map_key=(1, 1), eligibility_key=("barrier_closed", 1),
            )
            self.assertIsNotNone(p1b)
            self.assertEqual(ins_calls[0], 0, "Unchanged closed-barrier state must hit negative refill cache")

            # Now REMOVE the raised barrier on the UNCHANGED raw map!
            replans_before = mgr.replan_count
            head_before = p1b.xy
            mk_open = (1, 2) if bump_keys else (1, 1)
            ek_open = ("barrier_open", 0) if bump_keys else ("barrier_closed", 1)
            p2 = mgr.next_pose(
                grid_raw, res, origin, robot_xy,
                scene_grid=scene_open,
                now_s=406.0, remaining_time_s=174.0,
                map_key=mk_open, eligibility_key=ek_open,
            )
            self.assertIsNotNone(p2)
            self.assertEqual(mgr.replan_count, replans_before, f"bump_keys={bump_keys}: must NOT trigger full replan")
            self.assertEqual(p2.xy, head_before, f"bump_keys={bump_keys}: must NOT change tour head")
            self.assertGreaterEqual(ins_calls[0], 1, f"bump_keys={bump_keys}: negative cache MUST invalidate on barrier removal")
            walls_now = [p for p in mgr.tour if p.tier == 2]
            pref_now = sum(1 for p in mgr.tour if not p.is_tail)
            r_now = mgr._tier2_tail_reserve(pref_now)
            self.assertGreaterEqual(
                len(walls_now), r_now,
                f"bump_keys={bump_keys}: expected >= {r_now} Tier-2 walls recovered immediately, got {len(walls_now)}",
            )
            self.assertTrue(all(p.is_tail for p in walls_now))

    def test_v11a92_wall_refill_recovers_after_temp_goal_restriction_expires(self):
        """v11a.9.2: negative wall-refill cache invalidates immediately when a temporary goal restriction
        expires on an unchanged raw & scene map (both with eligibility_key update and with eligibility_key=None)."""
        # 18 x 14 m room: central Tier-1 box at (9.0, 7.0); temporary restriction allows only [5.0, 13.0] x [5.0, 9.0],
        # which is > 4.3 m from all 4 outer perimeter walls so 0 wall poses are eligible until expiry.
        grid, res, origin, paint = _make_room(18.0, 14.0)
        paint(9.2, 6.6, 9.8, 7.4, 100)  # Interior Tier-1 box at center
        robot_xy = (7.2, 7.0)

        for use_elig_key in (True, False):
            mgr = NflbSweepPlanner(
                budget_aware=True,
                stop_fixed_s=10.0,
                travel_s_per_m=3.5,
                budget_reserve_s=10.0,
                patch_weighting_enabled=True,
                tour_commit_enabled=True,
                heading_set_cover_enabled=True,
                obs_vfov_envelope_enabled=True,
                tier2_in_tail_enabled=True,
                latency_order_enabled=True,
            )
            restricted = [True]

            def _gf(pts):
                arr = np.atleast_2d(np.asarray(pts, dtype=np.float64))[:, :2]
                if not restricted[0]:
                    return np.ones(len(arr), dtype=bool)
                # Restrict outer 4.8 m corridor around all walls while allowing interior box poses
                return (arr[:, 0] >= 4.8) & (arr[:, 0] <= 13.2) & (arr[:, 1] >= 4.8) & (arr[:, 1] <= 9.2)

            ek_on = ("temp_restricted",) if use_elig_key else None
            ek_off = () if use_elig_key else None

            p0 = mgr.next_pose(
                grid, res, origin, robot_xy,
                scene_grid=grid, goal_filter_fn=_gf,
                now_s=400.0, remaining_time_s=180.0,
                map_key=(1, 0), eligibility_key=ek_on,
            )
            self.assertIsNotNone(p0)
            self.assertEqual(p0.tier, 1)
            self.assertEqual(sum(1 for p in mgr.tour if p.tier == 2), 0)

            # Second dispatch while still restricted -> populates negative refill cache
            p1 = mgr.next_pose(
                grid, res, origin, robot_xy,
                scene_grid=grid, goal_filter_fn=_gf,
                now_s=405.0, remaining_time_s=175.0,
                map_key=(1, 0), eligibility_key=ek_on,
            )
            self.assertIsNotNone(p1)
            self.assertEqual(sum(1 for p in mgr.tour if p.tier == 2), 0)
            self.assertIsNotNone(mgr._t2_refill_exhausted_key)

            # Third dispatch while STILL restricted -> hits negative refill cache (0 insert calls)
            ins_calls = [0]
            orig_ins = mgr._cheapest_insert_new_patches
            def _counted_ins(*args, **kwargs):
                ins_calls[0] += 1
                return orig_ins(*args, **kwargs)
            mgr._cheapest_insert_new_patches = _counted_ins
            p1b = mgr.next_pose(
                grid, res, origin, robot_xy,
                scene_grid=grid, goal_filter_fn=_gf,
                now_s=410.0, remaining_time_s=170.0,
                map_key=(1, 0), eligibility_key=ek_on,
            )
            self.assertIsNotNone(p1b)
            self.assertEqual(ins_calls[0], 0, "Still-restricted unchanged state must hit negative cache")

            # Temporary restriction EXPIRES on unchanged raw AND scene grid!
            restricted[0] = False
            replans_before = mgr.replan_count
            head_before = p1b.xy
            p2 = mgr.next_pose(
                grid, res, origin, robot_xy,
                scene_grid=grid, goal_filter_fn=_gf,
                now_s=435.0, remaining_time_s=145.0,
                map_key=(1, 0), eligibility_key=ek_off,
            )
            self.assertIsNotNone(p2)
            self.assertEqual(mgr.replan_count, replans_before, f"use_elig_key={use_elig_key}: must NOT full replan")
            self.assertEqual(p2.xy, head_before, f"use_elig_key={use_elig_key}: must NOT change head")
            self.assertGreaterEqual(ins_calls[0], 1, f"use_elig_key={use_elig_key}: must invalidate negative cache")
            walls_now = [p for p in mgr.tour if p.tier == 2]
            self.assertGreaterEqual(len(walls_now), mgr._tier2_tail_reserve(sum(1 for p in mgr.tour if not p.is_tail)))
            self.assertTrue(all(p.is_tail for p in walls_now))

    def test_v11a92_demo_autopilot_temp_goal_block_expiry_invalidates_refill_cache(self):
        """v11a.9.2: DemoAutopilot._nflb_pick_pose prunes expired _temp_goal_blocks BEFORE building elig_key,
        immediately recovering Tier-2 walls on the first post-expiry dispatch with no full replan or head change."""
        try:
            from demo_autopilot import DemoAutopilot
        except ImportError:
            self.skipTest("ROS2/DemoAutopilot runtime required")
        from types import SimpleNamespace

        grid, res, origin, paint = _make_room(18.0, 14.0)
        paint(9.2, 6.6, 9.8, 7.4, 100)  # Interior Tier-1 box at center
        robot_xy = (7.2, 7.0)

        t_box = [400.0]
        node = DemoAutopilot.__new__(DemoAutopilot)
        node.nflb_enabled = True
        node._nflb = NflbSweepPlanner(
            budget_aware=True, stop_fixed_s=10.0, travel_s_per_m=3.5, budget_reserve_s=10.0,
            patch_weighting_enabled=True, tour_commit_enabled=True, heading_set_cover_enabled=True,
            obs_vfov_envelope_enabled=True, tier2_in_tail_enabled=True, latency_order_enabled=True,
        )
        node.raised = None
        node.map_version = 7
        node.scan_clearance = 0.41
        node.virtual_clearance = 0.44
        node.tsp_clearance = 0.27
        node.nflb_raised_cancel_radius_m = 0.35
        node.failed_goal_cooldown_s = 30.0
        node.failed_goal_cooldown_radius_m = 4.9
        node.blocked = SimpleNamespace(blocks=lambda xy: False, zones=[], contacts=[], failed_regions=[])
        node._temp_goal_blocks = []
        node._allowed = lambda xy: (True, "ok")
        node.tiers = None
        node.camera_k = None
        node.camera_width_px = None
        node.camera_height_px = None
        node.scan_fov_param = 0.0
        node.timings = {}
        node.started = 0.0
        node.limit = 600.0
        node.now = lambda: t_box[0]
        node.event = lambda *a, **kw: None
        node._goal_mask = lambda pts, g, r, o, clr, vclr, soft=True: np.ones(len(pts), dtype=bool)

        # Cover the outer 4.8 m perimeter bands with 30 s temporary blocks (leaving central Tier-1 box unblocked!)
        for bx in (1.5, 5.5, 9.0, 12.5, 16.5):
            node._add_temp_goal_block((bx, 0.2), 400.0, radius_m=4.7, ttl_s=30.0)
            node._add_temp_goal_block((bx, 13.8), 400.0, radius_m=4.7, ttl_s=30.0)
        for by in (4.5, 7.0, 9.5):
            node._add_temp_goal_block((0.2, by), 400.0, radius_m=4.7, ttl_s=30.0)
            node._add_temp_goal_block((17.8, by), 400.0, radius_m=4.7, ttl_s=30.0)

        p_init = DemoAutopilot._nflb_pick_pose(node, grid, res, origin, np.array(robot_xy))
        self.assertIsNotNone(p_init)
        self.assertEqual(p_init.tier, 1)
        self.assertEqual(sum(1 for p in node._nflb.tour if p.tier == 2), 0)

        # Dispatch at t=410 (blocks still active) -> negative refill cache populated, still 0 walls
        t_box[0] = 410.0
        p_mid = DemoAutopilot._nflb_pick_pose(node, grid, res, origin, np.array(robot_xy))
        self.assertIsNotNone(p_mid)
        self.assertEqual(sum(1 for p in node._nflb.tour if p.tier == 2), 0)
        self.assertIsNotNone(node._nflb._t2_refill_exhausted_key)
        self.assertGreater(len(node._temp_goal_blocks), 0)

        # Advance clock to t=431.0 (ALL temp blocks expired at 430.0; _temp_goal_blocks NOT manually pruned!)
        t_box[0] = 431.0
        replans_n = node._nflb.replan_count
        head_n = p_mid.xy
        p_exp = DemoAutopilot._nflb_pick_pose(node, grid, res, origin, np.array(robot_xy))
        self.assertIsNotNone(p_exp)
        self.assertEqual(len(node._temp_goal_blocks), 0, "Expired temp blocks must be pruned at _nflb_pick_pose start")
        self.assertEqual(node._nflb.replan_count, replans_n, "Expiry recovery must NOT trigger full replan")
        self.assertEqual(p_exp.xy, head_n, "Expiry recovery must NOT change tour head")
        walls_exp = [p for p in node._nflb.tour if p.tier == 2]
        self.assertGreaterEqual(
            len(walls_exp),
            node._nflb._tier2_tail_reserve(sum(1 for p in node._nflb.tour if not p.is_tail)),
            f"Expected immediate Tier-2 wall recovery on first post-expiry dispatch, got {len(walls_exp)}",
        )


if __name__ == "__main__":
    unittest.main()
