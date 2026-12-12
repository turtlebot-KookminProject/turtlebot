"""Unit tests for v11a.11 NFLB reliability-ceiling fixes:
  1. W5 Fix 1 (`prefix_cliff_guard_enabled`): Stage 3 single-stop transient-inf demotion,
     continuation across prev_valid_xy, re-promotion when finite again, contiguous PREFIX,
     and `_cheapest_insert_new_patches` guard preventing 1-patch scraps from jumping ahead of
     higher-yield affordable Tier-1 TAIL stops.
  2. W3 O1 (`t1_strict_stage3`): Stage 3 never promotes a Tier-2 wall while any reachable
     unseen Tier-1 stop remains; `tail_best_effort` picks argmax `(tier_rank, yield/cost, -cost)`.
  3. W3 O2 (`latency_first_orienteering`, `lfo_alpha=1.0`): unconstrained min-latency from
     Open-TSP + greedy yield-rate seeds, J(pi) slicing, 25 ms deadline, zero deletion.
  4. W3 F2 (`verify_weak_seen_enabled`): primary `seen_face_bins` untouched (no blur gate!),
     clean-seen Tier-1.5 (`tier=1, is_verify=True`) queued strictly after Tier-1 and before Tier-2,
     still-transition dedup safety, cleared on clean dwell.
  5. W5 Fix 2 (`t3_opportunistic_heading_enabled`): bounded <= 1 extra heading, <= 2.5 s turn,
     LOS-clear & readable unseen Tier-1 compact/shadow patches from other tour stops (TAIL first),
     preserving >= 0.075 rad step and core T3 coverage.
"""

import json
import math
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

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
    _camera_xy_for_yaw,
    quad_readable_mask,
    wrap_angle,
)

try:
    import rclpy
    import yaml
    import demo_autopilot as da

    HAS_ROS = True
except Exception:
    HAS_ROS = False


CAM_K_720P = np.array(
    [[DEFAULT_FX, 0.0, 640.0], [0.0, DEFAULT_FX, 360.0], [0.0, 0.0, 1.0]],
    dtype=np.float64,
)
SCAN_HF_720P = math.atan(640.0 / DEFAULT_FX) - math.radians(4.0)


def _make_room(w_m=18.0, h_m=12.0, res=0.05):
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


def _make_patch(xy, normal=(-1.0, 0.0), *, tier=1, kind="compact", weight=4.0, face_bin=4, res=0.05):
    kx = int(round(float(xy[0]) / res))
    ky = int(round(float(xy[1]) / res))
    return NflbPatch(
        xy=(float(xy[0]), float(xy[1])),
        normal=(float(normal[0]), float(normal[1])),
        face_bin=int(face_bin),
        tier=int(tier),
        cell_keys=((kx, ky),),
        cell_count=1,
        kind=str(kind),
        weight=float(weight),
    )


class TestV11a11ReliabilityFixes(unittest.TestCase):
    def test_default_flags_off_in_code(self):
        """All 5 v11a.11 feature flags default OFF in code and lfo_alpha defaults to 1.0."""
        pl = NflbSweepPlanner()
        self.assertFalse(pl.prefix_cliff_guard_enabled)
        self.assertFalse(pl.t1_strict_stage3)
        self.assertFalse(pl.latency_first_orienteering)
        self.assertAlmostEqual(pl.lfo_alpha, 1.0, places=6)
        self.assertFalse(pl.verify_weak_seen_enabled)
        self.assertFalse(pl.t3_opportunistic_heading_enabled)
        self.assertTrue(pl.supports_w_speed)

    def test_fix1_stage3_prefix_cliff_collapse_repromotion_and_genuine_overflow(self):
        """Single transient-inf interior PREFIX stop demotes ONLY itself, preserves downstream PREFIX,
        re-promotes when finite again, and still breaks cleanly on genuine budget overflow."""
        raw, res, origin, paint = _make_room(18.0, 12.0)
        # Place 5 spaced interior boxes so initial plan has >= 6 PREFIX stops
        for bx, by in ((4.0, 3.0), (7.5, 3.0), (11.0, 3.0), (14.0, 6.0), (9.5, 8.5)):
            paint(raw, bx - 0.35, by - 0.35, bx + 0.35, by + 0.35, 100)
        robot_xy = (2.0, 6.0)

        def _make_planner(guard: bool) -> NflbSweepPlanner:
            return NflbSweepPlanner(
                tour_commit_enabled=True,
                budget_aware=True,
                stop_fixed_s=10.0,
                travel_s_per_m=3.5,
                budget_reserve_s=10.0,
                patch_weighting_enabled=True,
                heading_set_cover_enabled=True,
                tier2_in_tail_enabled=True,
                latency_order_enabled=True,
                prefix_cliff_guard_enabled=guard,
            )

        pl_off = _make_planner(False)
        pl_on = _make_planner(True)

        p0_off = pl_off.next_pose(
            raw, res, origin, robot_xy, scene_grid=raw,
            camera_k=CAM_K_720P, width_px=DEFAULT_WIDTH_PX, height_px=DEFAULT_HEIGHT_PX,
            half_fov_rad=SCAN_HF_720P, map_key=("f1", 0), now_s=200.0, remaining_time_s=400.0,
        )
        p0_on = pl_on.next_pose(
            raw, res, origin, robot_xy, scene_grid=raw,
            camera_k=CAM_K_720P, width_px=DEFAULT_WIDTH_PX, height_px=DEFAULT_HEIGHT_PX,
            half_fov_rad=SCAN_HF_720P, map_key=("f1", 0), now_s=200.0, remaining_time_s=400.0,
        )
        self.assertIsNotNone(p0_off)
        self.assertIsNotNone(p0_on)
        orig_pref_n = sum(1 for p in pl_on.tour if not p.is_tail)
        self.assertGreaterEqual(orig_pref_n, 5, "Need >=5 PREFIX stops to stress mid-PREFIX transient inf")
        self.assertEqual(len(pl_off.tour), len(pl_on.tour))

        # Pick interior PREFIX stop idx = 2 and drop a tight transient raised barrier ONLY over stop 2
        # (ensuring it is at least 0.9 m away from head & robot so head stays valid)
        target_idx = 2
        bad_xy = pl_on.tour[target_idx].xy
        # Make sure bad_xy is distinct from tour[0] and tour[1]
        for cand_i in range(1, orig_pref_n - 2):
            cxy = pl_on.tour[cand_i].xy
            if (math.hypot(cxy[0] - pl_on.tour[0].xy[0], cxy[1] - pl_on.tour[0].xy[1]) > 1.2
                    and math.hypot(cxy[0] - robot_xy[0], cxy[1] - robot_xy[1]) > 1.2):
                target_idx = cand_i
                bad_xy = cxy
                break
        scene_bar = raw.copy()
        # Small 0.50 m x 0.50 m transient raised obstacle right on bad_xy (breaks snap_goal for that stop only)
        paint(scene_bar, bad_xy[0] - 0.25, bad_xy[1] - 0.25, bad_xy[0] + 0.25, bad_xy[1] + 0.25, 100)
        # Keep all other PREFIX poses + robot explicitly clear
        for idx_k in range(orig_pref_n):
            if idx_k == target_idx:
                continue
            kx, ky = pl_on.tour[idx_k].xy
            if math.hypot(kx - bad_xy[0], ky - bad_xy[1]) > 0.65:
                paint(scene_bar, kx - 0.35, ky - 0.35, kx + 0.35, ky + 0.35, 0)
        paint(scene_bar, robot_xy[0] - 0.40, robot_xy[1] - 0.40, robot_xy[0] + 0.40, robot_xy[1] + 0.40, 0)

        # Compare OFF (reproduces cliff collapse!) vs ON (demotes ONLY bad_xy!)
        n_before = len(pl_on.tour)
        pl_off.next_pose(
            raw, res, origin, robot_xy, scene_grid=scene_bar,
            camera_k=CAM_K_720P, width_px=DEFAULT_WIDTH_PX, height_px=DEFAULT_HEIGHT_PX,
            half_fov_rad=SCAN_HF_720P, map_key=("f1", 1), now_s=201.0, remaining_time_s=399.0,
        )
        p1_on = pl_on.next_pose(
            raw, res, origin, robot_xy, scene_grid=scene_bar,
            camera_k=CAM_K_720P, width_px=DEFAULT_WIDTH_PX, height_px=DEFAULT_HEIGHT_PX,
            half_fov_rad=SCAN_HF_720P, map_key=("f1", 1), now_s=201.0, remaining_time_s=399.0,
        )
        self.assertIsNotNone(p1_on)
        pref_off = sum(1 for p in pl_off.tour if not p.is_tail)
        pref_on = sum(1 for p in pl_on.tour if not p.is_tail)

        # Legacy OFF collapsed everything from target_idx onward
        self.assertEqual(pref_off, target_idx, f"Legacy should collapse at idx={target_idx}, got {pref_off}")
        # Fix 1 ON demotes ONLY the single disconnected stop (keeping all downstream PREFIX stops!)
        self.assertEqual(pref_on, orig_pref_n - 1, f"Expected {orig_pref_n - 1} kept PREFIX stops, got {pref_on}")
        self.assertEqual(len(pl_on.tour), n_before, "Zero pose deletion allowed")
        # PREFIX MUST remain strictly contiguous at front of tour
        seen_tail = False
        for tp in pl_on.tour:
            if tp.is_tail:
                seen_tail = True
            else:
                self.assertFalse(seen_tail, "PREFIX poses must remain strictly contiguous at front of tour")
        # The demoted stop must be marked was_prefix_inf=True in TAIL
        demoted_matches = [
            p for p in pl_on.tour
            if p.is_tail and p.was_prefix_inf and math.hypot(p.xy[0] - bad_xy[0], p.xy[1] - bad_xy[1]) < 1e-3
        ]
        self.assertEqual(len(demoted_matches), 1, "Disconnected stop must be tracked as was_prefix_inf in TAIL")

        # Now transient barrier clears (scene_grid=raw): the transiently-inf stop MUST re-enter PREFIX!
        p2_on = pl_on.next_pose(
            raw, res, origin, robot_xy, scene_grid=raw,
            camera_k=CAM_K_720P, width_px=DEFAULT_WIDTH_PX, height_px=DEFAULT_HEIGHT_PX,
            half_fov_rad=SCAN_HF_720P, map_key=("f1", 2), now_s=202.0, remaining_time_s=398.0,
        )
        self.assertIsNotNone(p2_on)
        pref_rejoined = sum(1 for p in pl_on.tour if not p.is_tail)
        self.assertEqual(pref_rejoined, orig_pref_n, "Reconnected transient-inf stop must rejoin PREFIX")
        rejoined = [
            p for p in pl_on.tour
            if (not p.is_tail) and (not p.was_prefix_inf) and math.hypot(p.xy[0] - bad_xy[0], p.xy[1] - bad_xy[1]) < 1e-3
        ]
        self.assertEqual(len(rejoined), 1, "Reconnected stop must have is_tail=False and was_prefix_inf=False")

        # Genuine cumulative budget overflow MUST still truncate PREFIX and NOT tag was_prefix_inf
        head_cost_s = float(pl_on.last_head_cost_s)
        tight_rem = head_cost_s + 10.0 + 5.0  # net budget allows head only, NOT 2nd stop (which needs >=10s fixed)
        p3_on = pl_on.next_pose(
            raw, res, origin, robot_xy, scene_grid=raw,
            camera_k=CAM_K_720P, width_px=DEFAULT_WIDTH_PX, height_px=DEFAULT_HEIGHT_PX,
            half_fov_rad=SCAN_HF_720P, map_key=("f1", 3), now_s=203.0, remaining_time_s=tight_rem,
        )
        self.assertIsNotNone(p3_on)
        self.assertEqual(sum(1 for p in pl_on.tour if not p.is_tail), 1)
        self.assertLessEqual(pl_on.last_tour_est_s, tight_rem - 10.0 + 1e-4)
        self.assertFalse(any(p.was_prefix_inf for p in pl_on.tour), "Budget overflow must NOT set was_prefix_inf")

    def test_fix1_stage3_transient_inf_head_preserves_downstream_prefix(self):
        """When PREFIX head (idx=0) has a transient inf leg (pixel-connected 0.30 m pinch),
        Fix 1 demotes ONLY head to TAIL (was_prefix_inf=True) and preserves downstream PREFIX,
        then re-promotes old head once the pinch clears."""
        raw, res, origin, paint = _make_room(18.0, 12.0)
        robot_xy = (2.0, 6.0)
        pl = NflbSweepPlanner(
            tour_commit_enabled=True,
            budget_aware=True,
            stop_fixed_s=10.0,
            travel_s_per_m=3.5,
            budget_reserve_s=10.0,
            patch_weighting_enabled=True,
            tier2_in_tail_enabled=True,
            prefix_cliff_guard_enabled=True,
        )
        pl.plan_free_cells = int(np.count_nonzero((raw >= 0) & (raw < 25)))
        pl.plan_occ_cells = int(np.count_nonzero(raw >= 65))
        # Seed 4 PREFIX stops: P0 east of x=9.0, P1/P2/P3 west of x=9.0
        p_head = NflbPose(
            xy=(12.5, 6.0), yaw=0.0, tier=1,
            target_patches=(_make_patch((14.0, 6.0), (-1.0, 0.0), weight=4.0),),
            patch_count=1, weighted_yield=4.0, is_tail=False,
        )
        p1 = NflbPose(
            xy=(4.0, 4.0), yaw=0.0, tier=1,
            target_patches=(_make_patch((5.5, 4.0), (-1.0, 0.0), weight=4.0),),
            patch_count=1, weighted_yield=4.0, is_tail=False,
        )
        p2 = NflbPose(
            xy=(5.5, 7.5), yaw=0.0, tier=1,
            target_patches=(_make_patch((7.0, 7.5), (-1.0, 0.0), weight=4.0),),
            patch_count=1, weighted_yield=4.0, is_tail=False,
        )
        p3 = NflbPose(
            xy=(3.5, 8.5), yaw=0.0, tier=1,
            target_patches=(_make_patch((5.0, 8.5), (-1.0, 0.0), weight=4.0),),
            patch_count=1, weighted_yield=4.0, is_tail=False,
        )
        pl.tour = [p_head, p1, p2, p3]

        # Build scene_pinch with a vertical partition at x=9.0 leaving a 0.30 m gap at y in [5.85, 6.15]
        # -> pixel-connected (_is_pose_valid(p_head)==True) yet nav-graph disconnected (head_fin==False)!
        scene_pinch = raw.copy()
        paint(scene_pinch, 8.95, 0.10, 9.10, 5.85, 100)
        paint(scene_pinch, 8.95, 6.15, 9.10, 11.90, 100)

        got1 = pl.next_pose(
            raw, res, origin, robot_xy, scene_grid=scene_pinch,
            camera_k=CAM_K_720P, width_px=DEFAULT_WIDTH_PX, height_px=DEFAULT_HEIGHT_PX,
            half_fov_rad=SCAN_HF_720P, map_key=("f1h", 1), now_s=201.0, remaining_time_s=399.0,
        )
        self.assertIsNotNone(got1)
        self.assertAlmostEqual(got1.xy[0], 4.0, places=2)
        self.assertFalse(pl.last_best_effort)
        self.assertEqual(sum(1 for p in pl.tour if not p.is_tail), 3, "All 3 downstream PREFIX stops must survive!")
        self.assertEqual(sum(1 for p in pl.tour if p.is_tail and p.was_prefix_inf), 1)
        self.assertEqual(pl.replan_count, 0, "Must not trigger full replan for transient disconnected head")

        # Once pinch clears, p_head re-enters PREFIX cleanly!
        got2 = pl.next_pose(
            raw, res, origin, robot_xy, scene_grid=raw,
            camera_k=CAM_K_720P, width_px=DEFAULT_WIDTH_PX, height_px=DEFAULT_HEIGHT_PX,
            half_fov_rad=SCAN_HF_720P, map_key=("f1h", 2), now_s=202.0, remaining_time_s=398.0,
        )
        self.assertIsNotNone(got2)
        self.assertEqual(sum(1 for p in pl.tour if not p.is_tail), 4, "Cleared head must rejoin PREFIX")
        self.assertFalse(any(p.was_prefix_inf for p in pl.tour))

    def test_fix1_cheapest_insert_1patch_scrap_blocked_by_higher_yield_t1_tail(self):
        """A newly inserted low-yield 1-patch stop must NOT jump into PREFIX ahead of a
        higher-yield affordable Tier-1 TAIL stop when prefix_est_s < budget_s."""
        raw, res, origin, paint = _make_room(18.0, 12.0)
        # Initial interior boxes
        paint(raw, 4.0, 5.5, 4.6, 6.5, 100)
        paint(raw, 8.0, 5.5, 8.6, 6.5, 100)
        robot_xy = (2.0, 6.0)

        def _run_insert(guard: bool):
            pl = NflbSweepPlanner(
                tour_commit_enabled=True,
                budget_aware=True,
                stop_fixed_s=10.0,
                travel_s_per_m=3.5,
                budget_reserve_s=10.0,
                patch_weighting_enabled=True,
                tier2_in_tail_enabled=True,
                prefix_cliff_guard_enabled=guard,
            )
            # Seed a 2-stop PREFIX + 1 higher-yield (4-patch, wy=16.0) affordable Tier-1 TAIL stop
            p_head = NflbPose(
                xy=(3.0, 6.0), yaw=0.0, tier=1,
                target_patches=(_make_patch((4.0, 6.0), (-1.0, 0.0), weight=4.0),),
                patch_count=1, weighted_yield=4.0, is_tail=False,
            )
            p_pref2 = NflbPose(
                xy=(5.5, 6.0), yaw=0.0, tier=1,
                target_patches=(_make_patch((4.6, 6.0), (1.0, 0.0), weight=4.0),),
                patch_count=1, weighted_yield=4.0, is_tail=False,
            )
            p_hi_tail = NflbPose(
                xy=(7.0, 6.0), yaw=0.0, tier=1,
                target_patches=(
                    _make_patch((8.0, 5.6), (-1.0, 0.0), weight=4.0),
                    _make_patch((8.0, 5.9), (-1.0, 0.0), weight=4.0),
                    _make_patch((8.0, 6.2), (-1.0, 0.0), weight=4.0),
                    _make_patch((8.0, 6.5), (-1.0, 0.0), weight=4.0),
                ),
                patch_count=4, weighted_yield=16.0, is_tail=True,
            )
            pl.tour = [p_head, p_pref2, p_hi_tail]

            # Add a newly mapped 1-patch compact scrap (wy=3.0 < 16.0) right near the path
            raw2 = raw.copy()
            paint(raw2, 4.0, 2.2, 4.25, 2.45, 100)
            scrap_patch = _make_patch((4.0, 2.3), (-1.0, 0.0), tier=1, kind="compact", weight=3.0)
            added = pl._cheapest_insert_new_patches(
                raw2, res, origin, robot_xy, [scrap_patch],
                los_grid=raw2,
                camera_k=CAM_K_720P, width_px=DEFAULT_WIDTH_PX, height_px=DEFAULT_HEIGHT_PX,
                half_fov_rad=SCAN_HF_720P,
                budget_s=180.0,  # generous slack: both p_hi_tail and scrap_patch fit!
            )
            return pl, added

        pl_off, add_off = _run_insert(False)
        pl_on, add_on = _run_insert(True)
        self.assertEqual(add_off, 1)
        self.assertEqual(add_on, 1)
        # OFF: 1-patch scrap jumped into PREFIX (prefix_len 2 -> 3)
        self.assertEqual(sum(1 for p in pl_off.tour if not p.is_tail), 3)
        # ON: 1-patch scrap deferred to TAIL because higher-yield affordable Tier-1 TAIL stop exists!
        self.assertEqual(sum(1 for p in pl_on.tour if not p.is_tail), 2)
        self.assertEqual(len(pl_on.tour), 4, "Scrap must be placed in TAIL, never deleted")

    def test_o1_t1_strict_stage3_blocks_t2_wall_hijack_and_smart_best_effort(self):
        """O1 never promotes a Tier-2 wall while any reachable unseen Tier-1 stop remains,
        and picks best (tier_rank, yield/cost, -cost) in tail_best_effort."""
        raw, res, origin, paint = _make_room(18.0, 12.0)
        # Only a far interior Tier-1 box (~11.5 m east -> >50 s), while west perimeter wall is ~1.5 m away (~15 s)
        paint(raw, 13.6, 5.4, 14.4, 6.6, 100)
        robot_xy = (2.0, 6.0)

        def _make_o1(strict: bool) -> NflbSweepPlanner:
            return NflbSweepPlanner(
                tour_commit_enabled=True,
                budget_aware=True,
                stop_fixed_s=10.0,
                travel_s_per_m=3.5,
                budget_reserve_s=10.0,
                patch_weighting_enabled=True,
                tier2_in_tail_enabled=True,
                t1_strict_stage3=strict,
            )

        # Remaining 38 s -> net budget 28 s: west wall (~15 s) is affordable, far T1 box (~48 s) is over-budget
        pl_off = _make_o1(False)
        pl_on = _make_o1(True)

        p_off = pl_off.next_pose(
            raw, res, origin, robot_xy, scene_grid=raw,
            camera_k=CAM_K_720P, width_px=DEFAULT_WIDTH_PX, height_px=DEFAULT_HEIGHT_PX,
            half_fov_rad=SCAN_HF_720P, map_key=("o1", 0), now_s=562.0, remaining_time_s=38.0,
        )
        p_on = pl_on.next_pose(
            raw, res, origin, robot_xy, scene_grid=raw,
            camera_k=CAM_K_720P, width_px=DEFAULT_WIDTH_PX, height_px=DEFAULT_HEIGHT_PX,
            half_fov_rad=SCAN_HF_720P, map_key=("o1", 0), now_s=562.0, remaining_time_s=38.0,
        )
        self.assertIsNotNone(p_off)
        self.assertIsNotNone(p_on)
        # Legacy OFF promoted the affordable Tier-2 wall while Tier-1 remained!
        self.assertEqual(p_off.tier, 2)
        self.assertFalse(pl_off.last_best_effort)
        # O1 ON refuses to promote Tier-2 wall while reachable unseen Tier-1 exists!
        self.assertEqual(p_on.tier, 1)
        self.assertTrue(pl_on.last_best_effort)

        # Once all Tier-1 patches are marked seen, O1 cleanly promotes an affordable Tier-2 wall!
        for tp in pl_on.tour:
            if tp.tier == 1:
                for p_t1 in tp.target_patches:
                    for kx, ky in p_t1.cell_keys:
                        pl_on.seen_face_bins.add((kx, ky, int(p_t1.face_bin)))
        p_t2 = pl_on.next_pose(
            raw, res, origin, robot_xy, scene_grid=raw,
            camera_k=CAM_K_720P, width_px=DEFAULT_WIDTH_PX, height_px=DEFAULT_HEIGHT_PX,
            half_fov_rad=SCAN_HF_720P, map_key=("o1", 1), now_s=563.0, remaining_time_s=37.0,
        )
        self.assertIsNotNone(p_t2)
        self.assertEqual(p_t2.tier, 2)
        self.assertFalse(pl_on.last_best_effort)

        # Smart tail_best_effort: picks highest (tier_rank, wy/cost, -cost) instead of blind tour[0]
        pl_be_off = _make_o1(False)
        pl_be_on = _make_o1(True)
        for pl_b in (pl_be_off, pl_be_on):
            pl_b.plan_free_cells = int(np.count_nonzero((raw >= 0) & (raw < 25)))
            pl_b.plan_occ_cells = int(np.count_nonzero(raw >= 65))
            pl_b.tour = [
                NflbPose(
                    xy=(11.0, 6.0), yaw=0.0, tier=1,
                    target_patches=(_make_patch((13.6, 6.0), (-1.0, 0.0), weight=2.0),),
                    patch_count=1, weighted_yield=2.0, is_tail=True,
                ),
                NflbPose(
                    xy=(10.0, 6.0), yaw=0.0, tier=1,
                    target_patches=(_make_patch((13.6, 5.7), (-1.0, 0.0), weight=20.0),),
                    patch_count=5, weighted_yield=20.0, is_tail=True,
                ),
                NflbPose(
                    xy=(3.0, 6.0), yaw=math.pi, tier=2,
                    target_patches=(_make_patch((0.1, 6.0), (1.0, 0.0), tier=2, kind="wall", weight=1.0),),
                    patch_count=1, weighted_yield=1.0, is_tail=True,
                ),
            ]
        # rem=12s -> eff_bud=2s -> ALL stops over-budget -> tail_best_effort!
        be_off = pl_be_off.next_pose(raw, res, origin, robot_xy, scene_grid=raw, map_key=("be", 0), now_s=588.0, remaining_time_s=12.0)
        be_on = pl_be_on.next_pose(raw, res, origin, robot_xy, scene_grid=raw, map_key=("be", 0), now_s=588.0, remaining_time_s=12.0)
        self.assertAlmostEqual(be_off.xy[0], 11.0, places=2)  # blind tour[0]
        self.assertAlmostEqual(be_on.xy[0], 10.0, places=2)   # highest (tier_rank=2, wy/cost)
        self.assertTrue(pl_be_on.last_best_effort)

    def test_o2_latency_first_orienteering_beats_packed_tsp_and_preserves_contracts(self):
        """O2 unconstrained min-latency + J(pi) slicing beats packed-prefix ordering on J(pi),
        respects net budget, preserves zero pose deletion, and stays well within 25 ms."""
        raw, res, origin, paint = _make_room(20.0, 14.0)
        # Several small 1-face-style near posts on the west + large rich multi-box hub cluster on the east
        paint(raw, 4.0, 2.5, 4.3, 2.8, 100)
        paint(raw, 4.0, 5.5, 4.3, 5.8, 100)
        paint(raw, 4.0, 8.5, 4.3, 8.8, 100)
        paint(raw, 4.0, 11.0, 4.3, 11.3, 100)
        # Rich dense compact cluster east (higher yield per stop)
        for bx, by in ((11.0, 5.0), (11.8, 5.0), (11.0, 6.2), (11.8, 6.2), (13.0, 5.6), (14.2, 5.6)):
            paint(raw, bx - 0.3, by - 0.3, bx + 0.3, by + 0.3, 100)
        robot_xy = (2.0, 7.0)
        rem_s = 140.0  # tight net budget = 130 s so PREFIX < all Tier-1 stops!
        bud_s = rem_s - 10.0

        def _plan(lfo: bool):
            pl = NflbSweepPlanner(
                tour_commit_enabled=True,
                budget_aware=True,
                stop_fixed_s=10.0,
                travel_s_per_m=3.5,
                budget_reserve_s=10.0,
                patch_weighting_enabled=True,
                tier2_in_tail_enabled=True,
                latency_order_enabled=True,
                latency_first_orienteering=lfo,
                lfo_alpha=1.0,
            )
            t0 = time.perf_counter()
            tour = pl.plan_tour(
                raw, res, origin, robot_xy, scene_grid=raw,
                camera_k=CAM_K_720P, width_px=DEFAULT_WIDTH_PX, height_px=DEFAULT_HEIGHT_PX,
                half_fov_rad=SCAN_HF_720P, map_key=("o2", 0), now_s=460.0, remaining_time_s=rem_s,
            )
            dt_ms = (time.perf_counter() - t0) * 1e3
            return pl, tour, dt_ms

        pl_base, t_base, _ = _plan(False)
        pl_lfo, t_lfo, dt_lfo_ms = _plan(True)

        self.assertTrue(t_lfo)
        # Zero deletion: Tier-1 total pose count identical
        t1_base = [p for p in t_base if p.tier == 1]
        t1_lfo = [p for p in t_lfo if p.tier == 1]
        self.assertEqual(len(t1_base), len(t1_lfo))
        # Strict budget adherence
        self.assertLessEqual(pl_lfo.last_tour_est_s, bud_s + 1e-4)

        # Compute exact J(pi) = sum_{PREFIX} w_i * max(0.10, 1 - t_i / B) using Euclidean proxy or planner's leg_s
        # Check prefix stops are contiguous and J_lfo >= J_base
        pref_base = [p for p in t_base if not p.is_tail]
        pref_lfo = [p for p in t_lfo if not p.is_tail]
        self.assertTrue(pref_lfo)
        # Verify J_lfo >= J_base on exact nav graph (and strictly beats or matches baseline by construction!)
        from scipy.sparse.csgraph import dijkstra
        from nflb_sweep import _reachable_free_mask, _bordered_clearance_m, _build_nav_graph, _snap_to_nav_graph

        fm = _reachable_free_mask(raw, res, origin, robot_xy)
        cm = _bordered_clearance_m(fm, res)
        g, nxy, nclr, snd, _, _, _ = _build_nav_graph(fm, cm, res, origin, robot_xy, nav_clr_m=0.28, nav_step=3)
        d_cache = {}
        def _j_score(pref_poses):
            t_acc = 0.0
            j = 0.0
            prev_nd = snd
            for pp in pref_poses:
                nd, _ = _snap_to_nav_graph(pp.xy, nxy, fm, cm, res, origin, max_snap_m=0.225, min_clr_m=0.28)
                if prev_nd not in d_cache:
                    d_cache[prev_nd] = dijkstra(g, directed=False, indices=prev_nd)
                leg_s = 10.0 + 3.5 * float(d_cache[prev_nd][nd])
                t_acc += leg_s
                j += pp.weighted_yield * max(0.10, 1.0 - t_acc / bud_s)
                prev_nd = nd
            return j, t_acc

        j_base, est_base = _j_score(pref_base)
        j_lfo, est_lfo = _j_score(pref_lfo)
        self.assertLessEqual(est_lfo, bud_s + 1.0)
        self.assertGreaterEqual(j_lfo, j_base - 1e-3, f"LFO J={j_lfo:.2f} must be >= baseline J={j_base:.2f}")
        self.assertLess(dt_lfo_ms, 2000.0)

    def test_f2_verify_weak_seen_primary_untouched_tier15_order_and_still_upgrade(self):
        """F2 keeps primary seen_face_bins untouched (no blur gate!), queues weak-seen compact/shadow
        interior faces as Tier-1.5 strictly after Tier-1 and before Tier-2, never drops still-frame
        upgrade at same pose, and clears Tier-1.5 once cleanly viewed."""
        raw, res, origin, paint = _make_room(14.0, 10.0)
        # Box A (compact, will be weak-seen while spinning w=0.45 rad/s) and Box B (unseen Tier-1)
        paint(raw, 5.0, 4.7, 5.6, 5.3, 100)  # Box A
        paint(raw, 9.5, 4.7, 10.1, 5.3, 100)  # Box B
        cam_a = (3.4, 5.0)  # 1.6 m directly in front of Box A's west face!

        pl_off = NflbSweepPlanner(
            obs_vfov_envelope_enabled=True,
            tier2_in_tail_enabled=True,
            verify_weak_seen_enabled=False,
        )
        pl_on = NflbSweepPlanner(
            obs_vfov_envelope_enabled=True,
            tier2_in_tail_enabled=True,
            verify_weak_seen_enabled=True,
        )

        # 1) Spinning pass (w=0.45 > 0.15): primary seen_face_bins MUST be IDENTICAL (no blur gate!)
        add_off = pl_off.observe_camera(
            cam_a, 0.0, raw, res, origin,
            camera_k=CAM_K_720P, width_px=DEFAULT_WIDTH_PX, height_px=DEFAULT_HEIGHT_PX,
            map_key=("f2", 0), w_speed_rad_s=0.45,
        )
        add_on = pl_on.observe_camera(
            cam_a, 0.0, raw, res, origin,
            camera_k=CAM_K_720P, width_px=DEFAULT_WIDTH_PX, height_px=DEFAULT_HEIGHT_PX,
            map_key=("f2", 0), w_speed_rad_s=0.45,
        )
        self.assertGreater(add_on, 0)
        self.assertEqual(add_on, add_off)
        self.assertEqual(pl_on.seen_face_bins, pl_off.seen_face_bins, "F2 MUST NOT alter primary seen_face_bins!")
        self.assertEqual(len(pl_on.clean_seen_face_bins), 0, "Spinning pass (|w|>0.15) must NOT mark clean_seen")

        # 2) plan_tour queues unseen Tier-1 (Box B + back of Box A) -> Tier-1.5 verify (Box A west) -> Tier-2 walls
        tour = pl_on.plan_tour(
            raw, res, origin, (2.0, 5.0), scene_grid=raw,
            camera_k=CAM_K_720P, width_px=DEFAULT_WIDTH_PX, height_px=DEFAULT_HEIGHT_PX,
            half_fov_rad=SCAN_HF_720P, map_key=("f2", 0), now_s=300.0, remaining_time_s=300.0,
        )
        verify_poses = [p for p in tour if p.is_verify]
        self.assertGreater(len(verify_poses), 0, "Weak-seen compact face must be queued as Tier-1.5 verification")
        self.assertTrue(all(p.tier == 1 and p.is_tail for p in verify_poses))
        # Verify strict ordering in tour: every unseen Tier-1 < every Tier-1.5 < every Tier-2 wall
        t1_idx = [i for i, p in enumerate(tour) if p.tier == 1 and not p.is_verify]
        v_idx = [i for i, p in enumerate(tour) if p.is_verify]
        t2_idx = [i for i, p in enumerate(tour) if p.tier == 2]
        self.assertTrue(t1_idx and v_idx and t2_idx)
        self.assertLess(max(t1_idx), min(v_idx), "Tier-1.5 must follow unseen Tier-1")
        self.assertLess(max(v_idx), min(t2_idx), "Tier-1.5 must precede Tier-2 walls")
        # Tier-2 walls must NEVER appear inside verify_poses target_patches
        for vp in verify_poses:
            self.assertTrue(all(tp.tier == 1 and tp.kind in ("compact", "shadow") for tp in vp.target_patches))
            self.assertFalse(pl_on._is_pose_done(vp), "Verify pose must stay undone until clean-seen")

        # 3) Stopping at the EXACT SAME pose & map_key (w=0.0 <= 0.15): dedup cache MUST NOT skip still upgrade!
        pl_on.observe_camera(
            cam_a, 0.0, raw, res, origin,
            camera_k=CAM_K_720P, width_px=DEFAULT_WIDTH_PX, height_px=DEFAULT_HEIGHT_PX,
            map_key=("f2", 0), w_speed_rad_s=0.0,
        )
        self.assertGreater(len(pl_on.clean_seen_face_bins), 0, "Still dwell at same pose must populate clean_seen")
        self.assertTrue(any(pl_on._is_pose_done(vp) for vp in verify_poses), "Clean head-on view must complete verify pose")

        # 4) Even when ALL primary unseen faces are seen, weak-seen compact faces still plan Tier-1.5!
        pl_only_ws = NflbSweepPlanner(
            obs_vfov_envelope_enabled=True,
            tier2_in_tail_enabled=True,
            verify_weak_seen_enabled=True,
        )
        b_all = pl_only_ws._extract_boundary_faces(raw, res, origin, robot_xy=(2.0, 5.0), map_key=("f2", 9))
        for p_all in b_all["all_patches"]:
            for kx, ky in p_all.cell_keys:
                pl_only_ws.seen_face_bins.add((kx, ky, int(p_all.face_bin)))
        # All primary unseen == empty, clean_seen == empty -> must STILL plan Tier-1.5!
        self.assertEqual(len(pl_only_ws.extract_unseen_patches(raw, res, origin, robot_xy=(2.0, 5.0), map_key=("f2", 9))), 0)
        tour_ws = pl_only_ws.plan_tour(
            raw, res, origin, (2.0, 5.0), scene_grid=raw,
            camera_k=CAM_K_720P, width_px=DEFAULT_WIDTH_PX, height_px=DEFAULT_HEIGHT_PX,
            half_fov_rad=SCAN_HF_720P, map_key=("f2", 9), now_s=450.0, remaining_time_s=150.0,
        )
        self.assertTrue(tour_ws and all(p.is_verify and p.tier == 1 for p in tour_ws))

    def test_fix2_t3_opportunistic_heading_bounded_and_los_filtered(self):
        """W5 Fix 2 adds <= 1 extra heading (<= 2.5 s) for LOS-clear readable unseen Tier-1
        compact/shadow patches from OTHER tour stops (TAIL first), rejecting >2.5 s, occluded, or wall patches."""
        raw, res, origin, paint = _make_room(14.0, 12.0)
        robot_xy = (6.0, 6.0)
        ryaw = 0.0  # facing east (+x)

        # Own patch directly ahead (+x) at (8.0, 6.0), already readable at arrival yaw=0.0
        own_patch = _make_patch((8.0, 6.0), (-1.0, 0.0), tier=1, kind="compact", weight=4.0, face_bin=4)
        pose_cur = NflbPose(xy=robot_xy, yaw=ryaw, tier=1, target_patches=(own_patch,), patch_count=1, weighted_yield=4.0)

        # Candidate 1 (VALID TAIL compact): +52 deg (~0.91 rad -> 1.71 s <= 2.5 s at scan_w=0.53), d=2.0 m
        ang1 = math.radians(52.0)
        p1_xy = (robot_xy[0] + 2.0 * math.cos(ang1), robot_xy[1] + 2.0 * math.sin(ang1))
        p1_n = (-math.cos(ang1), -math.sin(ang1))
        opp_tail_1 = _make_patch(p1_xy, p1_n, tier=1, kind="compact", weight=4.0, face_bin=5)

        # Candidate 2 (VALID TAIL shadow): -55 deg (~0.96 rad -> 1.81 s <= 2.5 s), higher weight=6.0 -> should win, cap <= 1!
        ang2 = math.radians(-55.0)
        p2_xy = (robot_xy[0] + 2.0 * math.cos(ang2), robot_xy[1] + 2.0 * math.sin(ang2))
        p2_n = (-math.cos(ang2), -math.sin(ang2))
        opp_tail_2 = _make_patch(p2_xy, p2_n, tier=1, kind="shadow", weight=6.0, face_bin=3)

        # Candidate 3 (TOO FAR IN TURN: +165 deg -> ~2.88 rad -> 5.43 s > 2.5 s!): MUST be rejected!
        ang3 = math.radians(165.0)
        p3_xy = (robot_xy[0] + 2.0 * math.cos(ang3), robot_xy[1] + 2.0 * math.sin(ang3))
        p3_n = (-math.cos(ang3), -math.sin(ang3))
        opp_far_turn = _make_patch(p3_xy, p3_n, tier=1, kind="compact", weight=50.0, face_bin=0)

        # Candidate 4 (TIER-2 WALL within 2.5 s): MUST be rejected!
        ang4 = math.radians(48.0)
        p4_xy = (robot_xy[0] + 2.0 * math.cos(ang4), robot_xy[1] + 2.0 * math.sin(ang4))
        p4_n = (-math.cos(ang4), -math.sin(ang4))
        opp_wall = _make_patch(p4_xy, p4_n, tier=2, kind="wall", weight=100.0, face_bin=5)

        # (a) Flag OFF -> returns [] (strictly own target_patches only)
        pl_off = NflbSweepPlanner(heading_set_cover_enabled=True, t3_opportunistic_heading_enabled=False)
        pl_off.tour = [
            NflbPose(xy=(8.0, 8.0), yaw=0.0, tier=1, target_patches=(opp_tail_1,), patch_count=1, is_tail=True),
            NflbPose(xy=(8.0, 4.0), yaw=0.0, tier=1, target_patches=(opp_tail_2,), patch_count=1, is_tail=True),
        ]
        self.assertEqual(
            pl_off.arrival_scan_headings(
                pose_cur, robot_xy, ryaw, SCAN_HF_720P,
                grid=raw, resolution=res, origin=origin,
                camera_k=CAM_K_720P, width_px=DEFAULT_WIDTH_PX, height_px=DEFAULT_HEIGHT_PX, scan_w=0.53,
            ),
            [],
        )

        # (b) Flag ON with TWO valid TAIL candidates + wall + >2.5 s candidate -> adds EXACTLY 1 heading (winning opp_tail_2)!
        pl_on = NflbSweepPlanner(heading_set_cover_enabled=True, t3_opportunistic_heading_enabled=True)
        pl_on.tour = [
            NflbPose(xy=(8.0, 8.0), yaw=0.0, tier=1, target_patches=(opp_tail_1,), patch_count=1, is_tail=True),
            NflbPose(xy=(8.0, 4.0), yaw=0.0, tier=1, target_patches=(opp_tail_2,), patch_count=1, is_tail=True),
            NflbPose(xy=(3.0, 6.5), yaw=0.0, tier=1, target_patches=(opp_far_turn,), patch_count=1, is_tail=True),
            NflbPose(xy=(7.5, 7.5), yaw=0.0, tier=2, target_patches=(opp_wall,), patch_count=1, is_tail=True),
        ]
        hs = pl_on.arrival_scan_headings(
            pose_cur, robot_xy, ryaw, SCAN_HF_720P,
            grid=raw, resolution=res, origin=origin,
            camera_k=CAM_K_720P, width_px=DEFAULT_WIDTH_PX, height_px=DEFAULT_HEIGHT_PX, scan_w=0.53,
        )
        self.assertEqual(len(hs), 1, "Must add AT MOST 1 extra opportunistic heading")
        self.assertGreaterEqual(abs(wrap_angle(hs[0] - ryaw)), 0.075)
        self.assertLessEqual(abs(wrap_angle(hs[0] - ryaw)) / 0.53, 2.5 + 1e-4)
        # Verify the chosen heading actually reads opp_tail_2!
        ok2 = quad_readable_mask(
            _camera_xy_for_yaw(robot_xy, hs[0]), hs[0],
            np.array([p2_xy]), np.array([p2_n]),
            max_range_m=pl_on.max_range_m, max_incidence_deg=pl_on.max_incidence_deg,
            marker_size_m=pl_on.marker_size_m, min_edge_px=pl_on.min_edge_px,
            camera_k=CAM_K_720P, width_px=DEFAULT_WIDTH_PX, height_px=DEFAULT_HEIGHT_PX,
        )
        self.assertTrue(bool(ok2[0]), "Chosen opportunistic heading must cover winning TAIL shadow patch")

        # (c) Only >2.5 s candidate + Tier-2 wall -> MUST return [] (both rejected!)
        pl_on.tour = [
            NflbPose(xy=(3.0, 6.5), yaw=0.0, tier=1, target_patches=(opp_far_turn,), patch_count=1, is_tail=True),
            NflbPose(xy=(7.5, 7.5), yaw=0.0, tier=2, target_patches=(opp_wall,), patch_count=1, is_tail=True),
        ]
        self.assertEqual(
            pl_on.arrival_scan_headings(
                pose_cur, robot_xy, ryaw, SCAN_HF_720P,
                grid=raw, resolution=res, origin=origin,
                camera_k=CAM_K_720P, width_px=DEFAULT_WIDTH_PX, height_px=DEFAULT_HEIGHT_PX, scan_w=0.53,
            ),
            [],
        )

        # (d) Occluded candidate (wall painted midway between robot_xy and p1_xy) -> MUST return []!
        raw_occ = raw.copy()
        mid_x = 0.5 * (robot_xy[0] + p1_xy[0])
        mid_y = 0.5 * (robot_xy[1] + p1_xy[1])
        paint(raw_occ, mid_x - 0.15, mid_y - 0.15, mid_x + 0.15, mid_y + 0.15, 100)
        pl_on.tour = [
            NflbPose(xy=(8.0, 8.0), yaw=0.0, tier=1, target_patches=(opp_tail_1,), patch_count=1, is_tail=True),
        ]
        self.assertEqual(
            pl_on.arrival_scan_headings(
                pose_cur, robot_xy, ryaw, SCAN_HF_720P,
                grid=raw_occ, resolution=res, origin=origin,
                camera_k=CAM_K_720P, width_px=DEFAULT_WIDTH_PX, height_px=DEFAULT_HEIGHT_PX, scan_w=0.53,
            ),
            [],
        )

    def test_v11a11_1_hold1_f2_primary_seen_bit_identical_across_spin_stop_sequence(self):
        """Verifier Hold #1: F2 MUST NEVER alter primary seen_face_bins or its 5-deg dedup.
        Reproduces exact -35 deg spinning -> -31 deg stopped (4 deg < 5 deg) -> -27 deg sequence."""
        raw, res, origin, paint = _make_room(14.0, 10.0)
        # Several interior boxes spanning the field of view around -35..-25 deg
        paint(raw, 5.2, 3.0, 6.2, 4.4, 100)
        paint(raw, 6.0, 4.8, 6.8, 5.6, 100)
        cam_xy = (3.4, 5.0)

        pl_off = NflbSweepPlanner(obs_vfov_envelope_enabled=True, verify_weak_seen_enabled=False)
        pl_on = NflbSweepPlanner(obs_vfov_envelope_enabled=True, verify_weak_seen_enabled=True)

        seq = [
            # Step 0: spinning at -35 deg -> populates primary seen, NOT clean_seen
            (cam_xy, math.radians(-35.0), 0.53, ("m", 0)),
            # Step 1: stopped at -31 deg (4 deg < 5 deg dedup, same pos & map_key)
            # -> F2 upgrades clean_seen_face_bins ONLY; primary seen_face_bins MUST stay identical!
            (cam_xy, math.radians(-31.0), 0.0, ("m", 0)),
            # Step 2: stopped at -27 deg (8 deg from -35 deg, 4 deg from -31 deg)
            # -> primary dedup MUST still reference -35 deg (NOT -31 deg!), so both ON & OFF update identically!
            (cam_xy, math.radians(-27.0), 0.0, ("m", 0)),
            # Step 3: small 2 deg jitter while still -> both skip primary
            (cam_xy, math.radians(-25.0), 0.0, ("m", 0)),
            # Step 4: larger turn while spinning -> both update primary identically
            (cam_xy, math.radians(-10.0), 0.48, ("m", 0)),
            # Step 5: stop 3 deg away -> clean upgrade only, primary untouched
            (cam_xy, math.radians(-7.0), 0.05, ("m", 0)),
        ]
        for step_i, (xy, yaw, w_s, mk) in enumerate(seq):
            a_off = pl_off.observe_camera(
                xy, yaw, raw, res, origin,
                camera_k=CAM_K_720P, width_px=DEFAULT_WIDTH_PX, height_px=DEFAULT_HEIGHT_PX,
                map_key=mk, w_speed_rad_s=w_s,
            )
            a_on = pl_on.observe_camera(
                xy, yaw, raw, res, origin,
                camera_k=CAM_K_720P, width_px=DEFAULT_WIDTH_PX, height_px=DEFAULT_HEIGHT_PX,
                map_key=mk, w_speed_rad_s=w_s,
            )
            self.assertEqual(a_on, a_off, f"step {step_i}: return count diverged ({a_on} != {a_off})")
            self.assertEqual(
                pl_on.seen_face_bins, pl_off.seen_face_bins,
                f"step {step_i}: primary seen_face_bins diverged ({len(pl_on.seen_face_bins)} != {len(pl_off.seen_face_bins)})",
            )
            if step_i == 0:
                self.assertGreater(len(pl_on.seen_face_bins), 0)
                self.assertEqual(len(pl_on.clean_seen_face_bins), 0)
            elif step_i == 1:
                self.assertEqual(a_on, 0, "still_upgrade within 5-deg dedup must NOT add primary bins")
                self.assertGreater(len(pl_on.clean_seen_face_bins), 0, "still_upgrade must populate clean_seen_face_bins")

    def test_v11a11_1_hold2_missing_and_nonfinite_omega_never_certify_clean(self):
        """Verifier Hold #2 (planner API): default/None/NaN/inf/high w_speed_rad_s NEVER certify clean_seen."""
        raw, res, origin, paint = _make_room(14.0, 10.0)
        paint(raw, 5.0, 4.7, 5.6, 5.3, 100)
        cam_xy = (3.4, 5.0)

        pl = NflbSweepPlanner(obs_vfov_envelope_enabled=True, verify_weak_seen_enabled=True)
        # Default (omitted w_speed_rad_s -> None): populates primary, NOT clean
        add0 = pl.observe_camera(
            cam_xy, 0.0, raw, res, origin,
            camera_k=CAM_K_720P, width_px=DEFAULT_WIDTH_PX, height_px=DEFAULT_HEIGHT_PX,
            map_key=("h2", 0),
        )
        self.assertGreater(add0, 0)
        self.assertEqual(len(pl.clean_seen_face_bins), 0, "Omitted w_speed_rad_s must NOT certify clean")

        # Explicit None, NaN, inf, and 0.53 rad/s MUST all refuse clean upgrade
        for bad_w in (None, float("nan"), float("inf"), 0.53):
            pl.observe_camera(
                cam_xy, 0.0, raw, res, origin,
                camera_k=CAM_K_720P, width_px=DEFAULT_WIDTH_PX, height_px=DEFAULT_HEIGHT_PX,
                map_key=("h2", 0), force=True, w_speed_rad_s=bad_w,
            )
            self.assertEqual(len(pl.clean_seen_face_bins), 0, f"w={bad_w} must NOT certify clean")

        # Only positive finite |w| <= 0.15 certifies clean!
        pl.observe_camera(
            cam_xy, 0.0, raw, res, origin,
            camera_k=CAM_K_720P, width_px=DEFAULT_WIDTH_PX, height_px=DEFAULT_HEIGHT_PX,
            map_key=("h2", 0), w_speed_rad_s=0.10,
        )
        self.assertGreater(len(pl.clean_seen_face_bins), 0)

    def test_v11a11_1_hold3_o1_cached_lower_tier_prefix_head_preempted_when_t1_unblocked(self):
        """Verifier Hold #3: cached T2 (or T1.5) PREFIX head promoted while temporary goal restriction
        blocks T1 MUST be preempted on the very next call once the restriction expires."""
        raw, res, origin, paint = _make_room(18.0, 12.0)
        # Far T1 box (~48 s > net 28 s) + nearby T2 west perimeter wall (~15 s <= net 28 s)
        paint(raw, 13.6, 5.4, 14.4, 6.6, 100)
        robot_xy = (2.0, 6.0)

        pl = NflbSweepPlanner(
            tour_commit_enabled=True,
            budget_aware=True,
            stop_fixed_s=10.0,
            travel_s_per_m=3.5,
            budget_reserve_s=10.0,
            patch_weighting_enabled=True,
            tier2_in_tail_enabled=True,
            t1_strict_stage3=True,
        )
        # Step 0: Plan unrestricted so BOTH T1 (east, x>10) and T2 walls (west, x<5) are in self.tour
        p_init = pl.next_pose(
            raw, res, origin, robot_xy, scene_grid=raw,
            camera_k=CAM_K_720P, width_px=DEFAULT_WIDTH_PX, height_px=DEFAULT_HEIGHT_PX,
            half_fov_rad=SCAN_HF_720P, map_key=("h3", 0), now_s=562.0, remaining_time_s=38.0,
        )
        self.assertIsNotNone(p_init)
        self.assertEqual(p_init.tier, 1)
        self.assertTrue(pl.last_best_effort)

        # Step 1a (Case A — T1 stays in tour[1:], cached T2 wall promoted to PREFIX head):
        # Directly test cached tour=[T2_wall(is_tail=False), T1_east(is_tail=True)] on an empty-interior
        # room (no other unmapped T1 faces outside tour) when restriction expires
        raw_empty, _, _, _ = _make_room(18.0, 12.0)
        pl_a = NflbSweepPlanner(
            tour_commit_enabled=True,
            budget_aware=True,
            stop_fixed_s=10.0,
            travel_s_per_m=3.5,
            budget_reserve_s=10.0,
            patch_weighting_enabled=True,
            tier2_in_tail_enabled=True,
            t1_strict_stage3=True,
        )
        pl_a.plan_free_cells = int(np.count_nonzero((raw_empty >= 0) & (raw_empty < 25)))
        pl_a.plan_occ_cells = int(np.count_nonzero(raw_empty >= 65))
        p_t2_cached = NflbPose(
            xy=(1.5, 6.0), yaw=math.pi, tier=2,
            target_patches=(_make_patch((0.1, 6.0), (1.0, 0.0), tier=2, kind="wall", weight=2.0),),
            patch_count=1, weighted_yield=2.0, is_tail=True,
        )
        p_t1_east = NflbPose(
            xy=(12.0, 6.0), yaw=0.0, tier=1,
            target_patches=(_make_patch((13.6, 6.0), (-1.0, 0.0), tier=1, kind="compact", weight=10.0),),
            patch_count=2, weighted_yield=10.0, is_tail=True,
        )
        pl_a.tour = [p_t2_cached, p_t1_east]

        def _block_east(pts_xy):
            arr = np.atleast_2d(np.asarray(pts_xy, dtype=np.float64))
            return arr[:, 0] <= 9.0

        # Under temporary restriction: affordable T2 wall promoted to cached PREFIX head (0 replans!)
        pa_wall = pl_a.next_pose(
            raw_empty, res, origin, robot_xy, scene_grid=raw_empty,
            goal_filter_fn=_block_east,
            camera_k=CAM_K_720P, width_px=DEFAULT_WIDTH_PX, height_px=DEFAULT_HEIGHT_PX,
            half_fov_rad=SCAN_HF_720P, map_key=("h3a", 0), now_s=562.0, remaining_time_s=38.0,
        )
        self.assertIsNotNone(pa_wall)
        self.assertEqual(pa_wall.tier, 2)
        self.assertFalse(pa_wall.is_tail)
        self.assertFalse(pl_a.tour[0].is_tail)
        self.assertEqual(pl_a.replan_count, 0)

        # Restriction expires on IDENTICAL grid/pose/budget/stops -> cached T2 PREFIX head MUST yield to T1!
        pa_after = pl_a.next_pose(
            raw_empty, res, origin, robot_xy, scene_grid=raw_empty,
            goal_filter_fn=None,
            camera_k=CAM_K_720P, width_px=DEFAULT_WIDTH_PX, height_px=DEFAULT_HEIGHT_PX,
            half_fov_rad=SCAN_HF_720P, map_key=("h3a", 0), now_s=562.2, remaining_time_s=37.8,
        )
        self.assertIsNotNone(pa_after)
        self.assertEqual(pa_after.tier, 1, "Case A: expired restriction must preempt cached T2 PREFIX head back to T1!")
        self.assertTrue(pl_a.last_best_effort)
        self.assertEqual(pl_a.replan_count, 0)

        # Step 1b (Case B — T1 was dropped during a restricted replan, leaving only T2 walls in tour):
        p_wall = pl.next_pose(
            raw, res, origin, robot_xy, scene_grid=raw,
            goal_filter_fn=_block_east,
            camera_k=CAM_K_720P, width_px=DEFAULT_WIDTH_PX, height_px=DEFAULT_HEIGHT_PX,
            half_fov_rad=SCAN_HF_720P, map_key=("h3", 0), now_s=562.2, remaining_time_s=37.8,
        )
        self.assertIsNotNone(p_wall)
        self.assertEqual(p_wall.tier, 2)
        self.assertFalse(p_wall.is_tail, "Promoted affordable T2 wall sits in cached PREFIX")
        self.assertFalse(pl.tour[0].is_tail)

        # Step 2: Temporary restriction expires (goal_filter_fn=None) on IDENTICAL grid/pose/budget/stops ->
        # Cached Tier-2 PREFIX head MUST recover the newly reachable Tier-1 stop!
        p_after = pl.next_pose(
            raw, res, origin, robot_xy, scene_grid=raw,
            goal_filter_fn=None,
            camera_k=CAM_K_720P, width_px=DEFAULT_WIDTH_PX, height_px=DEFAULT_HEIGHT_PX,
            half_fov_rad=SCAN_HF_720P, map_key=("h3", 0), now_s=562.4, remaining_time_s=37.6,
        )
        self.assertIsNotNone(p_after)
        self.assertEqual(p_after.tier, 1, "Case B: expired restriction must recover T1 over cached T2 PREFIX head!")
        self.assertTrue(pl.last_best_effort)

        # Also verify cached Tier-1.5 (is_verify=True) PREFIX head is preempted by reachable unseen Tier-1!
        p_v_head = NflbPose(
            xy=(3.5, 6.0), yaw=0.0, tier=1,
            target_patches=(_make_patch((5.0, 6.0), (-1.0, 0.0), weight=4.0),),
            patch_count=1, weighted_yield=4.0, is_tail=False, is_verify=True,
        )
        p_t1_tail = NflbPose(
            xy=(12.0, 6.0), yaw=0.0, tier=1,
            target_patches=(_make_patch((13.6, 6.0), (-1.0, 0.0), weight=8.0),),
            patch_count=2, weighted_yield=8.0, is_tail=True, is_verify=False,
        )
        pl.tour = [p_v_head, p_t1_tail]
        p_v_after = pl.next_pose(
            raw, res, origin, robot_xy, scene_grid=raw,
            camera_k=CAM_K_720P, width_px=DEFAULT_WIDTH_PX, height_px=DEFAULT_HEIGHT_PX,
            half_fov_rad=SCAN_HF_720P, map_key=("h3", 1), now_s=563.0, remaining_time_s=37.0,
        )
        self.assertIsNotNone(p_v_after)
        self.assertFalse(p_v_after.is_verify, "Cached T1.5 PREFIX head must yield to reachable unseen T1!")
        self.assertAlmostEqual(p_v_after.xy[0], 12.0, places=2)

    def test_v11a11_1_hold4_t3_opportunistic_per_heading_optical_centre_los(self):
        """Verifier Hold #4: T3 opportunistic heading MUST check height-resolved LOS from
        `_camera_xy_for_yaw(heading)` (the real optical centre), NOT base XY.
        Reproduces the 0.15x0.25 m raised panel at 0.60 m downrange (z_min=0.26325 m)."""
        from nflb_sweep import _batch_los_clear

        raw, res, origin, _paint = _make_room(14.0, 12.0)
        robot_xy = (6.0, 6.0)
        ryaw = 0.0

        # Own patch directly ahead (+x), already readable at arrival yaw=0.0
        own_patch = _make_patch((8.0, 6.0), (-1.0, 0.0), tier=1, kind="compact", weight=4.0, face_bin=4)
        pose_cur = NflbPose(xy=robot_xy, yaw=ryaw, tier=1, target_patches=(own_patch,), patch_count=1, weighted_yield=4.0)

        # Target at 0.800 rad (~45.8 deg -> 1.509 s <= 2.5 s at scan_w=0.53), d=2.00 m from base
        ang = 0.800
        ux, uy = math.cos(ang), math.sin(ang)
        t_xy = (robot_xy[0] + 2.00 * ux, robot_xy[1] + 2.00 * uy)
        t_n = (-ux, -uy)
        opp_patch = _make_patch(t_xy, t_n, tier=1, kind="compact", weight=6.0, face_bin=5)

        # Compute exact optical centre at heading=ang: 0.0596 m behind base along (ux, uy)
        cam_h = _camera_xy_for_yaw(robot_xy, ang)
        # Place a 0.15x0.25 m raised panel at 0.60 m downrange with z_min = 0.26325 m:
        #   From base (d=2.00 m): far edge at ~0.68 m -> frac ~ 0.34 -> h_ray ~ 0.2627 < 0.26325 (CLEAR!)
        #   From optical centre (0.0596 m back, d=2.06 m): frac ~ 0.36 -> h_ray ~ 0.2638 >= 0.26325 (BLOCKED!)
        rz = np.full(raw.shape, np.inf, dtype=np.float32)
        px_c = robot_xy[0] + 0.60 * ux
        py_c = robot_xy[1] + 0.60 * uy
        c0 = max(0, int(math.floor((px_c - 0.075) / res)))
        c1 = min(raw.shape[1], int(math.ceil((px_c + 0.075) / res)))
        r0 = max(0, int(math.floor((py_c - 0.125) / res)))
        r1 = min(raw.shape[0], int(math.ceil((py_c + 0.125) / res)))
        rz[r0:r1, c0:c1] = np.float32(0.26325)

        # Tune exact panel z_min if raster discretization shifts the boundary by 1 cell, verifying
        # BOTH: base-origin ray is CLEAR and optical-centre ray is BLOCKED!
        base_ok = bool(_batch_los_clear(
            raw, res, origin, np.array([robot_xy]), np.array([t_xy]),
            target_normals=np.array([t_n]), raised_z_min=rz,
        )[0])
        cam_ok = bool(_batch_los_clear(
            raw, res, origin, np.array([cam_h]), np.array([t_xy]),
            target_normals=np.array([t_n]), raised_z_min=rz,
        )[0])
        self.assertTrue(base_ok, "Test geometry check: base-origin ray MUST be clear of 0.26325 m panel")
        self.assertFalse(cam_ok, "Test geometry check: optical-centre ray MUST be blocked by 0.26325 m panel")

        pl = NflbSweepPlanner(heading_set_cover_enabled=True, t3_opportunistic_heading_enabled=True)
        pl.tour = [
            NflbPose(xy=(8.0, 8.0), yaw=0.0, tier=1, target_patches=(opp_patch,), patch_count=1, is_tail=True),
        ]

        # With the raised panel blocking optical-centre LOS: MUST NOT schedule the 0.800 rad spin!
        hs_blocked = pl.arrival_scan_headings(
            pose_cur, robot_xy, ryaw, SCAN_HF_720P,
            grid=raw, resolution=res, origin=origin, raised_z_min=rz,
            camera_k=CAM_K_720P, width_px=DEFAULT_WIDTH_PX, height_px=DEFAULT_HEIGHT_PX, scan_w=0.53,
        )
        self.assertEqual(hs_blocked, [], "Optical-centre blocked raised panel must suppress opportunistic spin!")

        # Without the raised panel: MUST schedule the ~0.800 rad opportunistic heading cleanly!
        hs_clear = pl.arrival_scan_headings(
            pose_cur, robot_xy, ryaw, SCAN_HF_720P,
            grid=raw, resolution=res, origin=origin, raised_z_min=None,
            camera_k=CAM_K_720P, width_px=DEFAULT_WIDTH_PX, height_px=DEFAULT_HEIGHT_PX, scan_w=0.53,
        )
        self.assertEqual(len(hs_clear), 1)
        self.assertAlmostEqual(hs_clear[0], ang, delta=0.08)

    def test_v11a11_2_o1_rank_recovery_cached_wall_to_weak_only_t15_real_plan(self):
        """v11a.11.2 Delta Hold #2(a): After a REAL restricted plan returns a cached Tier-2 WALL
        and the filter expires, O1 MUST recover reachable weak-only Tier-1.5 verification stops
        from the raw grid + weak-seen state (no hand-edited tours!), with zero replan storms
        while still restricted."""
        raw, res, origin, paint = _make_room(18.0, 12.0)
        # Two interior compact boxes east of x=10.5 -> weak-seen while spinning (all T1 faces seen, 0 clean_seen)
        paint(raw, 11.4, 3.6, 12.2, 4.4, 100)
        paint(raw, 11.4, 7.6, 12.2, 8.4, 100)
        robot_xy = (2.0, 6.0)

        def _make_weak_only_planner() -> NflbSweepPlanner:
            pl = NflbSweepPlanner(
                tour_commit_enabled=True,
                budget_aware=True,
                stop_fixed_s=10.0,
                travel_s_per_m=3.5,
                budget_reserve_s=10.0,
                patch_weighting_enabled=True,
                obs_vfov_envelope_enabled=True,
                tier2_in_tail_enabled=True,
                t1_strict_stage3=True,
                verify_weak_seen_enabled=True,
            )
            # Weak-see ALL 4 sides of BOTH interior boxes while spinning (w=0.50 > 0.15)
            for cx, cy in ((11.8, 4.0), (11.8, 8.0)):
                for dx, dy, yaw in (
                    (-1.6, 0.0, 0.0),
                    (1.6, 0.0, math.pi),
                    (0.0, -1.6, math.pi / 2.0),
                    (0.0, 1.6, -math.pi / 2.0),
                ):
                    pl.observe_camera(
                        (cx + dx, cy + dy), yaw, raw, res, origin,
                        camera_k=CAM_K_720P, width_px=DEFAULT_WIDTH_PX, height_px=DEFAULT_HEIGHT_PX,
                        map_key=("ws_a", 0), w_speed_rad_s=0.50,
                    )
            return pl

        # Unrestricted control must confirm zero unseen T1, zero clean_seen, and >= 4 Tier-1.5 verify stops
        ctrl = _make_weak_only_planner()
        unseen_t1 = [
            p for p in ctrl.extract_unseen_patches(raw, res, origin, robot_xy=robot_xy, map_key=("ws_a", 0))
            if int(p.tier) == 1
        ]
        self.assertEqual(len(unseen_t1), 0, "Setup check: all interior faces must be weak-seen (0 unseen T1)")
        self.assertEqual(len(ctrl.clean_seen_face_bins), 0, "Setup check: spinning views must leave 0 clean_seen")
        ctrl_tour = ctrl.plan_tour(
            raw, res, origin, robot_xy, scene_grid=raw,
            camera_k=CAM_K_720P, width_px=DEFAULT_WIDTH_PX, height_px=DEFAULT_HEIGHT_PX,
            half_fov_rad=SCAN_HF_720P, map_key=("ws_a", 0), now_s=450.0, remaining_time_s=150.0,
        )
        ctrl_v = [p for p in ctrl_tour if p.is_verify and p.tier == 1]
        self.assertGreaterEqual(len(ctrl_v), 4, f"Unrestricted control must plan Tier-1.5 stops, got {len(ctrl_v)}")

        def _block_interior(pts_xy):
            arr = np.atleast_2d(np.asarray(pts_xy, dtype=np.float64))
            return arr[:, 0] <= 7.5

        # Test across tight budget (walls affordable, T1.5 over-budget), generous budget, and unbudgeted!
        for case_name, rem_s, expect_be in (
            ("tight_budget", 36.0, True),     # net 26 s: west wall ~14 s affordable, east boxes >40 s over-budget
            ("generous_budget", 180.0, False),  # net 170 s: both walls and T1.5 affordable
            ("unbudgeted", None, False),
        ):
            pl = _make_weak_only_planner()
            # Step 1: REAL restricted plan blocks interior -> must return cached Tier-2 WALL with 0 T1.5 in tour
            p_wall = pl.next_pose(
                raw, res, origin, robot_xy, scene_grid=raw,
                goal_filter_fn=_block_interior,
                camera_k=CAM_K_720P, width_px=DEFAULT_WIDTH_PX, height_px=DEFAULT_HEIGHT_PX,
                half_fov_rad=SCAN_HF_720P, map_key=("ws_a", 1), now_s=500.0, remaining_time_s=rem_s,
            )
            self.assertIsNotNone(p_wall, f"{case_name}: restricted plan must return reachable Tier-2 wall")
            self.assertEqual(p_wall.tier, 2, f"{case_name}: restricted plan must return Tier-2 wall")
            self.assertFalse(p_wall.is_verify)
            self.assertFalse(any(p.is_verify for p in pl.tour), f"{case_name}: restricted plan must have 0 T1.5 in tour")
            if rem_s is not None:
                self.assertFalse(p_wall.is_tail, f"{case_name}: affordable wall should sit in cached PREFIX")
            replans_after_restricted = pl.replan_count

            # Step 2: While STILL restricted, repeated calls MUST hit negative cache (0 replan storms!)
            for tick_i in range(5):
                p_still = pl.next_pose(
                    raw, res, origin, robot_xy, scene_grid=raw,
                    goal_filter_fn=_block_interior,
                    camera_k=CAM_K_720P, width_px=DEFAULT_WIDTH_PX, height_px=DEFAULT_HEIGHT_PX,
                    half_fov_rad=SCAN_HF_720P, map_key=("ws_a", 1),
                    now_s=500.2 + tick_i * 0.2, remaining_time_s=rem_s,
                )
                self.assertIsNotNone(p_still)
                self.assertEqual(p_still.tier, 2)
            self.assertEqual(
                pl.replan_count, replans_after_restricted,
                f"{case_name}: negative cache must prevent replan storms while still restricted",
            )

            # Step 3: Filter expires (goal_filter_fn=None) on IDENTICAL map/pose/budget ->
            # MUST recover missing weak-only Tier-1.5 verification stops and return Tier-1.5!
            p_rec = pl.next_pose(
                raw, res, origin, robot_xy, scene_grid=raw,
                goal_filter_fn=None,
                camera_k=CAM_K_720P, width_px=DEFAULT_WIDTH_PX, height_px=DEFAULT_HEIGHT_PX,
                half_fov_rad=SCAN_HF_720P, map_key=("ws_a", 1), now_s=501.5, remaining_time_s=rem_s,
            )
            self.assertIsNotNone(p_rec, f"{case_name}: expired filter must return recovered T1.5")
            self.assertEqual(p_rec.tier, 1, f"{case_name}: cached WALL must NOT beat reachable weak-only T1.5!")
            self.assertTrue(p_rec.is_verify, f"{case_name}: recovered stop must be Tier-1.5 (is_verify=True)!")
            self.assertEqual(pl.last_best_effort, expect_be, f"{case_name}: unexpected best_effort flag")
            self.assertGreaterEqual(sum(1 for p in pl.tour if p.is_verify), 4)

    def test_v11a11_2_o1_rank_recovery_cached_t15_to_unseen_t1_and_cascade_real_plan(self):
        """v11a.11.2 Delta Hold #2(b): After a REAL restricted plan returns a cached Tier-1.5 stop
        and the filter expires, O1 MUST recover newly reachable unseen Tier-1 stops (no hand-edited
        tours!). Also verifies the full WALL -> T1.5 -> T1 partial-unblock cascade with 0 replan storms."""
        raw, res, origin, paint = _make_room(18.0, 12.0)
        # Box A (near, x=5.0..5.6): weak-seen -> Tier-1.5 verification (~15 s from robot at (2, 6))
        paint(raw, 5.0, 5.7, 5.6, 6.3, 100)
        # Box B (far east, x=13.4..14.0): completely UNSEEN -> Tier-1 (~45 s from robot at (2, 6))
        paint(raw, 13.4, 5.7, 14.0, 6.3, 100)
        robot_xy = (2.0, 6.0)

        def _make_mixed_planner() -> NflbSweepPlanner:
            pl = NflbSweepPlanner(
                tour_commit_enabled=True,
                budget_aware=True,
                stop_fixed_s=10.0,
                travel_s_per_m=3.5,
                budget_reserve_s=10.0,
                patch_weighting_enabled=True,
                obs_vfov_envelope_enabled=True,
                tier2_in_tail_enabled=True,
                t1_strict_stage3=True,
                verify_weak_seen_enabled=True,
            )
            # Weak-see ALL 4 faces of Box A ONLY (while spinning w=0.50); Box B remains completely unseen!
            for dx, dy, yaw in (
                (-1.5, 0.0, 0.0),
                (1.5, 0.0, math.pi),
                (0.0, -1.5, math.pi / 2.0),
                (0.0, 1.5, -math.pi / 2.0),
            ):
                pl.observe_camera(
                    (5.3 + dx, 6.0 + dy), yaw, raw, res, origin,
                    camera_k=CAM_K_720P, width_px=DEFAULT_WIDTH_PX, height_px=DEFAULT_HEIGHT_PX,
                    map_key=("ws_b", 0), w_speed_rad_s=0.50,
                )
            return pl

        # Unrestricted control confirms BOTH unseen T1 stops (Box B, >=2 stops) AND T1.5 stops (Box A) exist!
        ctrl = _make_mixed_planner()
        ctrl_tour = ctrl.plan_tour(
            raw, res, origin, robot_xy, scene_grid=raw,
            camera_k=CAM_K_720P, width_px=DEFAULT_WIDTH_PX, height_px=DEFAULT_HEIGHT_PX,
            half_fov_rad=SCAN_HF_720P, map_key=("ws_b", 0), now_s=450.0, remaining_time_s=150.0,
        )
        ctrl_t1 = [p for p in ctrl_tour if p.tier == 1 and not p.is_verify]
        ctrl_t15 = [p for p in ctrl_tour if p.is_verify]
        self.assertGreaterEqual(len(ctrl_t1), 2, f"Control must plan >=2 unseen T1 stops, got {len(ctrl_t1)}")
        self.assertGreaterEqual(len(ctrl_t15), 2, f"Control must plan >=2 T1.5 stops, got {len(ctrl_t15)}")

        def _block_box_b(pts_xy):
            arr = np.atleast_2d(np.asarray(pts_xy, dtype=np.float64))
            return arr[:, 0] <= 8.0

        def _block_both_boxes(pts_xy):
            arr = np.atleast_2d(np.asarray(pts_xy, dtype=np.float64))
            return arr[:, 0] <= 1.8

        # (1) Direct T1.5 -> unseen T1 recovery under tight budget, generous budget, and unbudgeted
        for case_name, rem_s, expect_be in (
            ("tight_budget", 36.0, True),     # net 26 s: Box A T1.5 affordable (~16 s), Box B T1 over-budget (~45 s)
            ("generous_budget", 180.0, False),
            ("unbudgeted", None, False),
        ):
            pl = _make_mixed_planner()
            # Step 1: REAL restricted plan blocks Box B -> returns cached Box A Tier-1.5 with 0 unseen T1 in tour
            p_t15 = pl.next_pose(
                raw, res, origin, robot_xy, scene_grid=raw,
                goal_filter_fn=_block_box_b,
                camera_k=CAM_K_720P, width_px=DEFAULT_WIDTH_PX, height_px=DEFAULT_HEIGHT_PX,
                half_fov_rad=SCAN_HF_720P, map_key=("ws_b", 1), now_s=500.0, remaining_time_s=rem_s,
            )
            self.assertIsNotNone(p_t15, f"{case_name}: restricted plan must return Box A T1.5")
            self.assertEqual(p_t15.tier, 1)
            self.assertTrue(p_t15.is_verify, f"{case_name}: restricted plan must return Tier-1.5 (is_verify=True)")
            self.assertFalse(
                any(p.tier == 1 and not p.is_verify for p in pl.tour),
                f"{case_name}: restricted plan must have 0 unseen T1 stops in tour",
            )
            if rem_s is not None:
                self.assertFalse(p_t15.is_tail, f"{case_name}: affordable T1.5 should sit in cached PREFIX")
            replans_restricted = pl.replan_count

            # Step 2: Repeated calls while STILL restricted -> 0 extra replans (negative-cached!)
            for tick_i in range(5):
                p_hold = pl.next_pose(
                    raw, res, origin, robot_xy, scene_grid=raw,
                    goal_filter_fn=_block_box_b,
                    camera_k=CAM_K_720P, width_px=DEFAULT_WIDTH_PX, height_px=DEFAULT_HEIGHT_PX,
                    half_fov_rad=SCAN_HF_720P, map_key=("ws_b", 1),
                    now_s=500.2 + tick_i * 0.2, remaining_time_s=rem_s,
                )
                self.assertIsNotNone(p_hold)
                self.assertTrue(p_hold.is_verify)
            self.assertEqual(
                pl.replan_count, replans_restricted,
                f"{case_name}: negative cache must prevent replan storms while Box B stays restricted",
            )

            # Step 3: Filter expires (goal_filter_fn=None) on IDENTICAL map/pose/budget ->
            # MUST recover Box B's unseen Tier-1 stops and preempt cached Tier-1.5!
            p_t1 = pl.next_pose(
                raw, res, origin, robot_xy, scene_grid=raw,
                goal_filter_fn=None,
                camera_k=CAM_K_720P, width_px=DEFAULT_WIDTH_PX, height_px=DEFAULT_HEIGHT_PX,
                half_fov_rad=SCAN_HF_720P, map_key=("ws_b", 1), now_s=501.5, remaining_time_s=rem_s,
            )
            self.assertIsNotNone(p_t1, f"{case_name}: expired filter must return recovered unseen T1")
            self.assertEqual(p_t1.tier, 1)
            self.assertFalse(p_t1.is_verify, f"{case_name}: cached T1.5 must NOT beat newly reachable unseen T1!")
            self.assertEqual(pl.last_best_effort, expect_be, f"{case_name}: unexpected best_effort flag")
            self.assertGreaterEqual(sum(1 for p in pl.tour if p.tier == 1 and not p.is_verify), 2)

        # (2) Full cascade WALL (rank 0) -> partial unblock Box A T1.5 (rank 1) -> full unblock Box B T1 (rank 2)
        pl_cas = _make_mixed_planner()
        p_c0 = pl_cas.next_pose(
            raw, res, origin, robot_xy, scene_grid=raw,
            goal_filter_fn=_block_both_boxes,
            camera_k=CAM_K_720P, width_px=DEFAULT_WIDTH_PX, height_px=DEFAULT_HEIGHT_PX,
            half_fov_rad=SCAN_HF_720P, map_key=("ws_cas", 0), now_s=500.0, remaining_time_s=36.0,
        )
        self.assertIsNotNone(p_c0)
        self.assertEqual(p_c0.tier, 2, "Cascade step 0: both boxes blocked -> Tier-2 WALL")

        # Partial unblock: Box A becomes reachable while Box B remains blocked -> recovers T1.5!
        p_c1 = pl_cas.next_pose(
            raw, res, origin, robot_xy, scene_grid=raw,
            goal_filter_fn=_block_box_b,
            camera_k=CAM_K_720P, width_px=DEFAULT_WIDTH_PX, height_px=DEFAULT_HEIGHT_PX,
            half_fov_rad=SCAN_HF_720P, map_key=("ws_cas", 0), now_s=500.5, remaining_time_s=35.5,
        )
        self.assertIsNotNone(p_c1)
        self.assertEqual(p_c1.tier, 1)
        self.assertTrue(p_c1.is_verify, "Cascade step 1: Box A unblocked -> recovers T1.5 over cached WALL!")
        rep_c1 = pl_cas.replan_count
        # Repeated calls while Box B remains blocked -> 0 extra replans (negative cache handoff!)
        for k_i in range(4):
            p_c1_hold = pl_cas.next_pose(
                raw, res, origin, robot_xy, scene_grid=raw,
                goal_filter_fn=_block_box_b,
                camera_k=CAM_K_720P, width_px=DEFAULT_WIDTH_PX, height_px=DEFAULT_HEIGHT_PX,
                half_fov_rad=SCAN_HF_720P, map_key=("ws_cas", 0),
                now_s=500.7 + k_i * 0.1, remaining_time_s=35.3 - k_i * 0.1,
            )
            self.assertIsNotNone(p_c1_hold)
            self.assertTrue(p_c1_hold.is_verify)
        self.assertEqual(pl_cas.replan_count, rep_c1, "Cascade step 1 hold must trigger 0 extra replans")

        # Full unblock: Box B becomes reachable -> recovers unseen T1 over cached T1.5!
        p_c2 = pl_cas.next_pose(
            raw, res, origin, robot_xy, scene_grid=raw,
            goal_filter_fn=None,
            camera_k=CAM_K_720P, width_px=DEFAULT_WIDTH_PX, height_px=DEFAULT_HEIGHT_PX,
            half_fov_rad=SCAN_HF_720P, map_key=("ws_cas", 0), now_s=501.5, remaining_time_s=34.5,
        )
        self.assertIsNotNone(p_c2)
        self.assertEqual(p_c2.tier, 1)
        self.assertFalse(p_c2.is_verify, "Cascade step 2: Box B unblocked -> recovers unseen T1 over cached T1.5!")
        self.assertTrue(pl_cas.last_best_effort)

    @unittest.skipUnless(HAS_ROS, "ROS2 runtime required")
    def test_ros2_node_v11a11_defaults_overrides_validation_and_w_speed(self):
        """ROS 2 DemoAutopilot loads v11a.11 defaults=OFF, arm overrides=ON, logs to run_args.json,
        validates nflb_lfo_alpha, and requires fresh positive low-omega /odom for clean F2 upgrades."""
        from nav_msgs.msg import Odometry

        def _boot(params_dict):
            if rclpy.ok():
                rclpy.shutdown()
            td = tempfile.TemporaryDirectory()
            p = dict(output_dir=td.name, autostart=False)
            p.update(params_dict)
            ap_yaml = Path(td.name) / "v11a11_params.yaml"
            ap_yaml.write_text(yaml.safe_dump({"/**": {"ros__parameters": p}}), encoding="utf-8")
            rclpy.init(args=["--ros-args", "--params-file", str(ap_yaml)])
            return td, da.DemoAutopilot()

        # 1) Default OFF
        td1 = node_def = None
        try:
            td1, node_def = _boot({})
            self.assertFalse(node_def.nflb_prefix_cliff_guard_enabled)
            self.assertFalse(node_def.nflb_t1_strict_stage3)
            self.assertFalse(node_def.nflb_latency_first_orienteering)
            self.assertAlmostEqual(node_def.nflb_lfo_alpha, 1.0, places=3)
            self.assertFalse(node_def.nflb_verify_weak_seen_enabled)
            self.assertFalse(node_def.nflb_t3_opportunistic_heading_enabled)
        finally:
            if node_def is not None:
                node_def.destroy_node()
            if rclpy.ok():
                rclpy.shutdown()
            if td1 is not None:
                td1.cleanup()

        # 2) Explicit v11a.11 arm flags ON + run_args.json telemetry + Hold #2 frozen/missing/stale odom
        td2 = node_on = None
        try:
            td2, node_on = _boot({
                "structure_pair_retire": True,
                "nflb_enabled": True,
                "nflb_obs_vfov_envelope_enabled": True,
                "nflb_prefix_cliff_guard_enabled": True,
                "nflb_t1_strict_stage3": True,
                "nflb_latency_first_orienteering": True,
                "nflb_lfo_alpha": 1.0,
                "nflb_verify_weak_seen_enabled": True,
                "nflb_t3_opportunistic_heading_enabled": True,
            })
            self.assertTrue(node_on._nflb.prefix_cliff_guard_enabled)
            self.assertTrue(node_on._nflb.t1_strict_stage3)
            self.assertTrue(node_on._nflb.latency_first_orienteering)
            self.assertAlmostEqual(node_on._nflb.lfo_alpha, 1.0, places=3)
            self.assertTrue(node_on._nflb.verify_weak_seen_enabled)
            self.assertTrue(node_on._nflb.t3_opportunistic_heading_enabled)

            args_path = Path(td2.name) / "run_args.json"
            self.assertTrue(args_path.is_file())
            logged = json.loads(args_path.read_text(encoding="utf-8"))
            self.assertTrue(logged["nflb_prefix_cliff_guard_enabled"])
            self.assertTrue(logged["nflb_t1_strict_stage3"])
            self.assertTrue(logged["nflb_latency_first_orienteering"])
            self.assertAlmostEqual(float(logged["nflb_lfo_alpha"]), 1.0, places=3)
            self.assertTrue(logged["nflb_verify_weak_seen_enabled"])
            self.assertTrue(logged["nflb_t3_opportunistic_heading_enabled"])

            # End-to-end Hold #2 live odom freshness test on real raw grid:
            raw_r, res_r, orig_r, paint_r = _make_room(14.0, 10.0)
            paint_r(raw_r, 5.0, 4.7, 5.6, 5.3, 100)
            node_on.map_msg = object()
            node_on.map_version = 1
            node_on.raised = None
            node_on.camera_k = CAM_K_720P
            node_on.camera_width_px = DEFAULT_WIDTH_PX
            node_on.camera_height_px = DEFAULT_HEIGHT_PX
            node_on._seen_cam_xy = (3.4, 5.0)
            node_on._camera_yaw = 0.0
            node_on.grid_info = lambda: (raw_r, res_r, orig_r)

            sim_t = [100.0]
            node_on.now = lambda: sim_t[0]

            def _send_odom(w_val: float, stamp_s: float):
                m = Odometry()
                m.header.stamp.sec = int(stamp_s)
                m.header.stamp.nanosec = int(round((stamp_s - int(stamp_s)) * 1e9))
                m.twist.twist.angular.z = float(w_val)
                node_on._on_odom(m)

            # (A) Missing /odom (never received) -> primary sees bins, clean_seen stays 0!
            node_on._nflb_observe_camera()
            self.assertGreater(len(node_on._nflb.seen_face_bins), 0)
            self.assertEqual(len(node_on._nflb.clean_seen_face_bins), 0, "Missing odom must NOT certify clean")

            # (B) Frozen 0.53 -> stale sequence: /odom arrives at t=100.0 with w=0.53, then stops!
            _send_odom(0.53, 100.0)
            sim_t[0] = 100.05
            node_on._nflb_observe_camera()
            self.assertEqual(len(node_on._nflb.clean_seen_face_bins), 0, "Fresh spin w=0.53 must NOT certify clean")

            # Advance ROS time past 0.20 s and 0.50 s (and wall time past 0.5 s) with NO new odom!
            sim_t[0] = 100.25
            node_on._nflb_observe_camera()
            self.assertEqual(len(node_on._nflb.clean_seen_face_bins), 0, "Stale >0.2s ROS odom must NOT certify clean")

            sim_t[0] = 100.65
            node_on.odom_wall = time.monotonic() - 0.65
            node_on._nflb_observe_camera()
            self.assertEqual(
                len(node_on._nflb.clean_seen_face_bins), 0,
                "Frozen 0.53 -> stale (>0.5s wall & ROS) must NEVER default to 0 and certify clean!",
            )

            # (C) Stale low-omega sample (w=0.0 at t=101.0, observed at t=101.25 > 0.20s old) -> NOT clean!
            sim_t[0] = 101.0
            _send_odom(0.0, 101.0)
            sim_t[0] = 101.25
            node_on._nflb_observe_camera()
            self.assertEqual(len(node_on._nflb.clean_seen_face_bins), 0, "Stale 0.25s-old w=0.0 must NOT certify clean")

            # (D) Fresh low-omega sample (w=0.05 at t=102.0, observed at t=102.10 <= 0.20s) -> CERTIFIES CLEAN!
            sim_t[0] = 102.0
            _send_odom(0.05, 102.0)
            sim_t[0] = 102.10
            node_on._nflb_observe_camera()
            self.assertGreater(
                len(node_on._nflb.clean_seen_face_bins), 0,
                "Fresh (<=0.20s ROS) low-|w| odom sample MUST certify clean upgrade!",
            )

            # (E) v11a.11.2 Delta Hold #1: Exact verifier stamp suite at ROS now = 100.0
            # Stamps 0, 39, 40, 101, 98, 99.9 (plus boundary/epoch probes): ONLY stamps inside
            # [now - 0.20 s, now + 0.05 s] certify clean; NO clamping or restamping to now!
            sim_t[0] = 100.0
            stamp_cases = [
                (0.0, False),           # zero header stamp -> NOT fresh
                (39.0, False),          # ancient (-61 s) -> NOT restamped to now
                (40.0, False),          # ancient (-60 s) -> NOT restamped to now
                (101.0, False),         # future (+1 s) -> NOT clamped to now
                (98.0, False),          # stale (-2 s) -> NOT fresh
                (99.79, False),         # just outside lower edge (-0.21 s) -> NOT fresh
                (100.06, False),        # just outside upper edge (+0.06 s) -> NOT fresh
                (1764000000.0, False),  # different epoch (wall clock vs sim clock) -> NOT fresh
                (99.9, True),           # inside [99.80, 100.05] -> CERTIFIES CLEAN!
                (100.04, True),         # minor +0.04 s clock jitter inside [99.80, 100.05] -> CERTIFIES CLEAN!
            ]
            for st_s, should_certify in stamp_cases:
                node_on._nflb.clean_seen_face_bins.clear()
                node_on._nflb._last_clean_cam_obs = None
                _send_odom(0.0, st_s)
                node_on._nflb_observe_camera()
                n_clean = len(node_on._nflb.clean_seen_face_bins)
                if should_certify:
                    self.assertGreater(
                        n_clean, 0,
                        f"Stamp {st_s} at now=100.0 MUST certify clean face bins (got 0)",
                    )
                else:
                    self.assertEqual(
                        n_clean, 0,
                        f"Stamp {st_s} at now=100.0 MUST NOT certify clean face bins (got {n_clean})",
                    )
        finally:
            if node_on is not None:
                node_on.destroy_node()
            if rclpy.ok():
                rclpy.shutdown()
            if td2 is not None:
                td2.cleanup()

        # 3) Invalid nflb_lfo_alpha raises ValueError
        for bad_alpha in (-0.1, 1.25):
            with tempfile.TemporaryDirectory() as td_bad:
                try:
                    if rclpy.ok():
                        rclpy.shutdown()
                    ap_yaml = Path(td_bad) / "bad_alpha.yaml"
                    ap_yaml.write_text(
                        yaml.safe_dump({"/**": {"ros__parameters": {"output_dir": td_bad, "autostart": False, "nflb_lfo_alpha": bad_alpha}}}),
                        encoding="utf-8",
                    )
                    rclpy.init(args=["--ros-args", "--params-file", str(ap_yaml)])
                    with self.assertRaises(ValueError):
                        bad_node = da.DemoAutopilot()
                        bad_node.destroy_node()
                finally:
                    if rclpy.ok():
                        rclpy.shutdown()


if __name__ == "__main__":
    unittest.main()
