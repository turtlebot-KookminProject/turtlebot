"""Unit tests for drop-in Hub Set-Cover & Minimal-Arc Sweep module (hub_sweep.py)."""
import math
import time
import unittest

import numpy as np

from hub_sweep import (
    compute_minimal_arc,
    minimal_arc_scan,
    order_hubs_ml_tsp,
    protrusion_obstacle_mask,
    select_hubs_set_cover,
    wrap_angle,
)


class _FakeVisibilityPlanner:
    """Minimal VisibilityPlanner duck-type exposing surfaces(), novel_mask(), cell_size."""

    def __init__(self, cell_size: float = 0.15, max_range: float = 3.2):
        self.cell_size = cell_size
        self.max_range = max_range
        self.seen: set[tuple[int, int]] = set()

    def surfaces(self, grid, resolution, origin, xy):
        # Cast 72 rays around xy and return occupied wall hits within max_range
        ox, oy = float(origin[0]), float(origin[1])
        h, w = grid.shape
        angles_all = np.linspace(-math.pi, math.pi, 72, endpoint=False)
        steps = np.arange(0.25, self.max_range, resolution * 0.8)
        hit_ang = []
        hit_pts = []
        for a in angles_all:
            ca, sa = math.cos(a), math.sin(a)
            for d in steps:
                px = float(xy[0]) + d * ca
                py = float(xy[1]) + d * sa
                c = int(math.floor((px - ox) / resolution))
                r = int(math.floor((py - oy) / resolution))
                if not (0 <= r < h and 0 <= c < w):
                    break
                val = grid[r, c]
                if val < 0:
                    break
                if val >= 65:
                    hit_ang.append(a)
                    hit_pts.append((px, py))
                    break
        if not hit_pts:
            return np.empty(0, dtype=np.float64), np.empty((0, 2), dtype=np.float64)
        return np.asarray(hit_ang, dtype=np.float64), np.asarray(hit_pts, dtype=np.float64)

    def novel_mask(self, points):
        if not len(points):
            return np.zeros(0, dtype=bool)
        keys = np.floor(np.asarray(points, dtype=np.float64)[:, :2] / self.cell_size).astype(int)
        return np.array([(int(kx), int(ky)) not in self.seen for kx, ky in keys], dtype=bool)


def _make_two_room_grid(res: float = 0.05):
    """20m x 10m room with a central dividing partition (doorway at y=5) + end-strip alcove."""
    w, h = int(20.0 / res), int(10.0 / res)
    grid = np.zeros((h, w), dtype=np.int8)
    # Outer walls
    grid[0:2, :] = 100
    grid[-2:, :] = 100
    grid[:, 0:2] = 100
    grid[:, -2:] = 100
    # Central partition at x=10m with doorway y in [4.0, 6.0]
    cx = int(10.0 / res)
    grid[:int(4.0 / res), cx:cx + 2] = 100
    grid[int(6.0 / res):, cx:cx + 2] = 100
    # Protruding column at x=5m, y=0..1.2m
    grid[0:int(1.2 / res), int(4.8 / res):int(5.2 / res)] = 100
    # Compact box in the room-end strip at x=18.2m, y=2.0m
    grid[int(1.8 / res):int(2.2 / res), int(18.0 / res):int(18.4 / res)] = 100
    return grid, res, (0.0, 0.0, 0.0)


class HubSweepTests(unittest.TestCase):
    def test_minimal_arc_single_fov_returns_zero_sweep(self):
        # Bearings spanning 30 deg fit inside 56 deg FOV (half_fov=28 deg) -> delta_yaw == 0
        bearings = np.deg2rad([10.0, 20.0, 35.0])
        sy, ey, dy = compute_minimal_arc(bearings, math.radians(28.0), ref_yaw=0.0)
        self.assertAlmostEqual(dy, 0.0, places=6)
        self.assertAlmostEqual(sy, ey, places=6)
        # Every bearing must be within half_fov of sy
        for b in bearings:
            self.assertLessEqual(abs(wrap_angle(b - sy)), math.radians(28.0) + 1e-5)

    def test_minimal_arc_picks_nearest_endpoint_and_wraps_pi(self):
        # Cluster straddling +/-180 deg: [150 deg .. -140 deg] (span = 70 deg)
        bearings = np.deg2rad([150.0, 175.0, -170.0, -140.0])
        hf = math.radians(28.0)
        sy1, ey1, dy1 = compute_minimal_arc(bearings, hf, ref_yaw=math.radians(130.0))
        sy2, ey2, dy2 = compute_minimal_arc(bearings, hf, ref_yaw=math.radians(-120.0))
        # Opposite sweep directions depending on arrival heading
        self.assertGreater(dy1, 0.0)
        self.assertLess(dy2, 0.0)
        self.assertAlmostEqual(abs(dy1), abs(dy2), places=5)
        # Span is 70 deg, effective FOV ~ 51.4 deg -> sweep should be < 25 deg (NOT 360 deg!)
        self.assertLess(abs(dy1), math.radians(28.0))

    def test_minimal_arc_scan_skips_already_framed_bearings(self):
        grid, res, origin = _make_two_room_grid()
        vis = _FakeVisibilityPlanner(max_range=3.5)
        # Robot near north wall facing north (+pi/2): only north wall is within 2.5m
        first, delta, total, n_novel = minimal_arc_scan(
            vis, grid, res, origin, (5.0, 8.2), cur_yaw=math.pi / 2, half_fov_rad=math.radians(30.0),
        )
        self.assertGreater(n_novel, 0)
        # Should need much less than a full 2*pi scan!
        self.assertLess(total, math.pi)
        # If all nearby wall points are marked seen, total turn drops to 0.0!
        _, pts = vis.surfaces(grid, res, origin, (5.0, 8.2))
        for p in pts:
            vis.seen.add((int(math.floor(p[0] / vis.cell_size)), int(math.floor(p[1] / vis.cell_size))))
        f2, d2, t2, n2 = minimal_arc_scan(
            vis, grid, res, origin, (5.0, 8.2), cur_yaw=math.pi / 2, half_fov_rad=math.radians(30.0),
        )
        self.assertEqual(n2, 0)
        self.assertEqual(t2, 0.0)

    def test_submodular_set_cover_kills_micro_hops_and_keeps_end_strip(self):
        grid, res, origin = _make_two_room_grid()
        vis = _FakeVisibilityPlanner(max_range=3.5)
        # Build 12 dense overlapping candidates in the west/center room + 1 disjoint candidate in the far east end-strip!
        cands = []
        for dx in (2.5, 3.3, 4.1, 4.9, 5.7, 6.5, 7.3):
            for dy in (2.5, 7.5):
                xy = np.array([dx, dy], dtype=np.float64)
                cands.append((10.0, xy, math.hypot(dx - 2.0, dy - 5.0), 20))
        # Disjoint room-end strip viewpoint seeing the box at (18.2, 2.0) — given LOWER greedy score!
        end_xy = np.array([16.8, 2.0], dtype=np.float64)
        cands.append((3.0, end_xy, 15.0, 12))

        hb_count = [0]
        t0 = time.perf_counter()
        hubs = select_hubs_set_cover(
            cands, vis, grid, res, origin,
            max_hubs=8, min_marginal_gain=3, min_sep_los_m=2.2,
            ref_xy=(2.0, 5.0), ref_yaw=0.0,
            heartbeat=lambda: hb_count.__setitem__(0, hb_count[0] + 1),
        )
        ms = (time.perf_counter() - t0) * 1000.0
        self.assertGreater(len(hubs), 0)
        self.assertLessEqual(len(hubs), 8)
        self.assertGreater(hb_count[0], 0)
        # CRITICAL: The disjoint room-end strip hub MUST be selected despite its lower raw score!
        self.assertTrue(
            any(math.hypot(h["xy"][0] - 16.8, h["xy"][1] - 2.0) < 0.1 for h in hubs),
            f"Room-end strip hub dropped! Selected: {[h['xy'].tolist() for h in hubs]}",
        )
        # Adjacent overlapping hubs in the same open west room must NOT collapse into <2.0 m micro-hops
        west = [h["xy"] for h in hubs if h["xy"][0] < 9.5]
        for i in range(len(west)):
            for j in range(i + 1, len(west)):
                self.assertGreaterEqual(
                    math.hypot(west[i][0] - west[j][0], west[i][1] - west[j][1]), 2.1 - 1e-6,
                    "Overlapping micro-hop selected in open west room!",
                )

    def test_los_aware_separation_allows_opposite_sides_of_partition(self):
        grid, res, origin = _make_two_room_grid()
        vis = _FakeVisibilityPlanner(max_range=3.2)
        # Two viewpoints 1.4 m apart, separated by the solid central partition at x=10m (y=2.0m)
        left_xy = np.array([9.3, 2.0], dtype=np.float64)
        right_xy = np.array([10.7, 2.0], dtype=np.float64)
        cands = [(10.0, left_xy, 5.0, 15), (9.5, right_xy, 6.0, 15)]
        hubs = select_hubs_set_cover(
            cands, vis, grid, res, origin,
            max_hubs=4, min_marginal_gain=3, min_sep_los_m=2.2, min_sep_wall_m=0.80,
        )
        # Both sides of the partition MUST be kept even though Euclidean distance 1.4m < min_sep_los_m (2.2m)!
        self.assertEqual(len(hubs), 2)

    def test_precomputed_5tuple_avoids_redundant_raycasts_and_returns_4tuple_extra(self):
        grid, res, origin = _make_two_room_grid()
        vis = _FakeVisibilityPlanner(max_range=3.2)
        p1 = np.array([3.0, 2.5], dtype=np.float64)
        a1, s1 = vis.surfaces(grid, res, origin, p1)
        class _GuardPlanner:
            cell_size = 0.15
            def surfaces(self, *a, **kw):
                raise AssertionError("Should not re-call planner.surfaces when 5th tuple item is provided!")
        hubs = select_hubs_set_cover(
            [(10.0, p1, 2.0, len(s1), (a1, s1))],
            _GuardPlanner(), grid, res, origin, max_hubs=4, min_marginal_gain=3,
        )
        self.assertEqual(len(hubs), 1)
        self.assertEqual(len(hubs[0]["extra"]), 4)

    def test_protrusion_mask_detects_column_and_ignores_flat_wall(self):
        grid, res, origin = _make_two_room_grid()
        pm = protrusion_obstacle_mask(grid, res)
        self.assertIsNotNone(pm)
        # Tip of protruding column at x=5.0m, y=1.1m -> MUST be True
        self.assertTrue(bool(pm[int(1.1 / res), int(5.0 / res)]))
        # Midpoint of flat north wall at x=15.0m, y=9.95m -> MUST be False
        self.assertFalse(bool(pm[int(9.95 / res), int(15.0 / res)]))

    def test_ml_tsp_concave_gain_prevents_cross_room_ping_pong_and_inertia_holds(self):
        # Hub 0: nearby wing (2 m, gain=15); Hub 1: nearby wing (4 m, gain=15); Hub 2: far wing (16 m, gain=120!)
        hubs = [
            {"xy": np.array([2.0, 0.0]), "weighted_gain": 15.0, "sweep_delta_yaw": 0.5},
            {"xy": np.array([4.0, 0.0]), "weighted_gain": 15.0, "sweep_delta_yaw": 0.5},
            {"xy": np.array([16.0, 0.0]), "weighted_gain": 120.0, "sweep_delta_yaw": 1.0},
        ]
        s_d = np.array([2.0, 4.0, 16.0])
        p_d = np.array([
            [0.0, 2.0, 14.0],
            [2.0, 0.0, 12.0],
            [14.0, 12.0, 0.0],
        ])
        order = order_hubs_ml_tsp(hubs, (0.0, 0.0), 0.0, s_d, p_d, tsp_alpha=1.25, gain_power=0.45)
        # Must sweep nearby wing [0, 1] cleanly BEFORE traveling 16m to Hub 2!
        self.assertEqual(order, [0, 1, 2])

        # Tour-commitment inertia breaks symmetric near-ties cleanly!
        sym_hubs = [
            {"xy": np.array([5.0, 0.0]), "weighted_gain": 20.0, "sweep_delta_yaw": 0.5},
            {"xy": np.array([-5.0, 0.0]), "weighted_gain": 20.5, "sweep_delta_yaw": 0.5},
        ]
        sym_s = np.array([5.0, 5.0])
        sym_p = np.array([[0.0, 10.0], [10.0, 0.0]])
        order_c = order_hubs_ml_tsp(
            sym_hubs, (0.0, 0.0), math.pi / 2, sym_s, sym_p,
            committed_xys=[(5.0, 0.0)], commit_bonus_s=5.0,
        )
        self.assertEqual(order_c[0], 0)

    def test_filter_enroute_hubs_monotonic_and_detour_bound(self):
        from hub_sweep import filter_enroute_hubs

        robot = (0.0, 0.0)
        frontier = [(16.0, 0.0)]
        hubs = [
            {"xy": np.array([-1.5, 0.5]), "name": "backward"},      # moves away (d_hf=17.5 > 16) -> drop
            {"xy": np.array([8.0, 9.0]), "name": "wide_detour"},    # d_rh+d_hf=24.1 > 1.25*16+1.5=21.5 -> drop
            {"xy": np.array([15.2, 0.2]), "name": "colocated"},     # <1.5m from frontier -> drop
            {"xy": np.array([0.4, 0.0]), "name": "too_little_prog"},# progress 0.4m < 1.0m -> drop
            {"xy": np.array([6.0, 1.5]), "name": "enroute_a"},      # progress 5.9m, detour 16.3 <= 21.5 -> keep
            {"xy": np.array([11.0, -2.0]), "name": "enroute_b"},    # progress 10.6m, detour 16.6 <= 21.5 -> keep
        ]
        kept = filter_enroute_hubs(hubs, robot, frontier, min_progress_m=1.0, max_detour_ratio=1.25)
        self.assertEqual([h["name"] for h in kept], ["enroute_a", "enroute_b"])


if __name__ == "__main__":
    unittest.main()
