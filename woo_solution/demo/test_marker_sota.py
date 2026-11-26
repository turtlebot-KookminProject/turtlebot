"""Unit tests for SOLVEPNP_IPPE_SQUARE, planar depth compensation, Cauchy-IRLS fusion, and MPPI params."""
import math
import unittest

import cv2
import numpy as np

from make_params import NAV2_STACKS, nav_params
from local_views import frontier_goals_outside
from osp_tb4.core import (
    VisibilityPlanner,
    cauchy_irls_point,
    ippe_square_pose,
    project_depth,
    weighted_unit_normal,
)


def _synthetic_marker_obs(center_cam, yaw_deg, size_m, k, w=1280, h=720, depth_noise_std=0.0):
    half = size_m * 0.5
    n = np.array([-math.sin(math.radians(yaw_deg)), 0.0, -math.cos(math.radians(yaw_deg))], dtype=float)
    right = np.cross(np.array([0.0, 1.0, 0.0]), n)
    right /= np.linalg.norm(right)
    up = np.cross(n, right)
    # Corners matching OpenCV TL, TR, BR, BL in image coordinates (Y down, up = -Y)
    pts3d = np.array(
        [
            center_cam - half * right + half * up,
            center_cam + half * right + half * up,
            center_cam + half * right - half * up,
            center_cam - half * right - half * up,
        ],
        dtype=float,
    )
    uv = np.column_stack(
        (
            pts3d[:, 0] * k[0, 0] / pts3d[:, 2] + k[0, 2],
            pts3d[:, 1] * k[1, 1] / pts3d[:, 2] + k[1, 2],
        )
    ).astype(np.float32)
    # Render exact depth map across the quad using ray-plane intersection
    depth = np.zeros((h, w), dtype=np.float32)
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillConvexPoly(mask, np.round(uv).astype(np.int32), 1)
    ys, xs = np.nonzero(mask)
    rays = np.column_stack(((xs - k[0, 2]) / k[0, 0], (ys - k[1, 2]) / k[1, 1], np.ones(len(xs))))
    denom = rays @ n
    z = float(np.dot(center_cam, n)) / denom
    if depth_noise_std > 0:
        rng = np.random.default_rng(42)
        z = z + rng.normal(0.0, depth_noise_std, size=len(z))
    depth[ys, xs] = z.astype(np.float32)
    return uv, depth, n


class MarkerSotaTests(unittest.TestCase):
    def test_ippe_square_and_planar_depth_oblique(self):
        k = np.array([[1018.55, 0.0, 639.6], [0.0, 1018.55, 387.57], [0.0, 0.0, 1.0]], dtype=float)
        center = np.array([0.35, -0.05, 2.20], dtype=float)
        corners, depth, gt_normal = _synthetic_marker_obs(center, yaw_deg=42.0, size_m=0.19, k=k, depth_noise_std=0.004)
        res = ippe_square_pose(corners, 0.19, k, rgb_d_normal=gt_normal, optical_up=np.array([0.0, -1.0, 0.0]))
        self.assertIsNotNone(res)
        ang_err_deg = math.degrees(math.acos(np.clip(float(np.dot(res["normal"], gt_normal)), -1.0, 1.0)))
        self.assertLess(ang_err_deg, 2.0)
        self.assertLess(res["reproj_err_px"], 1.0)

        p_plane = project_depth(corners, depth, k, surface_normal=res["normal"])
        self.assertIsNotNone(p_plane)
        self.assertLess(float(np.linalg.norm(p_plane - center)), 0.015)

        # Ensure legacy call without surface_normal still works cleanly
        p_legacy = project_depth(corners, depth, k)
        self.assertIsNotNone(p_legacy)
        self.assertLess(float(np.linalg.norm(p_legacy - center)), 0.05)

    def test_cauchy_irls_rejects_far_noise_and_gross_outliers(self):
        truth = np.array([4.0, 2.5, 0.50], dtype=float)
        rng = np.random.default_rng(19)
        far_pts = truth + rng.normal(0.0, 0.25, size=(12, 3))
        far_pts[:, 0] += 0.28  # systematic far-range SLAM/depth bias
        outliers = np.array([[4.55, 2.95, 0.52], [3.45, 2.05, 0.48]], dtype=float)
        near_pts = truth + rng.normal(0.0, 0.012, size=(6, 3))

        pts = np.vstack((far_pts, outliers, near_pts))
        ranges = np.r_[np.full(12, 5.2), np.full(2, 4.8), np.full(6, 1.1)]
        errs = np.r_[np.full(12, 2.2), np.full(2, 3.0), np.full(6, 0.35)]

        med_err = float(np.linalg.norm(np.median(pts, axis=0) - truth))
        irls_err = float(np.linalg.norm(cauchy_irls_point(pts, ranges, errs) - truth))
        self.assertLess(irls_err, 0.025)
        self.assertGreater(med_err, 0.10)
        self.assertLess(irls_err, 0.25 * med_err)

    def test_weighted_unit_normal_prefers_near_views(self):
        gt = np.array([math.cos(0.4), math.sin(0.4), 0.0])
        far_noisy = np.tile(np.array([math.cos(0.95), math.sin(0.95), 0.0]), (8, 1))
        near_clean = np.tile(gt, (3, 1))
        normals = np.vstack((far_noisy, near_clean))
        ranges = np.r_[np.full(8, 5.0), np.full(3, 1.1)]
        est = weighted_unit_normal(normals, ranges)
        err_deg = math.degrees(math.acos(np.clip(float(np.dot(est, gt)), -1.0, 1.0)))
        self.assertLess(err_deg, 5.0)

    def test_nav_params_all_five_stacks_schema(self):
        for stack in NAV2_STACKS:
            cfg = nav_params(0.306, 0.50, 0.30, nav2_stack=stack)
            fp = cfg["controller_server"]["ros__parameters"]["FollowPath"]
            gb = cfg["planner_server"]["ros__parameters"]["GridBased"]
            if stack == "smac_mppi":
                self.assertEqual(fp["plugin"], "nav2_mppi_controller::MPPIController")
                self.assertEqual(fp["vx_min"], 0.0)
                self.assertAlmostEqual(fp["vx_max"], 0.306)
                self.assertEqual(fp["motion_model"], "DiffDrive")
                self.assertEqual(gb["plugin"], "nav2_smac_planner::SmacPlanner2D")
            elif stack == "smac_rot_rpp":
                self.assertEqual(fp["plugin"], "nav2_rotation_shim_controller::RotationShimController")
                self.assertEqual(fp["primary_controller"], "nav2_regulated_pure_pursuit_controller::RegulatedPurePursuitController")
                self.assertAlmostEqual(fp["desired_linear_vel"], 0.306)
                self.assertEqual(gb["plugin"], "nav2_smac_planner::SmacPlanner2D")
            elif stack == "theta_rpp":
                self.assertEqual(gb["plugin"], "nav2_theta_star_planner::ThetaStarPlanner")
                self.assertEqual(gb["how_many_corners"], 8)
                self.assertIn("RegulatedPurePursuitController", fp["plugin"])
            elif stack == "smac_rpp":
                self.assertEqual(gb["plugin"], "nav2_smac_planner::SmacPlanner2D")
                self.assertIn("RegulatedPurePursuitController", fp["plugin"])

    def test_visibility_planner_novel_mask_bit_exact_and_fast(self):
        rng = np.random.default_rng(123)
        vis = VisibilityPlanner(cell_size=0.15, max_range=3.0)
        pts_init = rng.uniform(-6.0, 6.0, size=(1200, 2))
        q = rng.uniform(-8.0, 8.0, size=(5000, 2))
        # Empty state
        self.assertTrue(np.all(vis.novel_mask(q)))
        self.assertEqual(len(vis.novel_mask(np.empty((0, 2)))), 0)

        def ref_novel(planner, points):
            keys = np.floor(np.asarray(points) / planner.cell_size).astype(int)
            return np.array([
                not any((x + dx, y + dy) in planner.seen for dx in (-1, 0, 1) for dy in (-1, 0, 1))
                for x, y in keys
            ], dtype=bool)

        vis.observe_points(pts_init)
        np.testing.assert_array_equal(vis.novel_mask(q), ref_novel(vis, q))
        # Mutating seen directly must invalidate cache safely
        vis.seen.add((-70, 55))
        np.testing.assert_array_equal(vis.novel_mask(q), ref_novel(vis, q))
        vis.observe_points(np.array([[-7.5, 7.5], [7.5, -7.5]]))
        np.testing.assert_array_equal(vis.novel_mask(q), ref_novel(vis, q))
        import time
        t0 = time.perf_counter()
        for _ in range(5):
            vis.novel_mask(q)
        dt_ms = (time.perf_counter() - t0) / 5.0 * 1000.0
        self.assertLess(dt_ms, 25.0)
        vis.seen.clear()
        self.assertTrue(np.all(vis.novel_mask(q)))

    def test_frontier_pca_split_wide_bar(self):
        res = 0.05
        origin = (0.0, 0.0, 0.0)
        grid = np.zeros((160, 160), dtype=np.int16)
        grid[110:, :] = -1  # wide ~8 m horizontal frontier bar
        robot = np.array([4.0, 2.0])
        unsplit = frontier_goals_outside([], grid, res, origin, robot, split_span=0.0)
        split = frontier_goals_outside([], grid, res, origin, robot, split_span=2.5)
        self.assertEqual(len(unsplit), 1)
        self.assertGreaterEqual(len(split), 2)

    def test_irls_size_estimate_prefers_near_and_rejects_outlier(self):
        from types import SimpleNamespace
        from autopilot_package.autopilot import Autopilot
        ap = SimpleNamespace(irls_marker_fusion=True)
        track = dict(
            sizes=[0.26, 0.25, 0.25, 0.19, 0.19, 0.34],
            size_ranges=[4.5, 4.2, 4.0, 1.0, 1.1, 3.8],
        )
        est = Autopilot._size_estimate(ap, track)
        self.assertLess(abs(est - 0.19), 0.01)

    def test_visibility_planner_surfaces_cache_matches_reference_and_fast(self):
        import time
        vis = VisibilityPlanner(cell_size=0.15, max_range=2.5)
        grid = np.zeros((180, 200), dtype=np.int16)
        grid[:, :15] = -1
        grid[30:140, 120:124] = 100
        grid[100:104, 30:130] = 100
        origin = (-2.5, -1.7, 0.37)
        res = 0.05
        rng = np.random.default_rng(7)
        pts = np.column_stack((rng.uniform(0.0, 5.5, 400), rng.uniform(0.0, 5.5, 400)))
        angles0 = np.arange(72) * 2 * math.pi / 72
        steps = np.arange(0.20, vis.max_range, res * 0.8)
        dirs = np.column_stack((np.cos(angles0), np.sin(angles0)))
        cs, sn = math.cos(origin[2]), math.sin(origin[2])
        for p in pts[:20]:
            rays = np.asarray(p)[None, None, :] + dirs[:, None, :] * steps[None, :, None]
            delta = rays - np.asarray(origin[:2])
            cols = np.floor((cs * delta[:, :, 0] + sn * delta[:, :, 1]) / res).astype(int)
            rows = np.floor((-sn * delta[:, :, 0] + cs * delta[:, :, 1]) / res).astype(int)
            inside = (rows >= 0) & (rows < grid.shape[0]) & (cols >= 0) & (cols < grid.shape[1])
            vals = np.full(rows.shape, -1, dtype=np.int16)
            vals[inside] = grid[rows[inside], cols[inside]]
            blocked = (vals < 0) | (vals >= 65)
            first = np.argmax(blocked, axis=1)
            hit = blocked.any(axis=1) & (vals[np.arange(len(first)), first] >= 65)
            ref_a, ref_p = angles0[hit], rays[np.arange(len(first)), first][hit]
            got_a, got_p = vis.surfaces(grid, res, origin, p)
            np.testing.assert_allclose(got_a, ref_a, atol=1e-12)
            np.testing.assert_allclose(got_p, ref_p, atol=1e-12)
        t0 = time.perf_counter()
        for p in pts:
            vis.surfaces(grid, res, origin, p)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        self.assertLess(dt_ms, 150.0)
        # Reassigning angles (e.g. arrival_face 360-ray or surface_route cone) must invalidate cache cleanly.
        vis.angles = np.arange(360) * math.pi / 180.0
        ang360, pts360 = vis.surfaces(grid, res, origin, pts[0])
        self.assertEqual(len(ang360), len(pts360))
        self.assertGreater(len(ang360), 0)
        vis.angles = 1.25 + np.linspace(-0.35, 0.35, 61)
        ang61, pts61 = vis.surfaces(grid, res, origin, pts[0])
        self.assertLessEqual(len(ang61), 61)
        self.assertEqual(len(ang61), len(pts61))


if __name__ == "__main__":
    unittest.main()
