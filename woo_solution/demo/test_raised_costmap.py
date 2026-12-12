import unittest
import numpy as np
import yaml
from raised_costmap import CollisionMemory
from make_params import nav_params


class CollisionTest(unittest.TestCase):
    def setUp(self):
        self.m = CollisionMemory(); self.k = np.array([[40,0,40],[0,40,40],[0,0,1]])
        self.axes = np.array([[0,1,0],[0,0,-1],[1,0,0]])
        self.depth = np.full((81,81), 2.)

    def add(self,t,p):
        self.m.observe(t,p,np.array([0,0,.24]), self.axes,self.depth,self.k,5.)

    def snap(self,t,robot=(0,0)):
        return self.m.snapshot(t,robot,.25)

    def test_supported_height_and_distinct_frames(self):
        p=[[1,0,.32],[1,0,.33],[.5,0,.6],[.6,0,.27],[5.01,0,.32]]
        self.add(0,p); self.add(0,p); self.assertEqual(len(self.snap(0)),0)
        self.add(.4,p); self.assertEqual(len(self.snap(.4)),1)
        self.assertEqual(self.m.added,1)

    def test_expiry_without_depth_and_footprint(self):
        for t in (0,.4): self.add(t,[[1,0,.35]])
        self.assertEqual(len(self.snap(3,(.76,0))),0)
        self.assertEqual(len(self.snap(3)),1)
        self.assertEqual(len(self.snap(8.41)),0); self.assertEqual(self.m.expired,1)

    def test_clear_only_two_positive_free_frames(self):
        for t in (0,.4): self.add(t,[[1,0,.35]])
        for t,d in ((1,0.),(2,np.nan),(3,.6),(4,2.)):
            self.depth[:]=d; self.add(t,[]); self.assertEqual(len(self.snap(t)),1)
        self.add(5,[]); self.assertEqual(len(self.snap(5)),0); self.assertEqual(self.m.cleared,1)

    def test_lower_suboption(self):
        self.m=CollisionMemory(z_min=.26)
        for t in (0,.4): self.add(t,[[1,0,.27]])
        self.assertEqual(len(self.snap(1)),1)

    def test_reduced_inflation_preserves_robot_footprint(self):
        # Narrowed no-go band on every path (demo.sh start, SIL): radius 0.175, inflation 0.175 (= robot radius), scaling 10.0,
        # not the base yaml's 0.23 / 0.45 / 4.0. Explicit values still win.
        smaller = nav_params(.15, .7)
        larger = nav_params(.15, .7, robot_radius=.23, inflation_radius=.45, cost_scaling=4.0)
        for name in ("global_costmap", "local_costmap"):
            new = smaller[name][name]["ros__parameters"]
            old = larger[name][name]["ros__parameters"]
            self.assertEqual(new["inflation_layer"]["inflation_radius"], .175)
            self.assertEqual(new["inflation_layer"]["cost_scaling_factor"], 10.0)
            self.assertEqual(new["robot_radius"], .175)
            self.assertEqual(old["inflation_layer"]["inflation_radius"], .45)
            self.assertEqual(old["inflation_layer"]["cost_scaling_factor"], 4.0)
            self.assertEqual(old["robot_radius"], .23)
        self.assertNotIn("collision_monitor", smaller)  # removed from the stack 2026-11-20
        for radius in (.17, float("nan"), float("inf")):
            with self.subTest(radius=radius), self.assertRaises(ValueError):
                nav_params(.15, .7, inflation_radius=radius)

    def test_off_yaml_and_plugin_order(self):
        off=nav_params(.3,.7); self.assertEqual(yaml.safe_dump(off),yaml.safe_dump(nav_params(.3,.7,raised_costmap=False)))
        on=nav_params(.3,.7,raised_costmap=True)
        for k in ('global_costmap','local_costmap'):
            cm=on[k][k]['ros__parameters']; self.assertEqual(cm['plugins'][-2:],['raised_snapshot','inflation_layer'])
            source = cm.pop('raised_snapshot')['collision_depth']; self.assertEqual(source['topic'],'/demo/raised_obstacles')
            self.assertEqual(source['sensor_frame'],'base_link')
            self.assertLessEqual(source['min_obstacle_height'],.26); self.assertGreaterEqual(source['max_obstacle_height'],.38)
            cm['plugins'].remove('raised_snapshot')
        self.assertEqual(on,off)

    def test_global_costmap_uses_short_range_self_clearing_obstacle_layer(self):
        cfg = nav_params(.306, .40, raised_costmap=True, adaptive_velocity=True)
        gcm = cfg['global_costmap']['global_costmap']['ros__parameters']
        lcm = cfg['local_costmap']['local_costmap']['ros__parameters']
        self.assertEqual(
            gcm['plugins'],
            ['static_layer', 'obstacle_layer', 'virtual_layer', 'raised_snapshot', 'inflation_layer'],
        )
        obs = gcm['obstacle_layer']
        self.assertTrue(obs['footprint_clearing_enabled'])
        self.assertEqual(obs['combination_method'], 1)
        gscan = obs['scan']
        self.assertTrue(gscan['inf_is_valid'])
        self.assertTrue(gscan['clearing'])
        self.assertTrue(gscan['marking'])
        self.assertEqual(gscan['observation_persistence'], 0.0)
        self.assertEqual(gscan['obstacle_max_range'], 3.0)
        self.assertEqual(gscan['raytrace_max_range'], 6.5)

        self.assertIn('voxel_layer', lcm['plugins'])
        lscan = lcm['voxel_layer']['scan']
        self.assertTrue(lscan['inf_is_valid'])
        self.assertEqual(lscan['observation_persistence'], 0.0)
        self.assertEqual(lscan['obstacle_max_range'], 3.5)
        self.assertEqual(lscan['raytrace_max_range'], 6.5)

    def test_fix_e_dev24_05_locker_0_0_replay_persists_and_path_keeps_clearance(self):
        """Fix E: replay v11a.1 dev24_05 locker_0_0 sequence; cells persist through 466.9s+ and path stays >=0.23m."""
        import math
        from osp_tb4.core import safe_grid, geodesic_field, world_to_cell, cells_to_world

        # Exact locker_0_0 geometry from dev24_05 world.json:
        # center=(19.48, 2.95, 0.5025), size=(0.90, 0.545, 0.485) -> z_min=0.260 m (above 0.193 m 2D LiDAR!)
        cx, cy = 19.48, 2.95
        lx, ly = 0.90, 0.545
        xs = np.linspace(cx - lx / 2, cx + lx / 2, 19)
        ys = np.linspace(cy - ly / 2, cy + ly / 2, 12)
        locker_pts = [[float(x), float(y), 0.30] for x in xs for y in ys]

        # Build camera depth frame looking away (or not seeing free space through locker)
        k = np.array([[40., 0., 40.], [0., 40., 40.], [0., 0., 1.]])
        # Facing west (-x) during pause at (19.06, 2.35): locker is behind/right (outside FOV)
        axes_away = np.array([[0., -1., 0.], [0., 0., -1.], [-1., 0., 0.]])
        depth_far = np.full((81, 81), 4.0)

        legacy = CollisionMemory(z_min=0.20)
        pinned = CollisionMemory(z_min=0.20, ttl=30.0, pin_radius=1.5, max_cells=4000, pin_max_ttl=120.0)

        # Observe locker_0_0 in 2 distinct frames at t=457.5, 458.5 from robot (19.26, 2.24)
        for t_obs in (457.5, 458.5):
            for mem in (legacy, pinned):
                mem.observe(t_obs, locker_pts, np.array([19.26, 2.24, 0.24]), axes_away, depth_far, k, 5.0, robot=(19.26, 2.24))

        # Robot pauses facing away at (19.06, 2.35) through t=466.9 s (8.4 s elapsed -> legacy 8s TTL expires!)
        # and even through t=471.5 s (13.0 s) and t=500.0 s (41.5 s > 30 s far TTL, still <= 1.5 m!).
        snap_leg_4669 = legacy.snapshot(466.9, (19.06, 2.35), 0.25)
        snap_pin_4669 = pinned.snapshot(466.9, (19.06, 2.35), 0.25)
        snap_pin_4715 = pinned.snapshot(471.5, (19.06, 2.35), 0.25)
        snap_pin_5000 = pinned.snapshot(500.0, (19.06, 2.35), 0.25)
        self.assertEqual(len(snap_leg_4669), 0, "legacy 8s TTL expires locker_0_0 by 466.9 s")
        self.assertGreater(len(snap_pin_4669), 40, "Fix E must keep locker_0_0 alive at 466.9 s")
        self.assertEqual(len(snap_pin_4715), len(snap_pin_4669), "Fix E must keep locker_0_0 alive at 471.5 s")
        self.assertEqual(len(snap_pin_5000), len(snap_pin_4669), "Fix E must pin <=1.5 m cells beyond 30 s TTL")

        # Plan path on 2D SLAM free map (locker_0_0 is 100% invisible on 2D LiDAR!) from (19.06, 2.35) to (18.60, 3.05)
        res = 0.05
        origin = (17.5, 1.5, 0.0)
        grid_2d = np.zeros((60, 70), dtype=np.int8)  # 3.5 m x 3.0 m completely free on 2D LiDAR
        start_xy = np.array([19.06, 2.35])
        goal_xy = np.array([18.90, 3.35])

        def trace_geodesic_min_locker_clr(raised_pts):
            g = grid_2d.copy()
            for pt in raised_pts:
                r, c = world_to_cell(pt[:2], res, origin)
                if 0 <= r < g.shape[0] and 0 <= c < g.shape[1]:
                    g[r, c] = 100
            safe = safe_grid(g, res, start_xy, origin, clearance=0.25)
            field = geodesic_field(safe, res, origin, goal_xy)
            cur = world_to_cell(start_xy, res, origin)
            goal_rc = world_to_cell(goal_xy, res, origin)
            self.assertTrue(np.isfinite(field[cur]), "path around locker_0_0 must remain reachable")
            min_clr = float('inf')
            for _ in range(300):
                xy = cells_to_world(np.array([cur[0]]), np.array([cur[1]]), res, origin)[0]
                dx = max(abs(float(xy[0]) - cx) - lx / 2.0, 0.0)
                dy = max(abs(float(xy[1]) - cy) - ly / 2.0, 0.0)
                min_clr = min(min_clr, math.hypot(dx, dy))
                if cur == goal_rc:
                    break
                r0, c0 = cur
                best = cur
                best_v = field[cur]
                for dr in (-1, 0, 1):
                    for dc in (-1, 0, 1):
                        nr, nc = r0 + dr, c0 + dc
                        if 0 <= nr < g.shape[0] and 0 <= nc < g.shape[1] and field[nr, nc] < best_v:
                            best_v = field[nr, nc]
                            best = (nr, nc)
                if best == cur:
                    break
                cur = best
            return min_clr

        min_clr_legacy = trace_geodesic_min_locker_clr(snap_leg_4669)
        min_clr_pinned = trace_geodesic_min_locker_clr(snap_pin_4669)
        self.assertLess(min_clr_legacy, 0.23, "without Fix E, 2D-blind path clips locker_0_0 < 0.23 m")
        self.assertGreaterEqual(min_clr_pinned, 0.23, "with Fix E, planned path stays >= 0.23 m from locker_0_0")

    def test_fix_e_ray_clears_removed_pinned_obstacle_far_expires_and_cap_protects_near(self):
        """Fix E: verifier saturation probe (600 pinned + new 0.326m obstacle), moved object (ray-clear & 120s max age), & eviction order."""
        import math
        # 1) Far >1.5m expires at 30s; near <=1.5m stays pinned past 30s, clears in 2 depth frames, & hard-expires at 120s!
        mem = CollisionMemory(z_min=0.20, ttl=30.0, pin_radius=1.5, max_cells=50, pin_max_ttl=120.0)
        for t in (0.0, 0.4):
            mem.observe(t, [[1.025, 0.025, 0.30], [2.525, 0.025, 0.30]], np.array([0., 0., 0.24]),
                        self.axes, np.full((81, 81), 0.5), self.k, 5.0, robot=(0.0, 0.0))
        self.assertEqual(len(mem.snapshot(15.0, (0.0, 0.0), 0.25)), 2, "far cell persists at 15s < 30s TTL")
        # At t=35.0 s (> 30s TTL): far cell at 2.5 m expires, near cell at 1.0 m stays pinned!
        snap35 = mem.snapshot(35.0, (0.0, 0.0), 0.25)
        self.assertEqual(len(snap35), 1)
        self.assertAlmostEqual(float(snap35[0, 0]), 1.025, places=2)
        self.assertEqual(mem.expired, 1)

        # 2a) Moved object observed free -> clears immediately via 2 positive farther-depth frames!
        depth_clear = np.full((81, 81), 3.0)
        mem.observe(36.0, [], np.array([0., 0., 0.24]), self.axes, depth_clear, self.k, 5.0, robot=(0.0, 0.0))
        self.assertEqual(len(mem.snapshot(36.0, (0.0, 0.0), 0.25)), 1, "requires 2 positive free frames")
        mem.observe(36.5, [], np.array([0., 0., 0.24]), self.axes, depth_clear, self.k, 5.0, robot=(0.0, 0.0))
        self.assertEqual(len(mem.snapshot(36.5, (0.0, 0.0), 0.25)), 0, "removed pinned obstacle must clear via ray")
        self.assertEqual(mem.cleared, 1)

        # 2b) Moved object NEVER observed free (robot faces away) -> persists at 119s, hard-expires at 120s!
        axes_away = np.array([[0., -1., 0.], [0., 0., -1.], [-1., 0., 0.]])
        for t in (40.0, 40.4):
            mem.observe(t, [[0.925, 0.025, 0.30]], np.array([0., 0., 0.24]), axes_away, depth_clear, self.k, 5.0, robot=(0.0, 0.0))
        self.assertEqual(len(mem.snapshot(159.0, (0.0, 0.0), 0.25)), 1, "pinned cell persists at 118.6s < 120s")
        self.assertEqual(len(mem.snapshot(161.0, (0.0, 0.0), 0.25)), 0, "moved pinned object must hard-expire at 120s")

        # 3) Exact eviction order: unpinned oldest first -> pinned farthest/oldest -> newest ALWAYS admitted!
        mem_ord = CollisionMemory(z_min=0.20, ttl=30.0, pin_radius=1.5, max_cells=50, pin_max_ttl=120.0)
        near_pts = [[0.825 + 0.05 * i, 0.025, 0.30] for i in range(10)]
        far_old = [[2.525 + 0.05 * (i % 5), -1.025 + 0.05 * (i // 5), 0.30] for i in range(20)]
        far_new = [[3.525 + 0.05 * (i % 5), -1.025 + 0.05 * (i // 5), 0.30] for i in range(20)]
        for t in (1.0, 1.4):
            mem_ord.observe(t, near_pts, np.array([0., 0., 0.24]), axes_away, depth_clear, self.k, 5.0, robot=(0.0, 0.0))
        for t in (2.0, 2.4):
            mem_ord.observe(t, far_old, np.array([0., 0., 0.24]), axes_away, depth_clear, self.k, 5.0, robot=(0.0, 0.0))
        for t in (4.0, 4.4):
            mem_ord.observe(t, far_new, np.array([0., 0., 0.24]), axes_away, depth_clear, self.k, 5.0, robot=(0.0, 0.0))
        self.assertEqual(len(mem_ord.cells), 50)
        # Add 8 brand-new near cells -> evicts 8 OLDEST unpinned (far_old), keeps all far_new and all 10+8 near!
        new_near = [[0.725 + 0.05 * i, 0.525, 0.30] for i in range(8)]
        for t in (5.0, 5.4):
            mem_ord.observe(t, new_near, np.array([0., 0., 0.24]), axes_away, depth_clear, self.k, 5.0, robot=(0.0, 0.0))
        snap_cap = mem_ord.snapshot(6.0, (0.0, 0.0), 0.25)
        self.assertEqual(len(snap_cap), 50)
        near_kept = sum(1 for pt in snap_cap if float(np.hypot(pt[0], pt[1])) <= 1.5)
        far_new_kept = sum(1 for pt in snap_cap if float(pt[0]) >= 3.4)
        self.assertEqual(near_kept, 18, "all 10 existing + 8 new <=1.5 m pinned cells must be preserved")
        self.assertEqual(far_new_kept, 20, "oldest unpinned cells must be evicted before newer unpinned cells")
        self.assertEqual(mem_ord.evicted, 8)

        # 4) Verifier's EXACT saturation probe: 600 pinned near cells fill max_cells=600; observe a brand-new
        #    0.326 m obstacle across 3 frames -> MUST be admitted on frame 1, confirmed on frame 2, & published!
        mem_sat = CollisionMemory(z_min=0.20, ttl=30.0, pin_radius=1.5, max_cells=600, pin_max_ttl=120.0)
        ring_pts = []
        for ix in range(-29, 30):
            for iy in range(-29, 30):
                cx = (ix + 0.5) * 0.05
                cy = (iy + 0.5) * 0.05
                r = math.hypot(cx, cy)
                if 0.45 <= r <= 1.48:
                    ring_pts.append([cx, cy, 0.30])
        ring_pts = ring_pts[:600]
        self.assertEqual(len(ring_pts), 600)
        for t in (1.0, 1.4):
            mem_sat.observe(t, ring_pts, np.array([0., 0., 0.24]), axes_away, depth_clear, self.k, 5.0, robot=(0.0, 0.0))
        self.assertEqual(len(mem_sat.cells), 600)
        # Observe brand-new 0.326 m obstacle across 3 consecutive frames (both while pinned cells are fresh AND aged 60s!)
        new_obs = [[0.326, 0.025, 0.30]]
        for t in (60.0, 60.4, 60.8):
            mem_sat.observe(t, new_obs, np.array([0., 0., 0.24]), axes_away, depth_clear, self.k, 5.0, robot=(0.0, 0.0))
        self.assertLessEqual(len(mem_sat.cells), 600)
        snap_sat = mem_sat.snapshot(61.0, (0.0, 0.0), 0.25)
        dists_to_new = np.hypot(snap_sat[:, 0] - 0.325, snap_sat[:, 1] - 0.025)
        self.assertLess(float(dists_to_new.min()), 0.01, "0.326 m obstacle MUST register in safety layer even at cap saturation")
        # Also verify when pinned cells were JUST seen 0.2 s ago (fresh saturation!)
        new_obs2 = [[0.025, 0.326, 0.30]]
        for t in (61.2, 61.6):
            mem_sat.observe(t, ring_pts[:599], np.array([0., 0., 0.24]), axes_away, depth_clear, self.k, 5.0, robot=(0.0, 0.0))
        for t in (61.8, 62.2, 62.6):
            mem_sat.observe(t, new_obs2, np.array([0., 0., 0.24]), axes_away, depth_clear, self.k, 5.0, robot=(0.0, 0.0))
        snap_sat2 = mem_sat.snapshot(62.8, (0.0, 0.0), 0.25)
        dists_to_new2 = np.hypot(snap_sat2[:, 0] - 0.025, snap_sat2[:, 1] - 0.325)
        self.assertLess(float(dists_to_new2.min()), 0.01, "0.326 m obstacle MUST register even against 0.2 s fresh saturation")

if __name__=='__main__': unittest.main()
