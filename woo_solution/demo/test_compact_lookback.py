"""Unit tests for M2 compact-obstacle & protrusion head-on look-back (`compact_lookback.py`)."""
import math
import unittest

import numpy as np
from scipy import ndimage

from compact_lookback import find_compact_lookback, point_to_occupied_box_clearance
from view_incidence import ViewIncidence
from osp_tb4.core import VisibilityPlanner

try:
    import demo_autopilot as da
    HAS_DA = True
except ImportError:
    HAS_DA = False


def _clearance_mask(grid, res, origin, clearance=0.41):
    occ = (grid >= 65) | (grid < 0)
    dist_m = ndimage.distance_transform_edt(~occ) * res
    h, w = grid.shape
    ox, oy = float(origin[0]), float(origin[1])

    def fn(pts):
        p = np.atleast_2d(np.asarray(pts, float))[:, :2]
        cols = np.floor((p[:, 0] - ox) / res).astype(int)
        rows = np.floor((p[:, 1] - oy) / res).astype(int)
        ok = (rows >= 0) & (rows < h) & (cols >= 0) & (cols < w)
        out = np.zeros(len(p), dtype=bool)
        out[ok] = dist_m[rows[ok], cols[ok]] >= clearance
        return out

    return fn


class CompactLookbackGeometryTests(unittest.TestCase):
    def _room_with_box(self):
        # 10m x 8m room, res=0.05m, compact 0.6m x 0.6m box at x in [4.7, 5.3], y in [3.7, 4.3]
        res = 0.05
        grid = np.zeros((160, 200), dtype=np.int8)
        grid[:2, :] = grid[-2:, :] = 100
        grid[:, :2] = grid[:, -2:] = 100
        grid[74:86, 94:106] = 100
        return grid, res, (0.0, 0.0, 0.0)

    def _room_with_wall_column(self):
        # 10m x 8m room with a 0.6m x 0.6m column ATTACHED to the West wall (x in [0.1, 0.7], y in [3.7, 4.3])
        res = 0.05
        grid = np.zeros((160, 200), dtype=np.int8)
        grid[:2, :] = grid[-2:, :] = 100
        grid[:, :2] = grid[:, -2:] = 100
        grid[74:86, 2:14] = 100
        return grid, res, (0.0, 0.0, 0.0)

    def test_empty_flat_room_triggers_nothing(self):
        res = 0.05
        grid = np.zeros((160, 200), dtype=np.int8)
        grid[:2, :] = grid[-2:, :] = 100
        grid[:, :2] = grid[:, -2:] = 100
        origin = (0.0, 0.0, 0.0)
        prop = find_compact_lookback(
            grid, res, origin, (2.0, 4.0), 0.0, (1.5, 1.5),
            seen_face={}, allow_turn=True, allow_nav=True, min_face_cells=3,
        )
        self.assertIsNone(prop)

    def test_wall_attached_column_detected_by_union_mask_turn_in_place(self):
        grid, res, origin = self._room_with_wall_column()
        # Robot drove past column East face (0.7, 4.0) facing East (yaw=0.0) and stopped 2.6m East at (3.3, 4.0)
        prop = find_compact_lookback(
            grid, res, origin, (3.3, 4.0), 0.0, (1.5, 4.0),
            seen_face={}, allow_turn=True, allow_nav=False,
            pass_radius_m=2.5, in_place_max_m=3.0, min_face_cells=3,
        )
        self.assertIsNotNone(prop)
        self.assertEqual(prop.mode, "turn_in_place")
        self.assertEqual(prop.face_bin, 0)  # East-facing normal (+x)
        self.assertLess(prop.incidence_deg, 10.0)
        # Heading should point West (~pi) back toward column East face
        self.assertGreater(abs(prop.turn_rad), math.radians(160.0))
        self.assertAlmostEqual(prop.detour_m, 0.0)

        # Already facing West toward column -> inside forward FOV -> returns None
        prop_facing = find_compact_lookback(
            grid, res, origin, (3.3, 4.0), math.pi, (1.5, 4.0),
            seen_face={}, allow_turn=True, allow_nav=False,
            pass_radius_m=2.5, in_place_max_m=3.0, min_face_cells=3,
        )
        self.assertIsNone(prop_facing)

        # Once exact bin 0 is marked seen -> returns None; oblique bin 1 alone does NOT suppress bin 0!
        kx, ky = int(math.floor(0.67 / 0.15)), int(math.floor(4.0 / 0.15))
        sf_oblique = {(kx + dx, ky + dy): (1 << 1) for dx in (-2, -1, 0, 1, 2) for dy in (-2, -1, 0, 1, 2)}
        prop_still_novel = find_compact_lookback(
            grid, res, origin, (3.3, 4.0), 0.0, (1.5, 4.0),
            seen_face=sf_oblique, allow_turn=True, allow_nav=False,
            pass_radius_m=2.5, in_place_max_m=3.0, min_face_cells=3,
        )
        self.assertIsNotNone(prop_still_novel)

        sf_exact = {(kx + dx, ky + dy): (1 << 0) for dx in (-2, -1, 0, 1, 2) for dy in (-2, -1, 0, 1, 2)}
        prop_seen = find_compact_lookback(
            grid, res, origin, (3.3, 4.0), 0.0, (1.5, 4.0),
            seen_face=sf_exact, allow_turn=True, allow_nav=False,
            pass_radius_m=2.5, in_place_max_m=3.0, min_face_cells=3,
        )
        self.assertIsNone(prop_seen)

    def test_oblique_passby_m1_plus_m2_schedules_head_on_view(self):
        """Replays the fresh32_01 mechanism: oblique 55-65 deg pass-by leaves face unread under M1 -> M2 head-on revisit."""
        grid, res, origin = self._room_with_box()
        vi_m1 = ViewIncidence(min_edge_px=22.0, marker_size=0.05, fx=1018.552,
                              max_incidence_deg=45.0, unknown_normal_cos=0.7071)
        vi_m1.update(grid, res, origin, key=1)
        vp = VisibilityPlanner(cell_size=0.15, max_range=2.315)
        sf_m1 = {}

        # First observe North face head-on, then pass obliquely (~55-63 deg) past East face (5.3, 4.0)
        traj = [(5.0, 5.6, -math.pi / 2.0)] * 3
        for y in np.linspace(2.4, 2.9, 12):
            traj.append((6.0, float(y), math.atan2(4.0 - y, 5.3 - 6.0)))
        for y in np.linspace(2.9, 5.4, 10):
            traj.append((6.0, float(y), math.pi / 2.0))

        hfov = math.radians(32.0)
        for x, y, yaw in traj:
            rxy = np.array([x, y], float)
            ang, pts = vp.surfaces(grid, res, origin, rxy)
            rel = np.abs(np.arctan2(np.sin(ang - yaw), np.cos(ang - yaw)))
            d = np.hypot(pts[:, 0] - x, pts[:, 1] - y)
            pv = pts[(rel <= hfov) & (d >= 0.85)]
            if not len(pv):
                continue
            pok = pv[vi_m1.keep(pv, rxy)]
            if not len(pok):
                continue
            v = rxy[None, :] - pok[:, :2]
            n, known = vi_m1.normals(pok[:, :2])
            side = np.sign(n[:, 0] * v[:, 0] + n[:, 1] * v[:, 1])
            side[side == 0] = 1.0
            face = np.where(known[:, None], n * side[:, None], v)
            bins = np.floor(np.arctan2(face[:, 1], face[:, 0]) / (2.0 * math.pi) * 8 + 0.5).astype(int) % 8
            keys = np.floor(pok[:, :2] / 0.15).astype(int)
            for (kx, ky), b in zip(keys.tolist(), bins.tolist()):
                sf_m1[(kx, ky)] = sf_m1.get((kx, ky), 0) | (1 << b)

        gmask = _clearance_mask(grid, res, origin, clearance=0.41)
        # At (6.0, 5.4), East face (5.3, 4.0) is at ~63 deg oblique -> turn_in_place must NOT fire
        p_turn = find_compact_lookback(
            grid, res, origin, (6.0, 5.4), math.pi / 2.0, (6.0, 2.4),
            seen_face=sf_m1, allow_turn=True, allow_nav=False, min_face_cells=3,
        )
        self.assertIsNone(p_turn)

        # Priority 2 head_on_view MUST schedule a clean <= 35 deg head-on viewpoint facing East face!
        p_nav = find_compact_lookback(
            grid, res, origin, (6.0, 5.4), math.pi / 2.0, (6.0, 2.4),
            seen_face=sf_m1, allow_turn=False, allow_nav=True,
            goal_mask_fn=gmask, min_face_cells=3, max_detour_m=3.5,
        )
        self.assertIsNotNone(p_nav)
        self.assertEqual(p_nav.mode, "head_on_view")
        self.assertEqual(p_nav.face_bin, 0)  # East face!
        self.assertLessEqual(p_nav.incidence_deg, 35.0)
        self.assertTrue(bool(gmask(np.array([p_nav.xy]))[0]))

        # Adding done_key suppresses repeat scheduling of the same East face!
        p_repeat = find_compact_lookback(
            grid, res, origin, (6.0, 5.4), math.pi / 2.0, (6.0, 2.4),
            seen_face=sf_m1, done_keys=[p_nav.done_key],
            allow_turn=False, allow_nav=True, goal_mask_fn=gmask, min_face_cells=3, max_detour_m=3.5,
        )
        if p_repeat is not None:
            self.assertNotEqual(p_repeat.face_bin, 0)

    def test_los_obstacle_blocks_turn_in_place(self):
        grid, res, origin = self._room_with_wall_column()
        # Add an occluding wall between column (0.7, 4.0) and robot (3.3, 4.0)
        grid[65:95, 38:42] = 100
        prop = find_compact_lookback(
            grid, res, origin, (3.3, 4.0), 0.0, (1.5, 4.0),
            seen_face={}, allow_turn=True, allow_nav=False,
            pass_radius_m=2.5, in_place_max_m=3.0, min_face_cells=3,
        )
        # Either None or pointing at the occluder, never through the wall to x=0.7
        if prop is not None:
            self.assertGreater(prop.face_xy[0], 1.5)

    @unittest.skipUnless(HAS_DA, "demo_autopilot import required")
    def test_autopilot_gating_rules(self):
        node = object.__new__(da.DemoAutopilot)
        node.finished = False
        node.rec = None
        node.started = 10.0
        node.target_count = 3
        node.tracks = {1: {"confirmed": True}}  # missing = 2
        node.compact_lookback_enabled = False
        node.compact_lookback_turn_all_phases = True
        node.compact_lookback_only_last_marker = True
        node.compact_lookback_max_nav = 3
        node._compact_lookback_nav_count = 0

        # Disabled -> both False
        self.assertFalse(node._compact_lookback_active(for_turn=True))
        self.assertFalse(node._compact_lookback_active(for_turn=False))

        # Enabled, missing=2: turn_all_phases allows turn, only_last_marker blocks nav!
        node.compact_lookback_enabled = True
        self.assertTrue(node._compact_lookback_active(for_turn=True))
        self.assertFalse(node._compact_lookback_active(for_turn=False))

        # missing=1: both turn and nav allowed until max_nav reached!
        node.tracks[2] = {"confirmed": True}
        self.assertTrue(node._compact_lookback_active(for_turn=True))
        self.assertTrue(node._compact_lookback_active(for_turn=False))

        node._compact_lookback_nav_count = 3
        self.assertTrue(node._compact_lookback_active(for_turn=True))
        self.assertFalse(node._compact_lookback_active(for_turn=False))

        # missing=0 (all confirmed): both False!
        node.tracks[3] = {"confirmed": True}
        self.assertFalse(node._compact_lookback_active(for_turn=True))
        self.assertFalse(node._compact_lookback_active(for_turn=False))

        # All-mission mode (only_last_marker=False): nav allowed at missing=2 until max_nav!
        node.tracks = {1: {"confirmed": True}}
        node.compact_lookback_only_last_marker = False
        node.compact_lookback_max_nav = 8
        node.compact_lookback_max_turns = 12
        node._compact_lookback_nav_count = 0
        node._compact_lookback_turn_count = 0
        self.assertTrue(node._compact_lookback_active(for_turn=False))
        node._compact_lookback_nav_count = 8
        self.assertFalse(node._compact_lookback_active(for_turn=False))
        # Mission-wide turn cap enforced!
        self.assertTrue(node._compact_lookback_active(for_turn=True))
        node._compact_lookback_turn_count = 12
        self.assertFalse(node._compact_lookback_active(for_turn=True))

    def test_raised_barrier_disconnects_head_on_route(self):
        """Verifier Case 1: raised barrier cuts robot->goal path while laser grid & goal->face LOS stay open."""
        grid, res, origin = self._room_with_box()
        # Robot at (6.0, 5.4), box at x in [4.7, 5.3], y in [3.7, 4.3].
        # On laser-only grid, head_on_view for box faces is cleanly reachable.
        gmask = _clearance_mask(grid, res, origin, clearance=0.41)
        p_clean = find_compact_lookback(
            grid, res, origin, (6.0, 5.4), math.pi / 2.0, (6.0, 2.4),
            seen_face={}, allow_turn=False, allow_nav=True,
            goal_mask_fn=gmask, min_face_cells=3, max_detour_m=3.5,
        )
        self.assertIsNotNone(p_clean)
        # Now build raised-augmented `scene` with a continuous wall across y=5.0 separating robot (y=5.4) from box (y<=4.3)
        # while keeping the goal itself clear if it's on the box side, or separating all box-side goals from robot!
        scene = grid.copy()
        scene[98:102, :] = 100  # horizontal raised barrier across y in [4.9, 5.1]
        # Robot is at y=5.8 (North of barrier), leg ended at (6.0, 5.8); barrier separates robot from box (y in [3.7, 4.3])!
        p_blocked = find_compact_lookback(
            grid, res, origin, (6.0, 5.8), math.pi / 2.0, (6.0, 5.2),
            scene=scene, seen_face={}, allow_turn=False, allow_nav=True,
            goal_mask_fn=gmask, min_face_cells=3, max_detour_m=3.5,
        )
        # Any returned goal MUST be on robot's reachable side (y > 5.1) — never across the raised barrier!
        if p_blocked is not None:
            self.assertGreater(p_blocked.xy[1], 5.1)
        # If the box is completely enclosed behind a raised box-room barrier (robot at (7.5, 4.0), barrier at x=6.8):
        scene2 = grid.copy()
        scene2[:, 134:138] = 100  # full vertical raised barrier at x in [6.7, 6.9]
        p_cut = find_compact_lookback(
            grid, res, origin, (7.4, 4.0), 0.0, (7.4, 2.5),
            scene=scene2, seen_face={}, allow_turn=False, allow_nav=True,
            goal_mask_fn=gmask, min_face_cells=3, max_detour_m=3.5,
        )
        self.assertIsNone(p_cut)

    @unittest.skipUnless(HAS_DA, "demo_autopilot import required")
    def test_verifier_m2_temp_block_raised_barrier_and_completion_only_caps(self):
        """Verifier Cases 1-4 on DemoAutopilot: raised barrier, 1.3m temp goal block, fail-blocking & completion-only caps."""
        from types import SimpleNamespace
        from blocked_zones import BlockedZones
        from raised_surfaces import RaisedLayer

        grid, res, origin = self._room_with_box()
        node = object.__new__(da.DemoAutopilot)
        node.finished = False
        node.rec = None
        node.started = 0.0
        node.limit = 600.0
        node.target_count = 3
        node.tracks = {}
        node.map_version = 1
        node.scan_clearance = 0.41
        node.frontier_goal_clearance = 0.34
        node.virtual_clearance = 0.44
        node.face_bins = 8
        node.seen_face = {}
        node.view_exhausted = set()
        node.visibility = SimpleNamespace(cell_size=0.15, seen=set())
        node.blocked = BlockedZones(1.3, 1.15)
        node._temp_goal_blocks = []
        node.failed_goal_cooldown_s = 90.0
        node.failed_goal_cooldown_radius_m = 1.3
        node.bumps = []
        node.room_ring_pts = []
        node.bump_walls = None
        node._raised_cache = None
        node._clear_cache = None
        node._virt_cache = None
        node._restricting = lambda: False
        node.now = lambda: 10.0
        node._pose = lambda: (6.0, 5.4, math.pi / 2.0)
        node.event = lambda *a, **kw: None
        node.compact_lookback_enabled = True
        node.compact_lookback_turn_all_phases = True
        node.compact_lookback_only_last_marker = False
        node.compact_lookback_pass_radius_m = 2.5
        node.compact_lookback_max_detour_m = 3.5
        node.compact_lookback_in_place_max_m = 3.0
        node.compact_lookback_max_nav = 8
        node.compact_lookback_max_turns = 12
        node.compact_lookback_min_face_cells = 3
        node._compact_lookback_done = set()
        node._compact_lookback_failed = set()
        node._compact_lookback_nav_count = 0
        node._compact_lookback_turn_count = 0
        node._compact_lookback_leg_start = (6.0, 2.4)
        node.tiers = None
        node.raised = None

        # Clean case: finds valid head_on_view
        p1 = node._compact_lookback_nav(grid, res, origin, np.array([6.0, 5.4]))
        self.assertIsNotNone(p1)

        # Verifier Case 2: active 1.3m temp goal block covering p1.xy for 90 ROS-s MUST exclude p1.xy!
        node._add_temp_goal_block(p1.xy, now=10.0, radius_m=1.3, ttl_s=90.0)
        p2 = node._compact_lookback_nav(grid, res, origin, np.array([6.0, 5.4]))
        if p2 is not None:
            self.assertGreaterEqual(math.hypot(p2.xy[0] - p1.xy[0], p2.xy[1] - p1.xy[1]), 1.3 - 1e-6)

        # Verifier Case 1: full raised barrier (z=0.42m, 2 frames) separating robot (7.4, 4.0) from box (5.0, 4.0)
        node._temp_goal_blocks = []
        node._pose = lambda: (7.4, 4.0, 0.0)
        node._compact_lookback_leg_start = (7.4, 2.5)
        raised = RaisedLayer(max_range=5.0, z_min=0.20)
        ys = np.arange(0.1, 7.9, 0.05)
        pts_barrier = np.column_stack([np.full(len(ys), 6.8), ys, np.full(len(ys), 0.42)])
        raised.add(pts_barrier)
        raised.add(pts_barrier)  # 2nd hit confirms raised cells!
        node.raised = raised
        p_bar = node._compact_lookback_nav(grid, res, origin, np.array([7.4, 4.0]))
        self.assertIsNone(p_bar)

        # Verifier Case 3: failed nav does NOT increment completed cap, DOES block failed face & temp-block spot
        node.raised = None
        node._compact_lookback_failed.add(p1.done_key)
        self.assertEqual(node._compact_lookback_nav_count, 0)
        self.assertIn(p1.done_key, node._compact_lookback_excluded_keys())

    def test_v92_exact_cell_edge_clearance_and_global_strict_tier_cascade(self):
        """Verifier v9.1 holds (2) & (3): exact occupied-square distance + global strict-first tier cascade."""
        # Part A: exact point-to-occupied-square distance catches cell-center overestimate (0.350m vs 0.304m!)
        res = 0.05
        grid = np.zeros((160, 200), dtype=np.int8)
        grid[20, 20] = 100  # occupied square x in [1.00, 1.05], y in [1.00, 1.05]
        origin = (0.0, 0.0, 0.0)
        # Query at (1.354, 1.025): cell (20, 27) center is (1.375, 1.025) -> center-to-center = 0.350m >= 0.34m,
        # but geometric distance to occupied square edge x=1.05 is ONLY 0.304m < 0.34m!
        pt = np.array([[1.354, 1.025]])
        d_edge = float(point_to_occupied_box_clearance(pt, grid, res, origin, max_query_m=0.50)[0])
        self.assertAlmostEqual(d_edge, 0.304, places=3)
        self.assertLess(d_edge, 0.34)
        # Query at (1.391, 1.025): true edge distance is 0.341m >= 0.34m -> passes!
        d_edge_ok = float(point_to_occupied_box_clearance(np.array([[1.391, 1.025]]), grid, res, origin, max_query_m=0.50)[0])
        self.assertAlmostEqual(d_edge_ok, 0.341, places=3)
        self.assertGreaterEqual(d_edge_ok, 0.34)

        # Part B: Global strict->off-axis->narrow cascade across ALL candidate faces!
        # Two compact boxes near robot at (4.0, 4.0):
        #  - Box A (closer, at x in [1.9, 2.5], y in [3.7, 4.3]): max standoff 2.5+1.75 = 4.25m,
        #    so with strict_mask requiring x >= 4.30 (simulating a narrow <0.41m aisle around Box A)
        #    EVERY pose for Box A fails Tier 1 & Tier 2 and only survives Tier 3 fallback!
        #  - Box B (farther, at x in [5.7, 6.3], y in [3.7, 4.3]): West face standoffs land at
        #    x in [4.35, 4.75] >= 4.30 with cell-edge clearance >= 0.55m -> passes Tier 1!
        g2 = np.zeros((160, 200), dtype=np.int8)
        g2[:2, :] = g2[-2:, :] = 100
        g2[:, :2] = g2[:, -2:] = 100
        g2[74:86, 38:50] = 100    # Box A: x in [1.9, 2.5], y in [3.7, 4.3]
        g2[74:86, 114:126] = 100  # Box B: x in [5.7, 6.3], y in [3.7, 4.3]

        def strict_mask(pts):
            p = np.atleast_2d(pts)
            d_box = point_to_occupied_box_clearance(p, g2, res, origin, max_query_m=0.55)
            return (d_box >= 0.41) & (p[:, 0] >= 4.30)

        def fallback_mask(pts):
            p = np.atleast_2d(pts)
            d_box = point_to_occupied_box_clearance(p, g2, res, origin, max_query_m=0.55)
            return d_box >= 0.34

        # Only expose Box A East face (2.5, 4.0) and Box B West face (5.7, 4.0)
        sf_ab = {}
        for x in np.arange(1.7, 6.5, 0.1):
            for y in np.arange(3.4, 4.6, 0.1):
                k = (int(math.floor(x / 0.15)), int(math.floor(y / 0.15)))
                if x < 4.0:
                    sf_ab[k] = 255 & ~(1 << 0)  # leave Box A East (bin 0) unread
                else:
                    sf_ab[k] = 255 & ~(1 << 4)  # leave Box B West (bin 4) unread

        # Global strict-first MUST pick Box B's strict primary goal (x >= 4.30), NEVER Box A's closer fallback goal!
        p_global = find_compact_lookback(
            g2, res, origin, (3.9, 4.0), 0.0, (3.9, 2.5),
            seen_face=sf_ab, allow_turn=False, allow_nav=True,
            goal_mask_fn=strict_mask, fallback_goal_mask_fn=fallback_mask,
            min_face_cells=3, max_detour_m=3.5,
        )
        self.assertIsNotNone(p_global)
        self.assertEqual(p_global.face_bin, 4)  # Box B West face (strict Tier 1)!
        self.assertGreaterEqual(p_global.xy[0], 4.30)

        # Once Box B is done, Tier-3 fallback IS admitted for Box A!
        p_tier3 = find_compact_lookback(
            g2, res, origin, (3.9, 4.0), 0.0, (3.9, 2.5),
            seen_face=sf_ab, done_keys=[p_global.done_key],
            allow_turn=False, allow_nav=True,
            goal_mask_fn=strict_mask, fallback_goal_mask_fn=fallback_mask,
            min_face_cells=3, max_detour_m=3.5,
        )
        self.assertIsNotNone(p_tier3)
        self.assertEqual(p_tier3.face_bin, 0)  # Box A East face rescued by Tier 3!

    @unittest.skipUnless(HAS_DA, "demo_autopilot import required")
    def test_v92_rejection_abandonment_and_unrelated_success_isolation(self):
        """Verifier v9.1 hold (1): rejected/abandoned M2 nav & turn clear pending, block face/pos, and never bind to unrelated successes."""
        from types import SimpleNamespace
        from compact_lookback import CompactLookbackProposal
        from blocked_zones import BlockedZones

        class _FakeFuture:
            def __init__(self, val=None, done=True):
                self._val = val
                self._done = done
                self._cbs = []
            def result(self):
                return self._val
            def done(self):
                return self._done
            def add_done_callback(self, cb):
                self._cbs.append(cb)

        class _FakeHandle:
            def __init__(self, accepted, res_future=None):
                self.accepted = accepted
                self._rf = res_future or _FakeFuture()
                self.cancelled = False
            def get_result_async(self):
                return self._rf
            def cancel_goal_async(self):
                self.cancelled = True

        node = object.__new__(da.DemoAutopilot)
        node.finished = False
        node.rec = None
        node.started = 0.0
        node.limit = 600.0
        node.pending = True
        node.goal = None
        node.action_kind = "coverage"
        node.action_start = 10.0
        node.action_timeout = 30.0
        node.cancel_requested = False
        node.prog_cancelled = False
        node.goal_xy = (5.0, 4.0)
        node.goal_start_xy = (4.0, 4.0)
        node.visited = []
        node.step_left = 0.0
        node.observe_until = 0.0
        node.goals_rejected = 0
        node.goals_lost = 0
        node.late_cancelled = 0
        node.goal_response_timeout = 5.0
        node._abandoned = set()
        node._req_future = None
        node._req_wall = 0.0
        node._req_kind = "coverage"
        node.pulls = SimpleNamespace(active=None, finished=lambda *a, **kw: None)
        node.perimeter_goal = None
        node.perimeter_scan = False
        node.perimeter = SimpleNamespace(active=False)
        node.furniture_goal = None
        node.surface_route = None
        node.need_scan = False
        node.force_scan = False
        node.scan_dwell = 0.5
        node.arrival_budget = 3.0
        node.sweep_queue = []
        node.face_goal = False
        node.blocked = BlockedZones(1.3, 1.15)
        node._temp_goal_blocks = []
        node.failed_goal_cooldown_s = 90.0
        node.failed_goal_cooldown_radius_m = 1.3
        node.tracks = {}
        node.target_count = 3
        node.visits = None
        node.instant_aborts = 0
        node.odom_wall = -1.0
        node.now = lambda: 10.0
        node._pose = lambda: (4.0, 4.0, 0.0)
        node._robot_offline = lambda: False
        node._robot_spot_blocked = lambda *a, **kw: False
        node._arrival_priority = lambda: False
        node._surface_route_result = lambda *a, **kw: False
        node.event = lambda *a, **kw: None
        node.compact_lookback_enabled = True
        node.compact_lookback_max_nav = 8
        node.compact_lookback_max_turns = 12
        node._compact_lookback_done = set()
        node._compact_lookback_failed = set()
        node._compact_lookback_nav_count = 0
        node._compact_lookback_turn_count = 0
        node._compact_lookback_nav_req = None
        node._compact_lookback_turn_req = None
        node.compact_lookback_goal = None
        node._compact_lookback_turn_goal = None

        prop_nav = CompactLookbackProposal(
            mode="head_on_view", xy=(5.5, 4.5), yaw=0.0, turn_rad=0.0,
            face_xy=(4.5, 4.5), face_bin=0, done_key=(4.5, 4.5, 0),
            dist_m=1.0, detour_m=1.0, incidence_deg=0.0, unseen_cells=6,
        )
        # 1. Nav goal REJECTED in accepted() -> must clear pending, block face & temp-block position!
        rej_req_fut = _FakeFuture(_FakeHandle(accepted=False))
        node._req_future = rej_req_fut
        node._compact_lookback_nav_req = dict(prop=prop_nav, req_future=rej_req_fut, handle=None, res_future=None)
        node.compact_lookback_goal = prop_nav
        node.accepted(rej_req_fut)
        self.assertIsNone(node._compact_lookback_nav_req)
        self.assertIsNone(node.compact_lookback_goal)
        self.assertIn(prop_nav.done_key, node._compact_lookback_failed)
        self.assertTrue(node._temp_blocked(prop_nav.xy, 10.0))
        self.assertEqual(node._compact_lookback_nav_count, 0)

        # Unrelated ordinary coverage success afterwards MUST NOT mark prop_nav done or bump nav_count!
        node.action_kind = "coverage"
        node.goal = _FakeHandle(accepted=True)
        unrel_rf = _FakeFuture(SimpleNamespace(status=4, result=None))
        node.result(unrel_rf)
        self.assertEqual(node._compact_lookback_nav_count, 0)
        self.assertNotIn(prop_nav.done_key, node._compact_lookback_done)

        # 2. Turn goal REJECTED in accepted() -> clears pending, blocks face, unrelated arrival_face does NOT bump turn_count!
        prop_turn = CompactLookbackProposal(
            mode="turn_in_place", xy=(4.0, 4.0), yaw=1.0, turn_rad=1.0,
            face_xy=(3.0, 4.0), face_bin=2, done_key=(3.0, 4.0, 2),
            dist_m=1.0, detour_m=0.0, incidence_deg=5.0, unseen_cells=6,
        )
        rej_turn_fut = _FakeFuture(_FakeHandle(accepted=False))
        node.action_kind = "arrival_face"
        node._req_future = rej_turn_fut
        node._compact_lookback_turn_req = dict(prop=prop_turn, req_future=rej_turn_fut, handle=None, res_future=None)
        node._compact_lookback_turn_goal = prop_turn
        node.accepted(rej_turn_fut)
        self.assertIsNone(node._compact_lookback_turn_req)
        self.assertIsNone(node._compact_lookback_turn_goal)
        self.assertIn(prop_turn.done_key, node._compact_lookback_failed)
        self.assertEqual(node._compact_lookback_turn_count, 0)

        node.action_kind = "arrival_face"
        node.goal = _FakeHandle(accepted=True)
        node.result(_FakeFuture(SimpleNamespace(status=4, result=None)))
        self.assertEqual(node._compact_lookback_turn_count, 0)
        self.assertNotIn(prop_turn.done_key, node._compact_lookback_done)

        # 3. Accepted M2 nav goal -> unrelated coverage result does NOT consume it; exact bound res_future DOES!
        prop_ok = CompactLookbackProposal(
            mode="head_on_view", xy=(6.2, 4.2), yaw=0.0, turn_rad=0.0,
            face_xy=(5.2, 4.2), face_bin=4, done_key=(5.2, 4.2, 4),
            dist_m=1.0, detour_m=1.0, incidence_deg=0.0, unseen_cells=6,
        )
        bound_rf = _FakeFuture(SimpleNamespace(status=4, result=None))
        acc_handle = _FakeHandle(accepted=True, res_future=bound_rf)
        acc_req_fut = _FakeFuture(acc_handle)
        node.action_kind = "coverage"
        node._req_future = acc_req_fut
        node._compact_lookback_nav_req = dict(prop=prop_ok, req_future=acc_req_fut, handle=None, res_future=None)
        node.compact_lookback_goal = prop_ok
        node.accepted(acc_req_fut)
        self.assertIs(node._compact_lookback_nav_req["res_future"], bound_rf)
        self.assertIs(node._compact_lookback_nav_req["handle"], acc_handle)

        # Unrelated result future fires -> MUST NOT consume prop_ok!
        node.result(_FakeFuture(SimpleNamespace(status=4, result=None)))
        self.assertEqual(node._compact_lookback_nav_count, 0)
        self.assertIsNotNone(node._compact_lookback_nav_req)

        # Exact bound result future fires -> consumes prop_ok and increments count to 1!
        node.goal = acc_handle
        node.result(bound_rf)
        self.assertEqual(node._compact_lookback_nav_count, 1)
        self.assertIn(prop_ok.done_key, node._compact_lookback_done)
        self.assertIsNone(node._compact_lookback_nav_req)

        # Late duplicate call with bound_rf -> no-op!
        node.result(bound_rf)
        self.assertEqual(node._compact_lookback_nav_count, 1)

    def test_off_axis_and_narrow_window_fallback_rescues_blocked_zero_deg(self):
        # 10m x 8m room, column attached to West wall at x in [0.1, 0.7], y in [3.7, 4.3]
        grid, res, origin = self._room_with_wall_column()
        # Place a pillar dead-ahead of the column East face at x in [1.7, 2.3], y in [3.7, 4.3]
        # so 0-deg poses at 1.0..1.7m fail 0.41m clearance, while off-axis +-28..43 deg poses succeed!
        grid[74:86, 34:46] = 100
        gmask_41 = _clearance_mask(grid, res, origin, clearance=0.41)
        gmask_34 = _clearance_mask(grid, res, origin, clearance=0.34)
        # Only inspect column East face (mark pillar faces seen)
        sf = {}
        for x in np.arange(1.5, 2.5, 0.1):
            for y in np.arange(3.5, 4.5, 0.1):
                sf[(int(math.floor(x / 0.15)), int(math.floor(y / 0.15)))] = 255
        prop = find_compact_lookback(
            grid, res, origin, (2.2, 5.4), math.pi / 2.0, (2.2, 2.5),
            seen_face=sf, allow_turn=False, allow_nav=True,
            goal_mask_fn=gmask_41, fallback_goal_mask_fn=gmask_34, min_face_cells=3, max_detour_m=3.8,
        )
        self.assertIsNotNone(prop)
        self.assertEqual(prop.face_bin, 0)
        self.assertGreater(prop.incidence_deg, 10.0)
        self.assertLessEqual(prop.incidence_deg, 45.0)
        self.assertTrue(bool(gmask_41(np.array([prop.xy]))[0]))

        # Now reject all primary poses (narrow alcove < 0.41m) -> fallback_goal_mask_fn (0.34m) rescues!
        always_false = lambda pts: np.zeros(len(pts), dtype=bool)
        prop_fb = find_compact_lookback(
            grid, res, origin, (2.2, 5.4), math.pi / 2.0, (2.2, 2.5),
            seen_face=sf, allow_turn=False, allow_nav=True,
            goal_mask_fn=always_false, fallback_goal_mask_fn=gmask_34, min_face_cells=3, max_detour_m=3.8,
        )
        self.assertIsNotNone(prop_fb)
        self.assertTrue(bool(gmask_34(np.array([prop_fb.xy]))[0]))


if __name__ == "__main__":
    unittest.main()
