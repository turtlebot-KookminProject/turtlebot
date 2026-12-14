"""Offline v43 contracts. Run alongside the S3/P37 field suites."""
import ast
import json
import math
import subprocess
import time
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import demo_autopilot as demo
import numpy as np
from blocked_zones import BlockedZones
from bumper_escape import BumperEscape
from raised_costmap import CollisionMemory
from raised_surfaces import RaisedLayer
from retrace import Trail
from test_teardown_auto import AutoStopOff
from tiered_seen import Tiers
from v45_off import FLEX_FLAGS, S3, V45Off

HERE = Path(__file__).resolve().parent


class Contract(unittest.TestCase):
    def test_entire_files_off(self):
        from test_field_v37_p37 import C, Off

        for f in ('demo_autopilot.py', 'marker_pulls.py', 'tiered_seen.py'):
            tree = ast.parse((HERE / f).read_text())
            if f == 'demo_autopilot.py':
                declared = [c.args[0].value for c in ast.walk(tree) if isinstance(c, ast.Call) and c.args
                            and ast.unparse(c.func) == 'self.declare_parameter'
                            and getattr(c.args[0], 'value', None) in FLEX_FLAGS]
                self.assertCountEqual(declared, FLEX_FLAGS)
            tree = AutoStopOff().visit(V45Off().visit(tree))
            for rev in (S3, C):
                if rev == C and f in ('demo_autopilot.py', 'marker_pulls.py'):
                    tree = Off().visit(tree)
                src = subprocess.check_output(['git', 'show', f'{rev}:woo_solution/demo/{f}'], cwd=HERE)
                self.assertTrue(ast.dump(tree) == ast.dump(ast.parse(src)), (f, rev))

    def test_arm_is_exact_delta(self):
        def arm(suffix):
            return json.loads((HERE / 'field_arms' / ('cand_hc_combo_v113_clean_rp40_' + suffix + '.json')).read_text())
        ref = arm('s3base_coord060')
        ref['overrides'].update(dict.fromkeys(FLEX_FLAGS, True))
        ref['overrides'].update(nflb_local_escape_streak=5, timeout_promote_candidates=True,
                                motion_published_retry=True, motion_exposure_sync=True,
                                motion_wiener_gray=True, motion_exposure_sec=.025)
        ref['extra_env'].update(TB4_CPP_VIS='1', TB4_MOTION_PARAMS_FROM_ENV='1')
        ref['arm'] = 'cand_hc_combo_v113_clean_rp40_v45_sim'
        self.assertEqual(arm('v45_sim'), ref)
        self.assertEqual((ref['max_w'], ref['scan_w']), (.40, .40))


class Idle(unittest.TestCase):
    def setUp(self):
        self.n = n = demo.DemoAutopilot.__new__(demo.DemoAutopilot)
        n.flex_idle_coverage = True
        n.started, n.finished, n.limit, n.last_nav, n.idle_escapes, n.idle_sec = 0., False, 600., 20., 0, 10.
        n.now = lambda: 24.
        n.guard_radial, n._guard_at, n.odom_wall = .42, time.monotonic(), time.monotonic()
        n.odom_v = n.odom_w = 0.
        n.goal = n.rec = n.step_timer = n.furniture_dwell = n.perimeter_dwell = n._glance = None
        n.perimeter = n.batch = n.weak_holder = n.transit = n.room = n.bump_walls = None
        n.sweep_queue = n.local_views = n.pending_structures = n._idle_pairs = n._pressed_sectors = ()
        n.room_ring_pts, n.room_scope, n.room_reg = [], '', None
        n.retrace_enabled, n.recoveries, n.max_recoveries = True, 0, 6
        n._arrival_priority = lambda: False
        n._unlocated_bump, n._bumper_cancel_hold = None, False
        n.pending = n.cancel_requested = n.perimeter_guard_hold = n.fast_escape = n.face_coverage = False
        n.map_version, n._clear_cache = 1, None
        n.event, n.trail, n.bumps, n.bumper_escape = Mock(), Trail(), [], BumperEscape()
        self.start = np.array([1., 2.])
        for x in (.2, .4, .6, .8, 1.):
            n.trail.add((x, 2.))
        n._pose = lambda: (1., 2., 0.)
        n.bumper_escape.update(n._pose())
        n.scan_clearance, n.virtual_clearance = .41, .44
        n.idle_max, n._temp_goal_blocks = 3, []
        n.failed_goal_cooldown_s, n.failed_goal_cooldown_radius_m = 120., 1.5
        n.blocked, n.raised, n._collision = BlockedZones(1.3, 1.15), RaisedLayer(), CollisionMemory()
        n._collision.stamp = 23.8
        n.blocked.add((4.5, 2.), 'no_progress', now=8.)
        n._add_temp_goal_block((4.5, 2.), 8.)
        self.free = np.zeros((100, 132), np.int8)
        self.xy = np.array([3.5, 2.])
        n.visibility = NS(goals=Mock())
        n.tiers = None
        n.goal_prefilter = 'all'

    def choose(self, extra=()):
        n = self.n
        with patch.object(demo.v13, 'frontier_goals'), patch.object(demo.v13, 'coverage_goals'), \
                patch.object(demo, 'coverage_view_goals', return_value=[self.xy, *extra]):
            n._install_candidate_filter()
            return demo.v13.coverage_goals(self.free, .05, (0., 0., 0.), self.start, [])

    def test_real_coverage_sampler_in_cluttered_corridor(self):
        n = self.n
        self.free[:26] = self.free[55:] = 100
        with patch.object(demo.v13, 'frontier_goals'), patch.object(demo.v13, 'coverage_goals', demo.v13.coverage_goals):
            n._install_candidate_filter()
            def coverage():
                return demo.v13.coverage_goals(self.free, .05, (0., 0., 0.), self.start, [])
            n.flex_idle_coverage = False
            self.assertFalse(coverage())
            n.flex_idle_coverage = True
            n.blocked.contacts.append((2., 2.))
            self.assertFalse(coverage())
            n.blocked.contacts.clear()
            candidates = coverage()
            self.assertEqual(len(candidates), 1)
            self.assertTrue(n._temp_blocked(candidates[0], n.now()))
            self.assertGreater(math.dist(candidates[0], (4.5, 2.)), .65)

    def t06_corridor(self, shifted=False, glass=False):
        from visit_memory import VisitMemory
        n = self.n
        self.free[:26] = self.free[55:] = 100
        n.fast_escape, n.room_rejected, n._raised_cache = shifted, 0, None
        n.visits = VisitMemory(gaussian_radius=1.45)
        for xy in n.trail.points:
            n.visits.add(xy)
        del n._arrival_priority
        n.tracks, n.force_scan, n.arrival_budget, n.scan_dwell, n.target_count = {}, False, 5., .75, 3
        n._priority_marker, n.pulls = None, NS(active=None)
        n.tiers = Tiers.__new__(Tiers)
        n.tiers.tier, n.tiers.all_tiers = 2, False
        if glass:
            n.blocked.add((2.15, 2.), 'nav2_aborted', trail=n.trail.points, now=1.)
        if shifted:
            n._pose = lambda: (1., 2.09, 0.)
            n.blocked.contacts.append((2.15, 2.43))
        with patch.object(demo.v13, 'frontier_goals'), patch.object(demo.v13, 'coverage_goals', demo.v13.coverage_goals):
            n._install_candidate_filter()
            def run():
                return demo.v13.coverage_goals(self.free, .05, (0., 0., 0.), self.start,
                                               [self.start] if glass else [],
                                               [(2.15, 2.), (4.5, 2.)] if glass else [])
            n.flex_idle_coverage = False
            self.assertFalse(run())
            n.flex_idle_coverage = True
            return run()

    def test_t06_glass_and_pose_shift_with_real_sampler(self):
        candidate = self.t06_corridor()
        self.assertEqual(len(candidate), 1)
        np.testing.assert_allclose(candidate[0], (3.275, 2.275))
        self.setUp()
        self.assertFalse(self.t06_corridor(glass=True))
        self.assertAlmostEqual(self.n.blocked.zones[-1][3], .85)
        self.assertGreater(math.dist(candidate[0], (2.15, 2.)), .85)
        self.assertFalse(getattr(self.n, '_idle_coverage_used', False))
        self.setUp()
        self.assertFalse(self.t06_corridor(shifted=True))
        self.assertTrue(self.n.blocked.approach_mask(candidate, self.start)[0])
        self.assertFalse(self.n.blocked.approach_mask(candidate, np.asarray(self.n._pose()[:2]))[0])
        self.assertFalse(getattr(self.n, '_idle_coverage_used', False))

    def test_hard_disks_guard_interior_even_when_goal_is_outside(self):
        for why in ('nav2_aborted', 'bumped', 'stuck', 'timeout', 'no_progress',
                    'unknown_age', 'repeated', 'temp', 'old_core'):
            with self.subTest(why=why):
                self.setUp()
                n = self.n
                point = (2.15, 2.)
                if why == 'repeated':
                    n.blocked.fail_region(point)
                    n.blocked.fail_region(point)
                elif why == 'temp':
                    n._add_temp_goal_block(point, 8., radius_m=.55)
                elif why == 'old_core':
                    n.blocked.add(point, 'timeout', now=1.)
                elif why == 'unknown_age':
                    n.blocked.add(point, 'no_progress')
                else:
                    n.blocked.add(point, why, trail=n.trail.points, now=9.01)
                self.assertFalse(self.choose())
                self.assertFalse(getattr(n, '_idle_coverage_used', False))

    def test_inside_may_only_exit_monotonically(self):
        for x, allowed in ((.80, True), (1., True), (1.01, False), (2.3, False), (2.31, False)):
            with self.subTest(x=x):
                self.setUp()
                self.n.blocked.add((x, 2.), 'nav2_aborted', now=1.)
                self.assertEqual(bool(self.choose()), allowed)
        self.setUp()
        self.n.blocked.add((.90, 2.), 'nav2_aborted', now=1.)
        self.xy = np.array([1.8, 2.])
        self.n.blocked.add((2.7, 2.), 'timeout', now=1.)
        self.assertFalse(self.choose())  # Moving outwards but endpoint still inside.

    def test_both_origins_check_contact_zone_and_grid(self):
        for reverse in (False, True):
            for kind in ('contact', 'zone', 'occupied', 'unknown', 'clear'):
                with self.subTest(reverse=reverse, kind=kind):
                    self.setUp()
                    n = self.n
                    n._pose = lambda reverse=reverse: (1., 2. if reverse else 2.09, 0.)
                    if reverse:
                        self.start[1] += .09
                    if kind == 'contact':
                        n.blocked.contacts.append((2.15, 2.29))
                    elif kind == 'zone':
                        n.blocked.add((2.15, 3.32), 'nav2_aborted', now=1.)
                    elif kind != 'clear':
                        self.free[49, 24] = 100 if kind == 'occupied' else -1
                    self.assertEqual(bool(self.choose()), kind == 'clear')

    def test_opt_in_only_after_ordinary_failure_once(self):
        n = self.n
        n.flex_idle_coverage = False
        self.assertFalse(self.choose())
        self.assertTrue(n._idle_plan_empty)
        n.flex_idle_coverage = True
        other = np.array([1., 3.5])
        self.assertIs(self.choose([other])[0], other)
        n.last_nav = 20.01
        self.assertFalse(self.choose())
        n.last_nav = 20.
        self.assertIs(self.choose()[0], self.xy)
        self.assertFalse(n._idle_plan_empty)
        self.assertTrue(n.blocked.blocks(self.xy))
        self.assertTrue(n._temp_blocked(self.xy, 24.))
        self.assertFalse(self.choose())
        n.event.assert_called_once()

    def test_timeout_outer_temp_ring_and_downstream_tier_veto(self):
        n = self.n
        n.blocked = BlockedZones(1.3, 1.15)
        n.blocked.add((4.5, 2.), 'timeout', now=8.)
        self.xy[0] = 3.25
        self.assertFalse(n.blocked.blocks(self.xy))
        n.tiers = NS(safe_hops=Mock(return_value=[]))
        self.assertFalse(self.choose())
        self.assertIs(n.tiers.safe_hops.call_args.args[-1][0], self.xy)

    def test_blocked_corridor_and_contact_segments(self):
        for hazard in ('near', 'across', 'escape', 'bumped', 'stuck', 'nav2_aborted', 'unknown',
                       'occupied', 'desk', 'cooldown', 'core', 'recent', 'missing_time', 'failed_twice'):
            with self.subTest(hazard=hazard):
                self.setUp()
                n = self.n
                if hazard in ('near', 'across'):
                    n.blocked.contacts.append((3.5 if hazard == 'near' else 2., 2.269))
                elif hazard == 'escape':
                    n.bumper_escape.record((1.22, 2.))
                elif hazard in ('bumped', 'stuck', 'nav2_aborted'):
                    n.blocked.add(self.xy, hazard, now=0.)
                elif hazard in ('unknown', 'occupied'):
                    self.free[40, 45] = -1 if hazard == 'unknown' else 100
                elif hazard == 'desk':
                    for _ in range(2):
                        n.raised.add([(2.2, 2., .8)])
                elif hazard == 'cooldown':
                    n._add_temp_goal_block(self.xy + .05, 22.)
                elif hazard == 'core':
                    self.xy[0] = 4.
                elif hazard == 'recent':
                    n.blocked.zone_times[n.blocked.zones[0]] = 23.
                elif hazard == 'missing_time':
                    n.blocked.zone_times.clear()
                else:
                    for _ in range(2):
                        n.blocked.fail_region(self.xy)
                self.assertFalse(self.choose())

    def test_stale_or_busy_or_before_departure(self):
        for attr, value in (('guard_radial', 'bad'), ('guard_radial', None), ('guard_radial', .23), ('guard_radial', math.nan),
                            ('_guard_at', 0.), ('odom_wall', 0.), ('odom_v', .1), ('goal', object()), ('_unlocated_bump', object()),
                            ('pending', True), ('rec', True), ('cancel_requested', True),
                            ('started', None), ('trail', Trail()), ('bumps', [[(1., 2.)]]),
                            ('_collision', None), ('_collision', NS(stamp=19.)), ('_collision', NS(stamp=25.)),
                            ('_pose', Mock(side_effect=demo.TransformException())), ('_arrival_priority', lambda: True)):
            with self.subTest(attr=attr):
                self.setUp()
                setattr(self.n, attr, value)
                self.assertFalse(self.choose())


class HopBounds(unittest.TestCase):
    def test_same_chords_events_probes_and_cache(self):
        rng = np.random.default_rng(43)
        centres = rng.uniform(-5, 5, (2400, 2))
        n = NS(event=Mock(), trail=NS(points=range(8)), now=lambda: 10., raised=RaisedLayer(),
               grid_info=lambda: (np.zeros((100, 100)), .1, (-5., -5., 0.)))
        n.raised.world_cells = lambda: centres
        t = Tiers.__new__(Tiers)
        t.tier, t.clearance, t._cell_version, t.max_z, t.starve_s, t.probe = 1, .23, None, 0., 0., None
        def go(enabled, robot, points):
            n.flex_hop_bounds = enabled
            n.event.reset_mock()
            t.next_probe, t.blocked_since, t._blocked = 0., None, False
            kept = t.safe_hops(n, robot, points)
            return [tuple(x) for x in kept], n.event.call_args_list, t._blocked
        for robot in ((0., 0.), (-5., -5.), (5.5, 5.5)):
            for point in [robot, *rng.uniform(-6, 6, (80, 2))]:
                self.assertEqual(go(False, robot, [point]), go(True, robot, [point]))
        centres[:] = (4., 4.)
        for delta in (0., 1e-9, -1e-9):
            centres[-1] = (.5, .23 + n.raised.cell / math.sqrt(2) + delta)
            n.raised.version += 1
            for points in ([(1., 0.)], [(1., 0.), (0., 1.)]):
                self.assertEqual(go(False, (0., 0.), points), go(True, (0., 0.), points))
        t.probe_limit = 1
        t.probe = lambda *args: [(0., 0.), (0., 4.), (4., 4.), (1., 0.)]
        self.assertEqual(go(False, (0., 0.), [(1., 0.)]), go(True, (0., 0.), [(1., 0.)]))
        self.assertEqual(len(t._centres), len(centres))
        self.assertEqual(n.event.call_args.kwargs['reason'], 'raised')


if __name__ == '__main__':
    unittest.main()
