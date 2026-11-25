"""Offline regression. Set IDLE_RETRACE_EVENTS to the field events.jsonl for full-prefix replay."""
from collections import deque
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from demo_autopilot import Autopilot, DemoAutopilot, v13


class IdleRetraceTest(unittest.TestCase):
    def setUp(self):
        # Run the real tick and final coverage filter. Replace ROS transport and planner outputs.
        n = self.node = object.__new__(DemoAutopilot)
        self.clock = 0.
        self.pose = (1.6843848320530728, 3.45818720377932, .025982764299485622)
        n.__dict__.update(
            started=0., limit=600., finished=False, hang_after=0, robot_offline_since=None,
            goal=None, pending=False, rec=None, cancel_requested=False, idle_sec=30., idle_max=4,
            idle_escapes=1, last_nav=0., _idle_pairs=deque(maxlen=3), _idle_zero_scan_at=None,
            _idle_plan_empty=False, odom_v=0., odom_w=0., retrace_enabled=True, recoveries=0,
            max_recoveries=4, step_timer=None, observe_until=0., furniture_dwell=None,
            perimeter_dwell=None, perimeter_guard_hold=False, _glance=None, perimeter=None,
            sweep_queue=[], local_views=deque(), pending_structures=deque(), batch=None,
            weak_holder=None, transit=None, tiers=None, abeam_glance=False, mac_view_goal=None,
            tracks={}, target_count=3, last_clock=-1., last_status=600., marker_reacquire=False,
            visited=[], observed=[], adaptive=True, need_scan=False, force_scan=False,
            arrival_budget=3., scan_dwell=1., face_coverage=False, goal_prefilter='none',
        )
        n.now = lambda: self.clock
        n._pose = lambda: self.pose
        n.robot = lambda: np.asarray(self.pose[:2])
        n.grid_info = lambda: (np.zeros((8, 8)), .05, (0., 0., 0.))
        n.measured = lambda label, fn: fn()
        n._robot_offline = n._nav_unavailable = lambda: False
        n._watch_dead_end = lambda: n._watch_idle(self.pose, self.clock)
        n._check_goal_request = n._start_perimeter = lambda: None
        n.trail = SimpleNamespace(length=lambda: 61.56)
        n.blocked = SimpleNamespace(filter=lambda out: out, zones=[])
        n._publish_blocked = Mock()
        n._in_room = lambda out: out
        n._off_raised = lambda out: out
        n._frontier_then_local = lambda *args: []
        n.visibility = SimpleNamespace(goals=lambda *args: [])
        n._start_recovery = Mock()
        self.coverage = self.enterContext(patch.object(v13, 'coverage_goals', return_value=[]))
        self.enterContext(patch.object(v13, 'frontier_goals'))
        self.events = self.enterContext(patch.object(Autopilot, 'event'))
        n._install_candidate_filter()
        self.at(0.)

    def at(self, stamp):
        self.clock = stamp
        self.node.odom_wall = self.node._guard_at = time.monotonic()

    def skip(self, stamp, rays=0):
        self.at(stamp)
        self.node.event('scan_skipped', novel_rays=rays)
        self.node.need_scan = False  # both native scan-skip branches clear this

    def plan(self, stamp):
        self.at(stamp)
        self.node.tick()

    def pair(self, stamp):
        self.skip(stamp)
        self.plan(stamp + .1)

    def test_no_goal_and_zero_rays_must_pair_and_span_time(self):
        n = self.node
        for stamp in (1., 4., 7., 10.):
            self.skip(stamp)
        self.plan(10.1)
        self.assertEqual(len(n._idle_pairs), 1)
        n.need_scan = False
        self.plan(11.5)  # another empty search, without a new scan
        self.assertFalse(n._idle_pairs)
        for stamp in (12., 14., 16.):
            self.skip(stamp, rays=2)
            self.plan(stamp + .1)
        self.assertFalse(n._idle_pairs)
        self.pair(18.)
        self.pair(20.)
        n._start_recovery.assert_not_called()
        self.pair(22.)
        n._start_recovery.assert_called_once_with('idle', self.pose, 22.1)
        self.assertEqual(n.idle_escapes, 2)

    def test_real_goal_and_mac_take_precedence(self):
        n = self.node
        self.pair(4.)
        self.pair(6.)
        self.skip(8.)
        n.mac_view_goal = SimpleNamespace(dispatch=lambda: True)
        self.plan(8.1)
        self.assertEqual(self.coverage.call_count, 2)
        n.event('mac_view_requested')
        self.assertFalse(n._idle_pairs)
        n.mac_view_goal = None
        self.coverage.return_value = [np.array([.5, .7])]
        client = SimpleNamespace(send_goal_async=Mock())
        n.near_sector = None
        n.action_kind = 'coverage'
        n._wrap_send(client)
        n.navigate = lambda xy, yaw, kind: client.send_goal_async(xy)
        self.pair(10.)
        self.assertIsNone(n._idle_zero_scan_at)
        n._start_recovery.assert_not_called()

    def test_busy_motion_staleness_and_limits(self):
        n = self.node
        for field, value in (
                ('goal', object()), ('pending', True), ('rec', {'phase': 'reverse'}),
                ('step_timer', object()), ('perimeter_guard_hold', True), ('force_scan', True),
                ('local_views', [1]), ('odom_v', .1), ('_guard_at', -100.), ('odom_wall', -100.),
                ('retrace_enabled', False), ('recoveries', n.max_recoveries), ('finished', True),
                ('tracks', {7: {'confirmed': False, 'stamps': [11.9]}}), ('limit', 12.)):
            with self.subTest(field=field):
                self.at(12.)
                n._idle_pairs.extend([(8., self.pose), (10., self.pose)])
                n._idle_zero_scan_at = 11.9
                with patch.object(n, field, value):
                    n._watch_idle(self.pose, 12., empty_plan=True)
                self.assertFalse(n._idle_pairs)
        for pose, stamp in (((2., 3.5, .026), 12.), ((*self.pose[:2], .3), 12.),
                            (self.pose, 9.), (self.pose, 16.)):
            n._idle_pairs.extend([(8., self.pose), (10., self.pose)])
            n._idle_zero_scan_at = 11.9
            n._watch_idle(pose, stamp, empty_plan=True)
            self.assertFalse(n._idle_pairs)
        for field, value in (('idle_sec', 0.), ('idle_max', 1), ('last_nav', 11.),
                             ('trail', SimpleNamespace(length=lambda: .29))):
            with self.subTest(field=field), patch.object(n, field, value):
                n._idle_pairs.extend([(8., self.pose), (10., self.pose)])
                n._idle_zero_scan_at = 11.9
                n._watch_idle(self.pose, 12., empty_plan=True)
                n._reset_idle_evidence()
        n._start_recovery.assert_not_called()

    def test_no_evidence_keeps_original_timer_and_first_relaxation(self):
        n = self.node
        n.idle_escapes = 0
        self.pair(10.)
        self.pair(12.)
        self.pair(14.)
        n._watch_idle(self.pose, 30.)
        self.assertEqual(n.idle_escapes, 1)
        self.assertTrue(n.force_scan)
        n._watch_idle(self.pose, 59.99)
        n._start_recovery.assert_not_called()
        n._watch_idle(self.pose, 60.)
        n._start_recovery.assert_called_once_with('idle', self.pose, 60.)

    def test_early_entry_uses_original_swept_reverse_handoff(self):
        n = self.node
        del n._start_recovery  # exercise the real recovery state machine, with transport captured
        target = (self.pose[0] - 1., self.pose[1])
        n.trail.back = lambda xy, distance: [target]
        n.reverse_max, n.retrace_distance = 1.2, 1.5
        n.guard_radial = .394
        n.bump_recoveries = n.unblocks = 0
        n.blocked.add = Mock()
        n._send_recovery = Mock()
        n.navigate = Mock()
        for stamp in (4., 6., 8.):
            self.pair(stamp)
        self.assertEqual((n.rec['phase'], n.rec['why'], n.recoveries), ('reverse', 'idle', 1))
        n.rec.update(first_reverse_ns=100, last_reverse_ns=150)
        n._on_reverse_veto(SimpleNamespace(sec=0, nanosec=120))
        n._recovery_tick()
        n._send_recovery.assert_called_once_with()  # zero command before switching authority
        n.navigate.assert_not_called()
        n._recovery_tick()
        self.assertEqual(n.navigate.call_args.args[::2], (target, 'recovery'))

    def test_field_195556(self):
        # Field lines 245-256. The last fallback return has no timestamp of its own.
        relax, original = 478.398532, 508.398354
        skips = [478.8243, 480.0240, 482.0240, 484.0252, 486.0307, 488.2281]
        route_times = [481.0319, 487.1251]
        if archive := os.environ.get('IDLE_RETRACE_EVENTS'):
            events = list(map(json.loads, Path(archive).read_text().splitlines()))
            start = next(e['time'] for e in events if e['event'] == 'started')
            ts = lambda e: e['time'] - start
            relax, original = [ts(e) for e in events if e['event'] == 'idle_escape'][:2]
            rows = [e for e in events if relax < ts(e) < relax + 10.]
            self.assertFalse(any(e['event'] in ('navigate', 'scan', 'mac_view_dispatched') for e in rows))
            skips = [ts(e) for e in rows if e['event'] == 'scan_skipped' and e['novel_rays'] == 0]
            routes = [e for e in rows if e['event'] == 'surface_route_plan']
            self.assertTrue(all(r['accepted'] == [] for r in routes))
            self.assertEqual(routes[0]['corner_diag']['pose'], routes[-1]['corner_diag']['pose'])
            self.pose = tuple(routes[0]['corner_diag']['pose'])
            route_times = list(map(ts, routes))
            motion = Path(archive).parents[1] / 'motion.json'
            if motion.exists():
                still = json.loads(motion.read_text())['20261123_195556']['longest_still']
                self.assertTrue(any(lo <= relax < original < hi for _, lo, hi in still))
        for latest in (False, True):
            n = self.node
            n.idle_escapes, n.last_nav = 1, relax
            n._reset_idle_evidence()
            n.observe_until = 0.
            n._start_recovery.reset_mock()
            for scan, following in zip(skips, skips[1:]):
                self.skip(scan)
                # v13 must exhaust its final planner to re-arm the next zero-ray scan.
                # A logged surface plan precedes the return of that same planner pass.
                lower = max([scan] + [t for t in route_times if scan < t < following])
                self.plan(following - .00001 if latest else lower + .00001)
                if n._start_recovery.called:
                    break
            n._start_recovery.assert_called_once()
            self.assertAlmostEqual(self.clock, 488.2281 if latest else 487.1251, places=3)
            self.assertGreater(original - self.clock, 20.16)


if __name__ == '__main__':
    unittest.main()
