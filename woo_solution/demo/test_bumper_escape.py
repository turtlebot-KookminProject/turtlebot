"""Bumper reports, action cancellation and local departure without a running base."""
import math
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from builtin_interfaces.msg import Time
from geometry_msgs.msg import PoseStamped, TransformStamped
from irobot_create_msgs.msg import HazardDetection, HazardDetectionVector
from nav_msgs.msg import OccupancyGrid, Path
from tf2_ros import TransformException

from blocked_zones import BlockedZones
from bumper_escape import BumperEscape, contact_bearing
from demo_autopilot import DemoAutopilot


def hazard(*sectors, sec=0):
    msg = HazardDetectionVector()
    msg.header.stamp.sec = sec
    for sector in sectors:
        d = HazardDetection(type=HazardDetection.BUMP)
        d.header.frame_id = sector
        msg.detections.append(d)
    return msg


def path(*coords, sec=99):
    msg = Path()
    msg.header.frame_id, msg.header.stamp.sec = 'map', sec
    for x, y in coords:
        p = PoseStamped()
        p.pose.position.x, p.pose.position.y = float(x), float(y)
        msg.poses.append(p)
    return msg


class BumperTests(unittest.TestCase):
    def setUp(self):
        n = self.n = DemoAutopilot.__new__(DemoAutopilot)
        n.bumper_escape = BumperEscape()
        n._pressed_sectors, n._bumper_seen = frozenset(), -math.inf
        n._bumper_cancel_hold, n._unlocated_bump = False, None
        n._pose = Mock(return_value=(0., 0., 0.))
        n.now = Mock(return_value=100.)
        n.last_bump, n.started, n.limit = -100., 10., 600.
        n.finished = n.fast_escape = n.pending = n.cancel_requested = False
        n.virtual = n.retrace_enabled = True
        n.goal = n.rec = n.batch = n.bump_walls = n.goal_xy = n.step_timer = n.map_msg = None
        n.bumps, n.sweep_queue = [], []
        n.event, n._send_recovery, n._publish_virtual = Mock(), Mock(), Mock()
        n._start_recovery, n._end_recovery, n._publish_blocked = Mock(), Mock(), Mock()
        n.bump_recoveries, n.guard_radial = 0, .35
        n.trail, n.blocked, n.tf = Mock(), Mock(), Mock()
        n.retrace_distance = 1.5

    def recovery(self, phase='reverse'):
        n = self.n
        n.rec = dict(phase=phase, why='bump', t0=99., phase_t=99., last_move=99.,
                     last_xy=(0., 0.), last_yaw=0., start=(0., 0.), i=0, wps=[], sent=False)
        return n.rec

    def test_side_sector_uses_contact_pose_and_short_wall(self):
        n = self.n
        tr = TransformStamped()
        tr.transform.translation.x, tr.transform.rotation.w = 1., 1.
        n.tf.lookup_transform.return_value = tr
        n._guard_at = time.monotonic()
        n.guard_state_raw = '{"front":1.5}'
        n._on_hazard(hazard('robot/bump_left', sec=99))
        x, y = next(iter(n.bumper_escape.hits))
        self.assertAlmostEqual(x, 1.11)
        self.assertAlmostEqual(y, .22 * math.sin(math.radians(60)))
        event = n.event.call_args.kwargs
        self.assertEqual((event['wall_half_m'], event['pose_source']), (.15, 'contact_stamp'))
        self.assertAlmostEqual(math.degrees(contact_bearing(hazard('bump_front_center',
                                                                  'bump_front_right').detections)), -15)
        self.assertEqual(contact_bearing(hazard('unknown').detections), 0.)

    def test_held_press_is_one_event_but_quick_recontact_widens_disk(self):
        n = self.n
        n.goal, n.sweep_queue = Mock(), ['old leg']
        n._on_hazard(hazard('bump_front_center'))
        n._on_hazard(hazard('bump_front_center'))
        self.assertEqual(len(n.bumps), 1)
        self.assertEqual(n.event.call_args.kwargs['wall_half_m'], .15)
        self.assertFalse(n.sweep_queue)
        n.goal.cancel_goal_async.assert_called_once()
        n._on_hazard(hazard())
        n.now.return_value += .2
        n._on_hazard(hazard('bump_front_center'))
        self.assertEqual(len(n.bumps), 2)
        self.assertEqual(n.bumper_escape.hits[(.22, 0.)], .40)
        n._on_hazard(hazard('bump_right'))
        self.assertEqual(len(n.bumper_escape.hits), 2)

    def test_pending_cancel_and_missing_pose_command_zero(self):
        n = self.n
        n.pending = True
        n._pose.side_effect = TransformException('missing')
        msg = hazard('bump_front_left')
        n._on_hazard(msg)
        self.assertIs(n._unlocated_bump, msg)
        self.assertTrue(n.cancel_requested)
        n._req_future = Mock()
        n._req_future.done.return_value = False
        self.assertFalse(n._check_goal_request())
        self.assertTrue(n.pending)
        self.recovery()['wps'] = [(-1., 0.)]
        n._recovery_tick()
        n._send_recovery.assert_called_with()
        n._start_recovery.assert_not_called()
        n._unlocated_bump = None
        n._pose.side_effect = None
        n._recovery_tick()
        n._send_recovery.assert_called_with()
        n.pending = False
        n._recovery_tick()
        self.assertLess(n._send_recovery.call_args.args[0], 0)

    def test_backoff_requires_contact_separation_and_preserves_reverse_guard(self):
        n = self.n
        n._on_hazard(hazard('bump_front_center'))
        n._pose.return_value = (-.15, 0., 0.)
        r = self.recovery()
        n._recovery_tick()
        self.assertEqual(r['phase'], 'retrace')
        n._end_recovery.assert_not_called()
        n._pose.return_value = (-.21, 0., 0.)
        r = self.recovery()
        n._recovery_tick()
        self.assertEqual(n._end_recovery.call_args.args[0], 'backed_off')
        r.update(sweep_veto=True, wps=[(-1., 0.)], phase='reverse')
        n._recovery_tick()
        n._send_recovery.assert_called_with()
        self.assertEqual(r['phase'], 'retrace')

    def test_retrace_path_ignores_already_travelled_part_of_edge(self):
        e = self.n.bumper_escape
        e.record((.22, 0.))
        e.update((-.04, 0.))
        self.assertFalse(e.path_conflict([(0., 0.), (-.20, 0.), (-.8, 0.)]))
        self.assertTrue(e.path_conflict([(0., 0.), (-.20, 0.), (.22, 0.)]))

    def test_outward_path_tolerates_small_start_pose_difference(self):
        e = self.n.bumper_escape
        e.record((-.290278, .096101))
        e.update((-.094, .002))
        self.assertFalse(e.path_conflict([(-.106, .005), (-.13, -.05), (-.13, -.87)]))
        self.assertTrue(e.path_conflict([(-.106, .005), (-.13, -.05), (-.29, .096)]))
        e.update((-.06, .002))
        self.assertTrue(e.path_conflict([(-.106, .005), (-.13, -.05), (-.13, -.87)]))

    def test_actual_rear_direction_checked_even_for_outward_breadcrumb(self):
        n = self.n
        n._on_hazard(hazard('bump_front_center'))
        n._pose.return_value = (0., 0., math.pi)
        n.guard_radial = .25
        r = self.recovery()
        r['wps'] = [(-.8, 0.)]
        n._recovery_tick()
        self.assertEqual(r['phase'], 'retrace')
        n._send_recovery.assert_called_with()

    def test_return_goals_and_curved_path_checked_until_physically_clear(self):
        n = self.n
        n._on_hazard(hazard('bump_front_center'))
        n._pose.return_value = (-.35, 0., 0.)
        e = n.bumper_escape
        e.update(n._pose())
        for kind in ('explore', 'coverage', 'approach', 'structure_view', 'recovery'):
            n.navigate((.8, 0.), 0., kind)
            self.assertEqual(n.event.call_args.args[0], 'bumper_reentry_skipped')
        n.goal, n.goal_xy, n.action_kind, n.action_start = Mock(), (-.35, 1.), 'approach', 98.
        safe = path((-.35, 0.), n.goal_xy)
        bent = path((-.35, 0.), (.22, 0.), n.goal_xy)
        n._check_bumper_path(safe)
        n._check_bumper_path(path((-.35, 0.), (.22, 0.), (.9, .9)))
        n._check_bumper_path(path((-.35, 0.), (.22, 0.), n.goal_xy, sec=97))
        n.goal.cancel_goal_async.assert_not_called()
        n._check_bumper_path(bent)
        n.goal.cancel_goal_async.assert_called_once()
        self.assertFalse(e.allowed(n.goal_xy)[0])
        self.assertTrue(e.allowed((-.9, -.5))[0])
        e.update((-.80, 0.))
        self.assertFalse(e.hits)
        self.assertTrue(e.allowed(n.goal_xy)[0])

    def test_second_impact_during_retrace_selects_a_different_way_out(self):
        n = self.n
        n._on_hazard(hazard('bump_front_center'))
        n._on_hazard(hazard())
        r = self.recovery('retrace')
        r['sent'] = True
        n.goal, n.action_kind = Mock(), 'recovery'
        n._on_hazard(hazard('bump_front_left'))
        n._recovery_tick()
        n.goal.cancel_goal_async.assert_called_once()
        n.trail.back.assert_not_called()
        n.goal = None
        n._on_hazard(hazard())
        n.trail.back.return_value = [(.9, 0.)]
        n.map_msg, n.reposition_turn_radius = object(), .175
        n.grid_info = Mock(return_value=(None, .05, (0., 0., 0.)))
        n._reposition_spot = Mock(return_value=((-.65, -.25), .55))
        n.navigate = Mock()
        n._recovery_tick()
        n._reposition_spot.assert_called_once()
        self.assertEqual(n.navigate.call_args.args[0], (-.65, -.25))
        self.assertTrue(n.navigate.call_args.kwargs['position_only'])
        self.assertTrue(r['sent'])
        self.assertIsNone(r.get('contact_interrupt'))

    def test_real_map_selects_and_dispatches_clear_alternative(self):
        n = self.n
        n._on_hazard(hazard('bump_front_center'))
        n._on_hazard(hazard())
        n.trail.back.return_value = [(.9, 0.)]
        self.recovery('retrace')
        grid = np.zeros((100, 100), dtype=np.int8)
        origin = (-2.5, -2.5, 0.)
        msg = n.local_costmap = n.map_msg = OccupancyGrid()
        msg.header.frame_id, msg.header.stamp.sec = 'map', 100
        msg.info.width = msg.info.height = 100
        msg.info.resolution, msg.info.origin.orientation.w = .05, 1.
        msg.info.origin.position.x, msg.info.origin.position.y = origin[:2]
        msg.data = grid.ravel().tolist()
        n.grid_info = lambda: (grid, .05, origin)
        n.reposition_turn_radius, n.scan_clearance, n.virtual_clearance = .175, .3, .3
        n.map_version, n._clear_cache, n.room_ring_pts = 1, None, []
        n.room_scope, n.room_reg, n.room, n.raised = 'all', None, None, None
        n.blocked = BlockedZones()
        n.blocked.add((0., 0.), 'stuck')
        n._idle_pairs, n.plan = [], {}
        n._strike_at = n.perimeter_choice = n.surface_route = n.pull_choice = None
        n.furniture_choice = None
        n.face_coverage = n.face_views = n.adaptive = n.marker_reacquire = False
        n.transit_tree = 'navigate_transit.xml'
        n._publish_plan, n.send, n.nav, n.get_clock = Mock(), Mock(), object(), Mock()
        n.get_clock.return_value.now.return_value.to_msg.return_value = Time()
        n._recovery_tick()
        n.send.assert_called_once()
        goal, kind = n.send.call_args.args[1:3]
        xy = (goal.pose.pose.position.x, goal.pose.pose.position.y)
        self.assertEqual((kind, goal.behavior_tree), ('recovery', n.transit_tree))
        self.assertFalse(n.blocked.blocks(xy))
        self.assertTrue(n.bumper_escape.allowed(xy)[0])
        self.assertGreaterEqual(math.dist((0., 0.), xy), .8)

    def test_no_fallback_with_stale_costmap_and_no_new_goal_at_deadline(self):
        n = self.n
        n._on_hazard(hazard('bump_left'))
        n._on_hazard(hazard())
        self.recovery('retrace')
        n.map_msg, n.reposition_turn_radius, n.local_costmap = object(), .175, None
        n.grid_info = Mock(return_value=(None, .05, (0., 0., 0.)))
        n.trail.back.return_value = []
        n._reposition_spot = Mock(return_value=None)
        n.navigate = Mock()
        n._recovery_tick()
        n.navigate.assert_not_called()
        self.assertEqual(n._end_recovery.call_args.args[0], 'no_clear_departure')
        n.now.return_value = n.started + n.limit
        n._on_hazard(hazard('bump_right'))
        self.assertEqual(len(n.bumps), 1)

    def test_lateral_escape_grid_step_from_inside_disk_not_falsely_cancelled(self):
        e = self.n.bumper_escape
        e.record((.22, 0.))
        e.update((0., 0.))
        # Lateral 5 cm grid step sideways from hit is allowed; stepping >= 2 cm inward is still blocked.
        self.assertFalse(e.crosses((0., 0.), (.01, .05)))
        self.assertTrue(e.crosses((0., 0.), (.05, .05)))
        self.assertFalse(e.path_conflict([(0., 0.), (.01, .05), (-.40, .20)]))

    def test_failed_bumper_recovery_waypoint_is_rejected_for_next_retry(self):
        n = self.n
        n._on_hazard(hazard('bump_front_center'))
        n._on_hazard(hazard())
        r = self.recovery('retrace')
        n.trail.back.return_value = []
        n.map_msg, n.reposition_turn_radius = object(), .175
        n.grid_info = Mock(return_value=(None, .05, (0., 0., 0.)))
        first, second = (.303, -.530), (-.45, -.40)
        n._reposition_spot = Mock(return_value=(first, .48))
        n.navigate = Mock()
        n._recovery_tick()
        self.assertEqual(r['target'], first)
        r['nav_status'] = 6
        n._recovery_tick()
        self.assertIn(first, n.bumper_escape.rejected_goals)
        self.assertEqual(n._end_recovery.call_args.args[0], 'nav_status_6')
        self.assertFalse(n.bumper_escape.allowed(first)[0])
        self.assertTrue(n.bumper_escape.allowed(second)[0])

    def test_visible_obstacle_bump_and_far_goal_never_add_blocked_zone(self):
        n = self.n
        n._guard_at = time.monotonic()
        n.guard_state_raw = '{"front": 0.227}'
        n.goal, n.goal_xy, n.action_kind = Mock(), (4.0, 0.0), 'coverage'
        n._on_hazard(hazard('bump_front_right'))
        n.blocked.add.assert_not_called()

    def test_failed_trail_recovery_immediately_switches_to_reposition_spot(self):
        n = self.n
        n._on_hazard(hazard('bump_front_center'))
        n._on_hazard(hazard())
        r = self.recovery('retrace')
        n.trail.back.return_value = [(-1.0, 0.0)]
        n.map_msg, n.reposition_turn_radius = object(), .175
        n.grid_info = Mock(return_value=(None, .05, (0., 0., 0.)))
        n._reposition_spot = Mock(return_value=((-.40, .60), .55))
        n._trim_virtual_near_robot = Mock()
        n.navigate = Mock()
        n._recovery_tick()
        self.assertEqual(r['target'], (-1.0, 0.0))
        self.assertEqual(r['target_source'], 'trail')
        r['nav_status'] = 6
        n._recovery_tick()
        n._end_recovery.assert_not_called()
        n._trim_virtual_near_robot.assert_called_once()
        self.assertTrue(r['prefer_reposition'])
        self.assertFalse(r['sent'])
        n._recovery_tick()
        n._reposition_spot.assert_called_once()
        self.assertEqual(r['target'], (-.40, .60))
        self.assertEqual(r['target_source'], 'reposition')

    def test_trail_path_cancel_switches_to_reposition_spot(self):
        n = self.n
        n._on_hazard(hazard('bump_front_center'))
        n._on_hazard(hazard())
        r = self.recovery('retrace')
        r.update(sent=True, target=(-1.0, 0.0), target_source='trail', contact_interrupt='path')
        n.trail.back.return_value = [(-1.0, 0.0)]
        n.map_msg, n.reposition_turn_radius = object(), .175
        n.grid_info = Mock(return_value=(None, .05, (0., 0., 0.)))
        n._reposition_spot = Mock(return_value=((-.45, -.55), .52))
        n.navigate = Mock()
        n._recovery_tick()
        n._reposition_spot.assert_called_once()
        self.assertEqual(r['target'], (-.45, -.55))
        self.assertEqual(r['target_source'], 'reposition')

    def test_reverse_no_progress_handoffs_after_2_5s(self):
        n = self.n
        n._on_hazard(hazard('bump_front_center'))
        n._on_hazard(hazard())
        r = self.recovery('reverse')
        r['wps'] = [(-1.0, 0.0)]
        n.now.return_value = 102.6
        n._recovery_tick()
        self.assertEqual(r['phase'], 'retrace')

    def test_backup_limit_hazard_triggers_immediate_retrace_reposition(self):
        n = self.n
        n._on_hazard(hazard('bump_front_center'))
        n._on_hazard(hazard())
        r = self.recovery('reverse')
        r['wps'] = [(-1.0, 0.0)]
        limit_msg = HazardDetectionVector()
        limit_msg.header.stamp.sec = 100
        det = HazardDetection(type=HazardDetection.BACKUP_LIMIT)
        det.header.frame_id = 'base_link'
        limit_msg.detections.append(det)
        # Verify _on_wired_hazard records BACKUP_LIMIT without triggering a false bump
        n.odom_wall = time.monotonic()
        n._odom_source_s = 100.0
        n._on_wired_hazard(limit_msg)
        self.assertEqual(len(n.bumps), 1)
        self.assertEqual(n._backup_limited_at, 100.0)
        n.now.return_value = 100.5
        n._recovery_tick()
        self.assertEqual(r['phase'], 'retrace')
        self.assertTrue(r.get('prefer_reposition'))
        rev_events = [c for c in n.event.call_args_list if c.args and c.args[0] == 'recovery_reversed']
        self.assertTrue(rev_events)
        self.assertTrue(rev_events[-1].kwargs.get('backup_limit'))

    def _setup_result_node(self, radial=0.75):
        from retrace import StuckMonitor
        n = self.n
        n.action_kind = 'explore'
        n.action_start = 98.0
        n.action_timeout = 45.0
        n.follow_path_handoff = None
        n.perimeter_goal = None
        n.perimeter_scan = False
        n.perimeter = None
        n.prog_cancelled = False
        n.goal_start_xy = (0.0, 0.0)
        n.goal_xy = (-12.0, -2.5)
        n._robot_offline = Mock(return_value=False)
        n.pulls = SimpleNamespace(active=None, finished=lambda *a, **kw: None)
        n.instant_aborts = 0
        n.stuck = StuckMonitor(0.30, 2, 20.0)
        n.blocked = BlockedZones()
        n.trail = SimpleNamespace(points=[(0.0, 0.0)])
        n.visits = None
        n.force_scan = False
        n.need_scan = False
        n.transit = None
        n.weak_holder = None
        n._surface_route_result = Mock(return_value=False)
        n.furniture_goal = None
        n.face_goal = False
        n.scan_policy = 'sector'
        n.scan_dwell = 0.75
        n.strike_limit = 0
        n.repos_max = 6
        n.scan_repositions = 0
        n.reposition_turn_radius = 0.0
        n.local_costmap = None
        n.guard_radial = radial
        n._guard_at = time.monotonic()
        return n

    def test_open_space_fast_abort_blocks_goal_without_start_blocked(self):
        n = self._setup_result_node(radial=0.75)
        future = SimpleNamespace(result=lambda: SimpleNamespace(status=6, result=SimpleNamespace(error_code=200)))
        with patch('autopilot_package.autopilot.Autopilot.result', return_value=None):
            n.result(future)
        self.assertEqual(n.instant_aborts, 0)
        self.assertEqual(n.stuck.failures, 0)
        self.assertEqual(len(n.blocked.zones), 1)
        self.assertTrue(n.blocked.blocks((-12.0, -2.5)))
        bz = [c for c in n.event.call_args_list if c.args and c.args[0] == 'blocked_zone']
        self.assertTrue(bz and bz[-1].kwargs.get('open_spot_plan_fail') is True)

    def test_blocked_spot_fast_abort_triggers_instant_abort(self):
        for radial, code in ((0.25, 200), (0.75, 205), (0.75, 209)):
            n = self._setup_result_node(radial=radial)
            future = SimpleNamespace(result=lambda code=code: SimpleNamespace(
                status=6, result=SimpleNamespace(error_code=code)))
            with patch('autopilot_package.autopilot.Autopilot.result', return_value=None):
                n.result(future)
            self.assertEqual(n.instant_aborts, 1)
            self.assertEqual(len(n.blocked.zones), 0)

    def test_small_shift_rpp_abort_far_from_goal_is_instant_abort(self):
        for moved, radial, code in ((0.17, 0.25, 200), (0.06, 0.38, 104)):
            n = self._setup_result_node(radial=radial)
            n._pose = Mock(return_value=(moved, 0.0, 0.0))
            n.action_start = 94.0
            future = SimpleNamespace(result=lambda code=code: SimpleNamespace(
                status=6, result=SimpleNamespace(error_code=code)))
            with patch('autopilot_package.autopilot.Autopilot.result', return_value=None):
                n.result(future)
            self.assertEqual(n.instant_aborts, 1)
            self.assertEqual(len(n.blocked.zones), 0)

    def test_mid_transit_controller_abort_skips_far_blocked_zone(self):
        n = self._setup_result_node(radial=0.35)
        n._pose = Mock(return_value=(-4.0, 0.0, 0.0))
        n.action_start = 79.5
        future = SimpleNamespace(result=lambda: SimpleNamespace(
            status=6, result=SimpleNamespace(error_code=104)))
        with patch('autopilot_package.autopilot.Autopilot.result', return_value=None):
            n.result(future)
        self.assertEqual(n.instant_aborts, 0)
        self.assertEqual(n.stuck.failures, 1)
        self.assertEqual(len(n.blocked.zones), 0)
        skipped = [c for c in n.event.call_args_list if c.args and c.args[0] == 'blocked_zone_skipped']
        self.assertTrue(skipped and skipped[-1].kwargs.get('reason') == 'controller_mid_transit')

    def test_start_blocked_recovery_adds_no_stuck_zone_while_repeated_failures_does(self):
        from retrace import StuckMonitor
        n = self.n
        del n._start_recovery
        n.blocked = BlockedZones()
        n.trail = SimpleNamespace(back=Mock(return_value=[]), length=Mock(return_value=5.0))
        n.stuck = StuckMonitor(0.30, 2, 20.0)
        n.reverse_max = 0.4
        n.recoveries = n.bump_recoveries = n.unblocks = 0
        n._reset_idle_evidence = Mock()
        n._end_furniture_dwell = Mock()
        n._end_perimeter_dwell = Mock()
        n._start_recovery('start_blocked', (1.0, 2.0, 0.0), 100.0)
        self.assertEqual(len(n.blocked.zones), 0)
        n._start_recovery('repeated_failures', (1.0, 2.0, 0.0), 110.0)
        self.assertEqual(len(n.blocked.zones), 1)
        self.assertEqual(n.blocked.zones[0][2], 'stuck')

    def test_multi_sector_contact_debounce_keeps_bump_reverse_active(self):
        n = self.n
        n._on_hazard(hazard('bump_left'))
        r = self.recovery('reverse')
        r['wps'] = [(-1.0, 0.0)]
        r['contact_interrupt'] = 'contact'
        n.now.return_value = 99.1
        n._recovery_tick()
        self.assertEqual(r['phase'], 'reverse')
        self.assertLess(n._send_recovery.call_args.args[0], 0)

    def test_watch_progress_allows_active_detour_and_cancels_when_stalled(self):
        from collections import deque
        from retrace import StuckMonitor
        n = self.n
        n.progress_timeout = 30.0
        n.progress_gain = 0.25
        n.goal, n.action_kind = object(), 'explore'
        n.goal_xy, n.goal_start_xy = (-10.8, -2.0), (0.0, 0.0)
        n.prog_best = n.prog_t = None
        n.prog_cancelled = False
        n._prog_hist = deque()
        n.blocked = BlockedZones()
        n.trail = SimpleNamespace(points=[])
        n.no_progress = 0
        n.stuck = StuckMonitor(0.30, 2, 20.0)
        n.cancel = Mock()
        t0 = 100.0
        n.action_start = t0
        # Robot moves closer initially (d=4.44 m), then smoothly detours laterally >=0.8 m per 10s
        n._watch_progress((-6.5, -1.0, 0.0), t0)
        n.prog_best, n.prog_t = 4.44, t0
        for step in range(1, 35):
            # Active tangential detour: speed ~0.23 m/s while distance slowly increases
            n._watch_progress((-6.5 - 0.15 * step, -1.0 + 0.18 * step, 0.0), t0 + float(step))
        self.assertFalse(n.prog_cancelled)
        n.cancel.assert_not_called()
        # Now robot actually stops moving for 12s while still past progress_timeout
        px, py = n._prog_hist[-1][1], n._prog_hist[-1][2]
        for dt_s in range(35, 48):
            n._watch_progress((px + 0.01, py, 0.0), t0 + float(dt_s))
        self.assertTrue(n.prog_cancelled)
        n.cancel.assert_called_once()
        self.assertEqual(len(n.blocked.zones), 1)
        self.assertEqual(n.blocked.zones[-1][2], 'no_progress')

    def test_watch_dead_end_cooldown_gates_extra_start_blocked_recoveries(self):
        from retrace import StuckMonitor
        n = self.n
        n.retrace_enabled = True
        n.bumper_escape = None
        n.force_recovery_at = 0.0
        n.forced = False
        n.recoveries = 0
        n.max_recoveries = 10
        n.unblocks = 6
        n.instant_aborts = 2
        n.started = 0.0
        n.limit = 600.0
        n.trail = SimpleNamespace(add=Mock(), length=Mock(return_value=1.0))
        n.stuck = StuckMonitor(0.30, 2, 20.0)
        n.stuck.update = Mock()
        n.stuck.stuck = Mock(return_value=None)
        n._watch_progress = Mock()
        n._watch_idle = Mock()
        n._trim_virtual_near_robot = Mock()
        n._start_recovery = Mock()
        n._last_start_blocked_time = 100.0

        # Before 3 aborts or within 20s cooldown: no extra recovery loop.
        n.now.return_value = 110.0
        n._watch_dead_end()
        n._start_recovery.assert_not_called()
        n.instant_aborts = 3
        n._watch_dead_end()
        n._start_recovery.assert_not_called()
        self.assertEqual(n.instant_aborts, 3)

        # After 20s cooldown with >= 3 instant aborts: fires once and resets counter.
        n.now.return_value = 120.5
        n._watch_dead_end()
        n._start_recovery.assert_called_once_with('start_blocked', (0.0, 0.0, 0.0), 120.5)
        self.assertEqual(n.instant_aborts, 0)

    def test_tight_reverse_blocks_on_fresh_rear_lidar_clearance(self):
        n = self.n
        n.guard_radial = 0.22
        n.guard_rear = 0.24
        n._guard_at = time.monotonic()
        r = self.recovery('reverse')
        r['why'] = 'start_blocked'
        r['wps'] = [(-1.0, 0.0)]
        n._recovery_tick()
        n._send_recovery.assert_called_with()
        self.assertEqual(r['phase'], 'retrace')
        rear_events = [c for c in n.event.call_args_list if c.args and c.args[0] == 'recovery_rear_blocked']
        self.assertEqual(len(rear_events), 1)
        self.assertEqual(rear_events[0].kwargs['rear'], 0.24)

    def test_tight_reverse_caps_distance_before_retrace(self):
        n = self.n
        n.guard_radial = 0.22
        n.guard_rear = 0.80
        n._guard_at = time.monotonic()
        n._pose.return_value = (-0.36, 0.0, 0.0)
        r = self.recovery('reverse')
        r['why'] = 'start_blocked'
        r['wps'] = [(-1.0, 0.0)]
        n._recovery_tick()
        n._send_recovery.assert_called_with()
        self.assertEqual(r['phase'], 'retrace')
        rev_events = [c for c in n.event.call_args_list if c.args and c.args[0] == 'recovery_reversed']
        self.assertEqual(len(rev_events), 1)

    def test_rear_blocked_nudges_forward_when_front_clear_and_retraces_on_second_block(self):
        n = self.n
        n.guard_radial = 0.22
        n.guard_rear = 0.24
        n.guard_front = 0.50
        n._guard_at = time.monotonic()
        r = self.recovery('reverse')
        r['why'] = 'start_blocked'
        r['wps'] = [(-1.0, 0.0)]

        # First rear block with clear front (>= 0.35 m) transitions to nudge_forward once.
        n._recovery_tick()
        self.assertEqual(r['phase'], 'nudge_forward')
        self.assertTrue(r['nudged_forward'])
        rear_events = [c for c in n.event.call_args_list if c.args and c.args[0] == 'recovery_rear_blocked']
        self.assertEqual(rear_events[-1].kwargs['action'], 'nudge_forward')

        # Drives forward slowly at 0.06 m/s while distance < 0.22 m and front >= 0.30 m,
        # then stops and moves to retrace once moved >= 0.22 m.
        n._recovery_tick()
        n._send_recovery.assert_called_with(0.06, 0.0)
        n._pose.return_value = (0.23, 0.0, 0.0)
        n.now.return_value = 101.0
        n._recovery_tick()
        n._send_recovery.assert_called_with()
        self.assertEqual(r['phase'], 'retrace')
        nudge_events = [c for c in n.event.call_args_list if c.args and c.args[0] == 'recovery_forward_nudge']
        self.assertEqual(len(nudge_events), 1)
        self.assertEqual(nudge_events[0].kwargs['moved_m'], 0.23)

        # Stopping early when front clearance drops below 0.30 m, and skipping second nudge when already nudged.
        r2 = self.recovery('reverse')
        r2['t0'] = r2['phase_t'] = r2['last_move'] = 109.5
        r2['why'] = 'start_blocked'
        r2['wps'] = [(-1.0, 0.0)]
        n._pose.return_value = (0.0, 0.0, 0.0)
        n.guard_front = 0.40
        n.now.return_value = 110.0
        n._recovery_tick()
        self.assertEqual(r2['phase'], 'nudge_forward')

        n.guard_front = 0.25
        n.now.return_value = 110.5
        n._recovery_tick()
        self.assertEqual(r2['phase'], 'retrace')

        r2['phase'], r2['phase_t'], r2['last_move'] = 'reverse', 111.0, 111.0
        n.guard_front = 0.50
        n.now.return_value = 111.5
        n._recovery_tick()
        self.assertEqual(r2['phase'], 'retrace')
        rear_events = [c for c in n.event.call_args_list if c.args and c.args[0] == 'recovery_rear_blocked']
        self.assertEqual(rear_events[-1].kwargs['action'], 'retrace')
