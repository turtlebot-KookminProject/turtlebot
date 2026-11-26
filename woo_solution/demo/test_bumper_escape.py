"""Bumper reports, action cancellation and local departure without a running base."""
import math
import time
import unittest
from unittest.mock import Mock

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
        self.assertTrue(e.allowed((.01, .05))[0])
        self.assertFalse(e.allowed((.05, .05))[0])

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
