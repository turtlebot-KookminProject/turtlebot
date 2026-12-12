"""clean_rp40 v2 (2026-12-12): start escape and stall attribution.

Owner rule: no safety mechanism may hold or refuse the mission start or the first departure. Before the
robot has left its start pose, a start block escapes at once (no second abort, no suppression), the in-place
turn / short back-out may run down to 0.20 m radial clearance (rear check unchanged) and Nav2's costmap
robot_radius is shrunk to the 11/28 value until departure. Everything is off unless the v2 arm turns it on.
"""
import time
import unittest
from unittest import mock

from demo_autopilot import DemoAutopilot


def node(enabled=True, **kw):
    n = DemoAutopilot.__new__(DemoAutopilot)
    n.start_escape_enabled = enabled
    n.start_escape_radius_m = 0.175
    n.start_escape_restore_radius_m = 0.245
    n.start_escape_depart_m = 0.6
    n.start_escape_turn_min_radial_m = 0.20
    n.started, n.finished, n.limit = 0.0, False, 600.0
    n.guard_radial = 0.22
    n.events = []
    n.event = lambda name, **f: n.events.append((name, f))
    n.radius_calls = []
    n._set_costmap_radius = lambda r: n.radius_calls.append(r)
    n.__dict__.update(kw)
    return n


def dead_end_node(enabled, spot_fails=3):
    n = node(enabled)
    n.now = lambda: 50.0
    n._pose = lambda: (0.05, 0.0, 0.0)
    n.rec = None
    n.retrace_enabled = True
    n.instant_aborts = 1
    n.unblocks = 7                      # past the 6-unblock cooldown branch as well
    n.recovery_escape_v3 = True
    n._recent_spot_fails = lambda pose, now: [(0.0, 0.0, 45.0, None, "x")] * spot_fails
    n._add_recovery_block = mock.MagicMock()
    n._trim_virtual_near_robot = mock.MagicMock()
    n._start_recovery = mock.MagicMock()
    n._watch_progress = mock.MagicMock()
    n._watch_idle = mock.MagicMock()
    n._reset_idle_evidence = mock.MagicMock()
    n.bumper_escape = None
    n.visits = None
    n.trail = mock.MagicMock(length=lambda: 0.0)
    n.stuck = mock.MagicMock(stuck=lambda now, since: None)
    n.goal, n.pending, n.action_kind = None, False, None
    n.force_recovery_at, n.forced = 0, False
    n.recoveries, n.max_recoveries = 0, 3
    n.last_status = 0.0
    return n


class StartEscapeTest(unittest.TestCase):
    def test_off_by_default_changes_nothing(self):
        n = node(enabled=False)
        self.assertFalse(n._start_escape_active())
        self.assertFalse(n._start_escape_on_block("instant_abort"))
        self.assertEqual(n._escape_min_radial(0.25), 0.25)
        self.assertEqual(n._escape_min_radial(0.26), 0.26)
        n._start_escape_update((5.0, 0.0, 0.0))
        self.assertEqual((n.events, n.radius_calls), ([], []))

    def test_first_block_shrinks_footprint_once_and_relaxes_turn(self):
        n = node()
        n._start_escape_update((0.0, 0.0, 0.0))          # start pose
        self.assertTrue(n._start_escape_on_block("scan_abort"))
        self.assertTrue(n._start_escape_on_block("instant_abort"))
        self.assertEqual(n.radius_calls, [0.175])
        self.assertEqual([e[0] for e in n.events], ["start_escape_footprint"])
        self.assertEqual(n._escape_min_radial(0.25), 0.20)
        self.assertEqual(n._escape_min_radial(0.26), 0.20)

    def test_departure_restores_footprint_and_ends_relaxation(self):
        n = node()
        n._start_escape_update((0.0, 0.0, 0.0))
        n._start_escape_on_block("instant_abort")
        n._start_escape_update((0.3, 0.0, 0.0))
        self.assertTrue(n._start_escape_active())
        n._start_escape_update((0.61, 0.0, 0.0))
        self.assertFalse(n._start_escape_active())
        self.assertEqual(n.radius_calls, [0.175, 0.245])
        self.assertEqual(n._escape_min_radial(0.25), 0.25)
        self.assertFalse(n._start_escape_on_block("instant_abort"))
        self.assertEqual(n.radius_calls, [0.175, 0.245])

    def test_departure_without_block_never_touches_nav2(self):
        n = node()
        n._start_escape_update((0.0, 0.0, 0.0))
        n._start_escape_update((1.0, 0.0, 0.0))
        self.assertEqual(n.radius_calls, [])
        self.assertEqual(n.events[-1][0], "start_departed")

    def test_not_active_before_start_or_after_finish(self):
        self.assertFalse(node(started=None)._start_escape_active())
        self.assertFalse(node(finished=True)._start_escape_active())


class StartBlockedNeverSuppressedTest(unittest.TestCase):
    def test_old_rule_suppresses_after_three_spot_fails(self):
        n = dead_end_node(enabled=False)
        n.instant_aborts = 3
        n._watch_dead_end()
        n._start_recovery.assert_not_called()
        self.assertIn("start_blocked_suppressed", [e[0] for e in n.events])

    def test_old_rule_waits_for_second_abort(self):
        n = dead_end_node(enabled=False, spot_fails=0)
        n.unblocks = 0
        n._watch_dead_end()
        n._start_recovery.assert_not_called()

    def test_v2_escapes_on_first_abort_and_never_suppresses_before_departure(self):
        n = dead_end_node(enabled=True)
        n._start_escape_xy = (0.0, 0.0)
        n._watch_dead_end()
        n._start_recovery.assert_called_once()
        self.assertEqual(n._start_recovery.call_args[0][0], "start_blocked")
        names = [e[0] for e in n.events]
        self.assertNotIn("start_blocked_suppressed", names)
        self.assertIn("start_escape_footprint", names)
        self.assertEqual(n.radius_calls, [0.175])

    def test_v2_after_departure_uses_the_old_rule(self):
        n = dead_end_node(enabled=True)
        n._start_escape_xy, n._start_departed = (0.0, 0.0), True
        n.instant_aborts = 3
        n._watch_dead_end()
        n._start_recovery.assert_not_called()
        self.assertIn("start_blocked_suppressed", [e[0] for e in n.events])


class EscalatedReverseRadialTest(unittest.TestCase):
    def setUp(self):
        self.r = {}

    def _n(self, enabled):
        n = node(enabled)
        n._guard_at = time.monotonic()
        n.guard_rear = 0.40
        n.guard_radial = 0.22
        return n

    def test_reverse_refused_at_022_without_v2(self):
        self.assertFalse(self._n(False)._start_escalated_reverse(self.r, (0, 0, 0), 1.0))

    def test_reverse_allowed_at_022_before_departure_with_rear_check_kept(self):
        n = self._n(True)
        self.assertTrue(n._start_escalated_reverse(self.r, (0, 0, 0), 1.0))
        n2 = self._n(True)
        n2.guard_rear = 0.25                              # rear safety unchanged: still refused
        self.assertFalse(n2._start_escalated_reverse({}, (0, 0, 0), 1.0))


class TickProfileTest(unittest.TestCase):
    def test_long_tick_logs_measured_stages(self):
        n = node()
        n.timings = {"global_view_planning": [100.0], "tsp_planning": [5.0]}
        before = {k: len(v) for k, v in n.timings.items()}
        n.timings["global_view_planning"].append(1700.0)
        n.action_kind = "coverage"
        n._log_tick_profile(time.perf_counter() - 2.5, before)
        name, f = n.events[-1]
        self.assertEqual(name, "tick_profile")
        self.assertEqual(f["stages_ms"], {"global_view_planning": 1700.0})
        self.assertGreaterEqual(f["total_s"], 2.5)

    def test_short_tick_logs_nothing(self):
        n = node()
        n.timings = {}
        n._log_tick_profile(time.perf_counter(), {})
        self.assertEqual(n.events, [])


if __name__ == "__main__":
    unittest.main()
