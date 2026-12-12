"""v3.2 bump quick escape (2026-12-12, field runs 1128/1212): a bump is answered by an in-place turn away from
every recorded contact plus a short forward drive (existing open_sector phase), never by a reverse. Field
evidence: after each bump the Create 3 bump reflex re-armed its backup limit and every later reverse command
was refused (run 144441: 3.0 s of reverse commands, odom 0), then Nav2 escape goals aborted from inside the
bump exclusion. bump_quick_escape defaults to False and then changes nothing.
"""
import math
import time
import unittest
from types import SimpleNamespace
from unittest import mock

from bumper_escape import BumperEscape
from demo_autopilot import DemoAutopilot

NOW = 100.0


def scan(ranges=None):
    n = 360
    return SimpleNamespace(ranges=list(ranges) if ranges is not None else [3.0] * n,
                           angle_min=-math.pi, angle_increment=2 * math.pi / n,
                           range_min=0.12, range_max=12.0, header=SimpleNamespace(frame_id="base_link"))


def node(quick=True, radial=0.50, contact_deg=-60.0, scan_msg=None):
    n = DemoAutopilot.__new__(DemoAutopilot)
    n.bump_quick_escape, n.bump_quick_drive_m, n.bump_quick_speed = quick, 0.35, 0.12
    n.recovery_escape_v2 = n.recovery_escape_v3 = True
    n.start_escape_enabled = False
    n.started, n.finished, n.limit = 0.0, False, 600.0
    n.now = lambda: NOW
    n.pose = (0.0, 0.0, 0.0)
    n._pose = lambda: n.pose
    n.guard_radial, n.guard_front, n.guard_rear = radial, 2.0, 0.10
    n._guard_at = time.monotonic()
    n._latest_scan, n._latest_scan_t = (scan_msg or scan()), NOW
    n._collision = None
    n.bumper_escape = BumperEscape()
    c = math.radians(contact_deg)
    n.bumper_escape.update(n.pose)
    n._last_bump_hit = (0.22 * math.cos(c), 0.22 * math.sin(c))
    n.bumper_escape.record(n._last_bump_hit)
    n._pressed_sectors, n._bumper_seen = frozenset({"bump_right"}), NOW
    n._bumper_cancel_hold, n._unlocated_bump = False, None
    n.follow_path_handoff = None
    n.events = []
    n.event = lambda name, **f: n.events.append((name, f))
    n._send_recovery = mock.MagicMock()
    n._end_recovery = mock.MagicMock()
    n._finish_open_sector_fail = mock.MagicMock()
    # _start_recovery collaborators
    n._reset_idle_evidence = mock.MagicMock()
    n.transit = n.weak_holder = None
    n._end_furniture_dwell = mock.MagicMock()
    n._end_perimeter_dwell = mock.MagicMock()
    n.sweep_queue = []
    n.bump_recoveries = n.unblocks = n.recoveries = 0
    n.goal, n.pending, n.cancel_requested = None, False, False
    n.trail = mock.MagicMock()
    n.trail.back.return_value = [(-0.2, 0.0), (-0.4, 0.0)]
    n.trail.length.return_value = 5.0
    n.reverse_max, n.retrace_distance = 1.2, 1.5
    n.map_msg, n.reposition_turn_radius = None, 0.0
    n._recent_spot_fails = lambda pose, now: []
    n.blocked = mock.MagicMock()
    return n


def names(n):
    return [e[0] for e in n.events]


def ang(a):
    return abs(math.remainder(a, 2 * math.pi))


class BumpQuickStartTest(unittest.TestCase):
    def test_off_keeps_the_reverse_recovery(self):
        n = node(quick=False)
        n._start_recovery("bump", n.pose, NOW)
        self.assertEqual(n.rec["phase"], "reverse")
        self.assertNotIn("quick", n.rec)
        self.assertEqual(names(n), ["recovery_start"])

    def test_bump_turns_away_from_the_contact_at_once(self):
        n = node()                                     # field 144441: contact -60 deg, LiDAR-invisible obstacle
        n._start_recovery("bump", n.pose, NOW)
        r = n.rec
        self.assertEqual((r["phase"], r["open_sub"], r["quick"]), ("open_sector", "turn", True))
        contact = math.radians(-60.0)
        self.assertGreaterEqual(ang(r["escape_yaw"] - contact), math.radians(94.5))
        self.assertGreater(math.remainder(r["escape_yaw"], 2 * math.pi), 0.0)   # turns left, away from the right
        self.assertLessEqual(ang(r["escape_yaw"]), math.radians(60.0))          # short turn, not a U-turn
        self.assertEqual(names(n), ["recovery_start", "bump_quick_escape"])

    def test_front_contact_never_drives_back_into_it(self):
        n = node(contact_deg=0.0)
        n._start_recovery("bump", n.pose, NOW)
        self.assertGreaterEqual(ang(n.rec["escape_yaw"]), math.radians(94.5))

    def test_other_recoveries_unchanged(self):
        n = node()
        n._start_recovery("start_blocked", n.pose, NOW)
        self.assertEqual(n.rec["phase"], "reverse")
        self.assertNotIn("bump_quick_escape", names(n))

    def test_falls_back_to_existing_recovery(self):
        tight = node(radial=0.20)
        tight._start_recovery("bump", tight.pose, NOW)
        blocked = node(scan_msg=scan([0.30] * 360))
        blocked._start_recovery("bump", blocked.pose, NOW)
        no_v3 = node()
        no_v3.recovery_escape_v3 = False
        no_v3._start_recovery("bump", no_v3.pose, NOW)
        for n, reason in ((tight, "tight"), (blocked, "no_open_sector"), (no_v3, "needs_bumper_escape_v3")):
            self.assertEqual(n.rec["phase"], "reverse")
            self.assertFalse(n.rec.get("quick"))
            self.assertEqual(n.events[-1], ("bump_quick_skipped", mock.ANY))
            self.assertEqual(n.events[-1][1]["reason"], reason)


class BumpQuickTickTest(unittest.TestCase):
    def started(self, **kw):
        n = node(**kw)
        n._start_recovery("bump", n.pose, NOW)
        n.events.clear()
        return n

    def test_turn_runs_while_the_left_contact_is_still_pressed(self):
        n = self.started()
        n._recovery_tick()
        n._end_recovery.assert_not_called()
        v, w = n._send_recovery.call_args.args
        self.assertEqual(v, 0.0)
        self.assertGreater(w, 0.0)

    def test_without_quick_a_pressed_bumper_ends_open_sector(self):
        n = self.started()
        n.rec["quick"] = False
        n._recovery_tick()
        self.assertEqual(n._end_recovery.call_args.args[0], "open_sector_bumped")

    def test_second_event_of_the_same_contact_re_aims_instead_of_nav2_handoff(self):
        n = self.started()
        # field 144441: a -30 deg event 6 ms after the -60 deg one; BumperEscape merges the two into one disk
        n._last_bump_hit = (0.22 * math.cos(math.radians(-30)), 0.22 * math.sin(math.radians(-30)))
        n.bumper_escape.record(n._last_bump_hit)
        self.assertEqual(len(n.bumper_escape.hits), 1)
        n.rec["contact_interrupt"] = "contact"
        n._recovery_tick()
        self.assertEqual((n.rec["phase"], n.rec["quick_n"]), ("open_sector", 2))
        self.assertNotIn("bumper_retrace_handoff", names(n))
        self.assertGreaterEqual(ang(n.rec["escape_yaw"] - math.radians(-30)), math.radians(94.5))
        for _ in range(2):
            n.rec["contact_interrupt"] = "contact"
            n._recovery_tick()
        self.assertIn("bumper_retrace_handoff", names(n))   # third re-aim refused: existing path takes over

    def test_drive_is_forward_at_quick_speed_and_ends_after_drive_m(self):
        n = self.started()
        n.pose = (0.0, 0.0, n.rec["escape_yaw"])
        n._recovery_tick()                                  # aligned -> drive
        self.assertEqual(n.rec["open_sub"], "drive")
        n._pressed_sectors = frozenset()
        n._recovery_tick()
        self.assertEqual(n._send_recovery.call_args.args, (0.12, 0.0))
        y = n.rec["escape_yaw"]
        n.pose = (0.36 * math.cos(y), 0.36 * math.sin(y), y)
        n._recovery_tick()
        self.assertEqual(n._end_recovery.call_args.args[0], "open_sector_escaped")

    def test_contact_while_driving_still_stops(self):
        n = self.started()
        n.pose = (0.0, 0.0, n.rec["escape_yaw"])
        n._recovery_tick()
        n._recovery_tick()                                  # bumper still pressed, now driving
        self.assertEqual(n._end_recovery.call_args.args[0], "open_sector_bumped")

    def test_stale_front_guard_stops_the_drive(self):
        n = self.started()
        n.pose = (0.0, 0.0, n.rec["escape_yaw"])
        n._recovery_tick()
        n._pressed_sectors = frozenset()
        n._guard_at = time.monotonic() - 5.0
        n._recovery_tick()
        n._finish_open_sector_fail.assert_called_once()

    def test_never_reverses(self):
        n = self.started()
        for k in range(30):
            n._recovery_tick()
            if n.rec is None or n._end_recovery.called:
                break
            yaw = n.pose[2] + 0.04 * (n._send_recovery.call_args.args[1] if n._send_recovery.call_args.args else 0)
            n.pose = (n.pose[0], n.pose[1], yaw * 2.5 if k > 3 else yaw)
        for call in n._send_recovery.call_args_list:
            self.assertGreaterEqual(call.args[0] if call.args else 0.0, 0.0)


if __name__ == "__main__":
    unittest.main()
