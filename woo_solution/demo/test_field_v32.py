"""v3.2 (2026-12-12 field runs 134003-143343): closed-loop stepped FULL scan.

Odometry of the five runs: the initial 360 deg scan is six relative 1.05 rad Spin steps; each overshoots ~5 deg,
so the robot really turned 393-396 deg and the 6th step re-swept ~35 deg past the start heading. With
full_scan_closed_loop the next step is sized from the measured yaw turned so far (optionally ending
full_scan_trim_deg early). Off (the default) must leave every step exactly as before.
These tests drive the real DemoAutopilot._next_step / _full_scan_closed_loop_* methods with a simulated Spin."""
import inspect
import math
import unittest
from unittest import mock

import autopilot_package.autopilot as v13
from demo_autopilot import DemoAutopilot, TransformException

OVERSHOOT = math.radians(5.4)       # median per-step overshoot measured in the field runs
CAM_HALF = math.radians(32.0)       # 720p RGB half FOV (atan(640/1018.6))


def node(enabled, trim_deg=0.0, pose_ok=True):
    n = DemoAutopilot.__new__(DemoAutopilot)
    n.full_scan_closed_loop, n.full_scan_trim_deg = enabled, trim_deg
    n.finished, n.rec, n.step_timer, n.pending = False, None, None, True
    n.scan_step, n.step_sign = 1.05, 1.0
    n.spin = object()
    n.yaw = 0.3
    n.events = []
    n.event = lambda name, **f: n.events.append((name, f))
    n._maybe_finish_gv_scan = mock.MagicMock()

    def pose():
        if not pose_ok:
            raise TransformException("no tf")
        return (0.0, 0.0, math.remainder(n.yaw, 2 * math.pi))
    n._pose = pose
    return n


def run_full_scan(n, total=2 * math.pi, overshoot=OVERSHOOT):
    """Mirror send()'s stepped branch, then let every Spin turn its target + overshoot until the scan ends."""
    sent, dwells = [], []
    n.step_left = abs(total) - n.scan_step
    n._full_scan_closed_loop_begin(abs(total))
    start = n.yaw
    n.yaw += n.scan_step + overshoot                # first step, sent by send()
    sent.append(n.scan_step)
    dwells.append(n.yaw - start)
    with mock.patch.object(v13.Autopilot, "send") as sup:
        for _ in range(20):
            sup.reset_mock()
            n._next_step()
            if not sup.called:
                break
            step = abs(sup.call_args.args[1].target_yaw)
            sent.append(step)
            n.yaw += step + overshoot
            dwells.append(n.yaw - start)
            if n.step_left <= 0.05:       # result() schedules _next_step only while step_left > 0.05
                return sent, dwells, n.yaw - start
    n._maybe_finish_gv_scan.assert_called()
    return sent, dwells, n.yaw - start


def seen_bearings(views, half=CAM_HALF):
    return {b for b in range(360)
            if any(abs(math.remainder(math.radians(b) - v, 2 * math.pi)) <= half for v in views)}


class FullScanClosedLoopTest(unittest.TestCase):
    def test_wiring_in_send_and_next_step(self):
        self.assertIn("self._full_scan_closed_loop_begin(abs(goal.target_yaw))", inspect.getsource(DemoAutopilot.send))
        self.assertIn("self._full_scan_closed_loop_step()", inspect.getsource(DemoAutopilot._next_step))

    def test_off_is_the_old_open_loop_field_behaviour(self):
        n = node(False)
        sent, dwells, turned = run_full_scan(n)
        self.assertEqual(len(sent), 6)
        self.assertAlmostEqual(sum(sent), 2 * math.pi, places=6)
        self.assertGreater(math.degrees(turned), 390.0)            # 393-396 deg in the field
        self.assertEqual([e for e in n.events if e[0] == "full_scan_closed_loop"], [])
        self.assertIsNone(getattr(n, "_full_scan_cl", None))

    def test_on_ends_at_start_plus_360_without_coverage_loss(self):
        n = node(True)
        sent, dwells, turned = run_full_scan(n)
        self.assertEqual(len(sent), 6)
        self.assertLess(math.degrees(turned), 360.0 + 6.0)         # only the last step's own overshoot
        self.assertLess(math.degrees(sent[-1]), 35.0)              # 6th step ~32 deg instead of ~56 deg
        _, open_dwells, _ = run_full_scan(node(False))
        self.assertTrue(seen_bearings(dwells) >= seen_bearings(open_dwells))   # post-start still views: superset
        self.assertTrue(seen_bearings([0.0] + dwells) >= seen_bearings([0.0] + open_dwells))
        ev = [f for name, f in n.events if name == "full_scan_closed_loop"]
        self.assertEqual(len(ev), 5)                               # one per dwell before steps 2..6
        self.assertLess(ev[-1]["left_deg"], 35.0)
        self.assertGreater(ev[-1]["turned_deg"], 320.0)

    def test_trim_skips_the_sixth_step_and_post_start_dwells_still_cover_the_circle_with_start_view(self):
        n = node(True, trim_deg=28.0)
        sent, dwells, turned = run_full_scan(n)
        self.assertEqual(len(sent), 5)
        self.assertLess(math.degrees(turned), 330.0)
        _, open_dwells, _ = run_full_scan(node(False))
        lost = seen_bearings([0.0] + open_dwells) - seen_bearings([0.0] + dwells)
        self.assertLessEqual(len(lost), 2)                         # relies on the (still) start view
        self.assertTrue(all(30 <= b <= 36 for b in lost))          # only the seam next to the start view

    def test_no_overshoot_closed_loop_equals_open_loop(self):
        a, b = node(False), node(True)
        sa, da, ta = run_full_scan(a, overshoot=0.0)
        sb, db, tb = run_full_scan(b, overshoot=0.0)
        self.assertEqual(len(sa), len(sb))
        for x, y in zip(sa, sb):
            self.assertAlmostEqual(x, y, places=6)

    def test_pose_failure_or_partial_scan_keeps_open_loop(self):
        sent_off, _, _ = run_full_scan(node(False))
        sent_nopose, _, _ = run_full_scan(node(True, pose_ok=False))
        self.assertEqual(sent_off, sent_nopose)
        n = node(True)
        n.step_left = 3.0 - n.scan_step
        n._full_scan_closed_loop_begin(3.0)                        # not a full scan
        self.assertIsNone(n._full_scan_cl)

    def test_yaw_glitch_adds_at_most_twenty_degrees(self):
        n = node(True)
        n.step_left = 2 * math.pi - n.scan_step
        n._full_scan_closed_loop_begin(2 * math.pi)
        n.yaw -= 0.5                                               # SLAM jump backwards during the first step
        open_left = n.step_left
        n._full_scan_closed_loop_step()
        self.assertLessEqual(n.step_left, open_left + 0.35 + 1e-9)


if __name__ == "__main__":
    unittest.main()
