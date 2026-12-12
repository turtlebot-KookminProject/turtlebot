"""v3.3b: regression tests for the Astra NO-GO P2-6 findings on the closed-loop initial 360 (cl360 branch: the
closed-loop part only; the bump quick escape tests of woo/field-v33-bumpfix are not ported).

Every test drives the REAL DemoAutopilot methods (_next_step, _full_scan_closed_loop_*, result). Only ROS I/O
(timers, the Spin send) is stubbed.
"""
import math
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

import autopilot_package.autopilot as v13
from demo_autopilot import DemoAutopilot
from test_field_v32 import node as scan_node, run_full_scan


def frozen_scan(n, freeze_after=1, jump_at=None, jump=0.0, overshoot=math.radians(5.4)):
    """run_full_scan with a frozen yaw after `freeze_after` steps or one yaw jump at step `jump_at`."""
    sent, total = [], 2 * math.pi
    n.step_left = total - n.scan_step
    n._full_scan_closed_loop_begin(total)
    start = n.yaw
    n.yaw += n.scan_step + overshoot
    sent.append(n.scan_step)
    with mock.patch.object(v13.Autopilot, "send") as sup:
        for k in range(30):
            sup.reset_mock()
            n._next_step()
            if not sup.called:
                break
            step = abs(sup.call_args.args[1].target_yaw)
            sent.append(step)
            if freeze_after is None or len(sent) <= freeze_after:
                n.yaw += step + overshoot
            if jump_at is not None and len(sent) == jump_at:
                n.yaw += jump
            if n.step_left <= 0.05:
                break
    return sent, n.yaw - start


class P2_6_ClosedLoopScanTest(unittest.TestCase):
    """Frozen yaw accumulated the per-step cap (up to 569 deg); a +30 deg correction ended at 327.8 deg with
    need_scan still True."""

    def test_frozen_yaw_falls_back_to_the_open_loop_total(self):
        n = scan_node(True)
        sent, _ = frozen_scan(n, freeze_after=1)
        self.assertAlmostEqual(sum(sent), 2 * math.pi, places=6)          # was up to 569 deg commanded
        self.assertIn("full_scan_closed_loop_fallback", [e for e, _ in n.events])

    def test_yaw_jump_falls_back_and_turns_the_full_open_loop_scan(self):
        n = scan_node(True)
        sent, turned = frozen_scan(n, freeze_after=None, jump_at=2, jump=math.radians(30.0))
        self.assertAlmostEqual(sum(sent), 2 * math.pi, places=6)
        fb = [f for e, f in n.events if e == "full_scan_closed_loop_fallback"]
        self.assertEqual(fb[0]["reason"], "abnormal_yaw")
        self.assertGreater(math.degrees(sum(sent)), 359.0)                 # not 327.8 deg

    def test_cumulative_cap_bounds_a_slow_yaw(self):
        n = scan_node(True)
        sent, _ = frozen_scan(n, freeze_after=None, overshoot=-0.30)      # every step under-reads 17 deg
        self.assertLessEqual(sum(sent), 2 * math.pi + DemoAutopilot.FULL_SCAN_CL_TOL + 1e-9)

    def test_normal_field_overshoot_still_closed_loop(self):
        n = scan_node(True)
        sent, dwells, turned = run_full_scan(n)
        self.assertNotIn("full_scan_closed_loop_fallback", [e for e, _ in n.events])
        self.assertLess(math.degrees(turned), 366.0)


class P2_6_EarlyCompletionTest(unittest.TestCase):
    """An early closed-loop end must run the same result() completion as a normal last step."""

    def result_node(self):
        from test_field_stops import FieldStops
        fs = FieldStops("test_blocked_failed_travel_replans_but_open_or_stale_grid_can_scan")
        fs.setUp()
        n = fs.node
        n.action_kind = "scan"
        n.goal, n.pending = None, False
        n.step_timer, n.step_sign, n.scan_step = None, 1.0, 1.05
        n.create_timer = mock.MagicMock(return_value=mock.MagicMock())
        n.destroy_timer = mock.MagicMock()
        n.observed = []
        n.robot = lambda: np.array([1.0, 1.0])
        n.full_scan_closed_loop, n.full_scan_trim_deg = True, 28.0
        n._maybe_finish_gv_scan = mock.MagicMock()
        n.need_scan = True
        n.visits = mock.MagicMock()
        n.strike_limit = 0
        n.scan_policy = "full"
        return n

    def future(self):
        f = mock.MagicMock()
        f.result.return_value = SimpleNamespace(status=4, result=SimpleNamespace(error_code=0))
        return f

    def run_result(self, n, f):
        try:
            with mock.patch("demo_autopilot.ClockType", SimpleNamespace(STEADY_TIME=1)), \
                    mock.patch("demo_autopilot.Clock", mock.MagicMock()):
                n.result(f)
        except AttributeError as e:          # pragma: no cover - fixture gap, report clearly
            self.fail(f"result() fixture gap: {e}")

    def test_early_end_equals_normal_end(self):
        normal = self.result_node()
        normal.step_left = 0.0
        self.run_result(normal, self.future())
        self.assertFalse(normal.need_scan)

        n = self.result_node()
        yaw = [0.0]
        n._pose = lambda: (1.0, 1.0, yaw[0])
        n.step_left = 2 * math.pi - n.scan_step
        n._full_scan_closed_loop_begin(2 * math.pi)
        for _ in range(4):                                       # five steps of 1.05 + 5.4 deg done
            yaw[0] += 1.05 + math.radians(5.4)
            n._full_scan_closed_loop_step()
            n.step_left -= min(n.scan_step, n.step_left)
        yaw[0] += 1.05 + math.radians(5.4)
        f = self.future()
        self.run_result(n, f)                                    # 5th step done -> dwell, future kept
        self.assertTrue(n.pending)
        n.create_timer.assert_called_once()
        self.assertIs(n._scan_step_future, f)
        n._next_step()                                           # closed loop: 4 deg left < 7 deg -> end early
        self.assertEqual(n.step_left, 0.0)
        self.assertFalse(n.pending)
        self.assertFalse(n.need_scan)                            # was True (a second full scan)
        self.assertEqual(len(n.observed), len(normal.observed))
        self.assertIn(("action_result", {"kind": "scan", "status": 4}),
                      [(c.args[0], c.kwargs) for c in n.event.call_args_list])


if __name__ == "__main__":
    unittest.main()
