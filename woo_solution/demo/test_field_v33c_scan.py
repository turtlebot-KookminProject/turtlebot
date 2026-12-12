"""v3.3c: closed-loop initial 360 (Astra 2nd review P2-6) on the REAL _next_step / _full_scan_closed_loop_step /
result() methods. Only ROS timers and the Spin send are stubbed (test_field_v33b_fixes fixture)."""
import math
import unittest

import demo_autopilot
from test_field_v33b_fixes import P2_6_EarlyCompletionTest


class P2_6_FallbackCompletionTest(P2_6_EarlyCompletionTest):
    """5 closed-loop steps each 0.03 rad short commanded the whole 2 pi; a 6th-step TF loss / frozen yaw left
    open_left = 0, need_scan True and no action_result (a second full scan later)."""

    test_early_end_equals_normal_end = None                      # covered in test_field_v33b_fixes

    def result_node(self):
        n = super().result_node()
        n.full_scan_trim_deg = 0.0                               # the field arm's trim
        return n

    def _six_steps(self, pose_after):
        n = self.result_node()
        yaw = [0.0]
        n._pose = lambda: (1.0, 1.0, yaw[0])
        n.step_left = 2 * math.pi - n.scan_step
        n._full_scan_closed_loop_begin(2 * math.pi)
        for _ in range(5):                                       # steps 1-5 each measured 1.02 of 1.05 rad
            yaw[0] += 1.02
            n._full_scan_closed_loop_step()
            n.step_left -= min(n.scan_step, n.step_left)          # what _next_step sends
        self.assertGreater(n.step_left, 0.05)                    # 6th step leaves a 7.6 deg remainder
        f = self.future()
        self.run_result(n, f)                                    # 6th step succeeded -> dwell
        self.assertIs(n._scan_step_future, f)
        n._pose = pose_after(yaw)
        n._next_step()
        return n

    def assert_completed(self, n):
        self.assertEqual(n.step_left, 0.0)
        self.assertFalse(n.pending)
        self.assertFalse(n.need_scan)                            # d9b5865: True (a second full scan)
        self.assertIn(("action_result", {"kind": "scan", "status": 4}),
                      [(c.args[0], c.kwargs) for c in n.event.call_args_list])
        fb = [c.kwargs for c in n.event.call_args_list if c.args[0] == "full_scan_closed_loop_fallback"]
        self.assertEqual(len(fb), 1)
        self.assertEqual(fb[0]["open_left_deg"], 0.0)

    def test_tf_loss_after_the_sixth_step_completes_the_scan(self):
        def lost(_yaw):
            def pose():
                raise demo_autopilot.TransformException("no tf")
            return pose
        self.assert_completed(self._six_steps(lost))

    def test_frozen_yaw_after_the_sixth_step_completes_the_scan(self):
        self.assert_completed(self._six_steps(lambda yaw: (lambda: (1.0, 1.0, yaw[0]))))   # yaw not advanced

    def test_fallback_with_a_real_remainder_still_turns_open_loop(self):
        n = self.result_node()
        yaw = [0.0]
        n._pose = lambda: (1.0, 1.0, yaw[0])
        n.step_left = 2 * math.pi - n.scan_step
        n._full_scan_closed_loop_begin(2 * math.pi)
        yaw[0] += 1.02
        n._full_scan_closed_loop_step()
        n.step_left -= min(n.scan_step, n.step_left)
        n._pose = lambda: (_ for _ in ()).throw(demo_autopilot.TransformException("no tf"))
        self.assertFalse(n._full_scan_closed_loop_step())       # 4.18 rad still to turn: no early completion
        self.assertAlmostEqual(n.step_left, 2 * math.pi - 2 * 1.05, places=6)


del P2_6_EarlyCompletionTest

if __name__ == "__main__":
    unittest.main()
