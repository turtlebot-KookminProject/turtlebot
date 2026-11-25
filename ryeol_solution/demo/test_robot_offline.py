"""robot_offline must mean "the robot stopped reporting", not "this node's executor was busy".

Field run 20261120_201857 raised robot_offline at 311.7 s and 387.3 s while the bag shows /odom at
20 Hz throughout: a 3.4 s viewpoint-planning callback had blocked the single-threaded executor.
"""
import time
import unittest
from types import SimpleNamespace
from unittest import mock

from demo_autopilot import DemoAutopilot, ROBOT_OFFLINE_S, odom_stale


class OdomStaleTest(unittest.TestCase):
    def test_no_odom_yet_is_not_offline(self):
        self.assertFalse(odom_stale(100.0, -1.0, 99.95, -1.0)[0])

    def test_link_lost_while_executor_responsive(self):
        # Heartbeat every 0.1 s, last /odom 2.5 s ago: the robot really stopped.
        offline, resume = odom_stale(100.0, 97.5, 99.95, -1.0)
        self.assertTrue(offline)
        self.assertEqual(resume, -1.0)

    def test_executor_stall_is_not_offline(self):
        # A 3.4 s callback just returned: the heartbeat and /odom are both 3.4 s old.
        offline, resume = odom_stale(103.4, 100.0, 100.0, -1.0)
        self.assertFalse(offline)
        self.assertEqual(resume, 103.4)
        # Queued /odom runs right after; no alarm on the next check either.
        self.assertFalse(odom_stale(103.5, 103.45, 103.45, resume)[0])

    def test_real_loss_after_a_stall_is_still_detected(self):
        # Stall ended at 103.4 and /odom never came back: offline once 2 s of responsive time pass.
        resume = odom_stale(103.4, 100.0, 100.0, -1.0)[1]
        self.assertFalse(odom_stale(105.0, 100.0, 104.95, resume)[0])
        self.assertTrue(odom_stale(103.4 + ROBOT_OFFLINE_S + 0.1, 100.0, 105.45, resume)[0])


class HeartbeatTest(unittest.TestCase):
    def node(self, beat):
        return SimpleNamespace(exec_beat=beat, exec_resume=-1.0, started=0.0, finished=False,
                               event=mock.Mock())

    def test_long_gap_is_logged_and_restarts_the_clock(self):
        n = self.node(time.monotonic() - 3.4)
        DemoAutopilot._exec_heartbeat(n)
        self.assertGreater(n.exec_resume, 0)
        name, = n.event.call_args.args
        self.assertEqual(name, "executor_stall")
        self.assertGreaterEqual(n.event.call_args.kwargs["gap_s"], 3.3)

    def test_normal_beat_changes_nothing(self):
        n = self.node(time.monotonic() - 0.1)
        DemoAutopilot._exec_heartbeat(n)
        self.assertEqual(n.exec_resume, -1.0)
        n.event.assert_not_called()

    def test_robot_offline_uses_the_heartbeat(self):
        now = time.monotonic()
        stalled = SimpleNamespace(odom_wall=now - 3.4, exec_beat=now - 3.4, exec_resume=-1.0)
        self.assertFalse(DemoAutopilot._robot_offline(stalled))
        lost = SimpleNamespace(odom_wall=now - 3.0, exec_beat=now - 0.05, exec_resume=-1.0)
        self.assertTrue(DemoAutopilot._robot_offline(lost))


if __name__ == "__main__":
    unittest.main()
