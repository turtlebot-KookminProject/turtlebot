"""Command/feedback evidence and duplicate-safe handoff to the field planner."""
import time
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from irobot_create_msgs.msg import HazardDetection, HazardDetectionVector
from demo_autopilot import DemoAutopilot
from pi_motion_trace import status


class TraceTests(unittest.TestCase):
    def setUp(self):
        t = range(25_000_000, 1_000_000_000, 50_000_000)
        self.rows = dict(input=[[v, v, .30, 0.] for v in t],
                         wheels=[[v, v, True, 0, 0, 0, 0] for v in t],
                         odom=[[v, v, 0., 0.] for v in t])

    def label(self):
        return status(self.rows, 0, 1_000_000_000)

    def test_positive_and_commanded_rest(self):
        self.assertEqual(self.label(), 'motion_command_zero_output')
        self.rows['input'][0][2] = 0.
        self.assertEqual(self.label(), 'command_transition')
        for row in self.rows['input']:
            row[2] = 0.
        self.assertEqual(self.label(), 'commanded_rest')

    def test_disabled_output_motion_and_missing_evidence(self):
        self.rows['wheels'][3][2] = False
        self.assertEqual(self.label(), 'wheels_disabled')
        self.rows['wheels'][3][2:4] = [True, 200]
        self.assertEqual(self.label(), 'wheel_output_present')
        self.rows['odom'][4][3] = .12
        self.assertEqual(self.label(), 'moving')
        del self.rows['input'][5:12]
        self.assertEqual(self.label(), 'insufficient_samples')

    def test_stale_repeated_wheel_reports(self):
        for r in self.rows['wheels']:
            r[1] = 123
        self.assertEqual(self.label(), 'insufficient_samples')

    def test_bump_forwarded_once_only_with_live_source_time(self):
        node = SimpleNamespace(odom_wall=time.monotonic(), _odom_source_s=100., _on_hazard=Mock())
        msg = HazardDetectionVector()
        msg.header.stamp.sec = 100
        DemoAutopilot._on_wired_hazard(node, msg)
        msg.detections = [HazardDetection(type=HazardDetection.BUMP)]
        msg.header.stamp.sec = 98
        DemoAutopilot._on_wired_hazard(node, msg)
        node._on_hazard.assert_not_called()
        msg.header.stamp.sec = 100
        DemoAutopilot._on_wired_hazard(node, msg)
        DemoAutopilot._on_wired_hazard(node, msg)
        node._on_hazard.assert_called_once_with(msg)
        node.odom_wall -= 2.
        msg.header.stamp.nanosec = 1000
        DemoAutopilot._on_wired_hazard(node, msg)
        node._on_hazard.assert_called_once()
