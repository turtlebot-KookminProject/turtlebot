"""Exercise the advisor's real callbacks with an in-process clock, TF buffer and publisher."""

import json
from collections import OrderedDict
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np
from rclpy.clock import ClockType
from tf2_ros import TransformException

from metric_advisor import MetricAdvisor
from test_metric_geometry import MOUNT, REGION, calibration, image_msg


class MetricAdvisorTests(unittest.TestCase):
    def setUp(self):
        self.now = 10_000_000_001
        self.advisor = a = MetricAdvisor.__new__(MetricAdvisor)
        a.cache = {kind: OrderedDict() for kind in ("rgb", "depth", "info")}
        a.last, a.pending = {}, None
        a.get_clock = lambda: NS(clock_type=ClockType.ROS_TIME, now=lambda: NS(nanoseconds=self.now))
        a.buffer, a.out = Mock(), Mock()
        self.capture = dict(sec=10, nanosec=1)

    def cache(self, kind, ns=10_000_000_001, frame="optical", width=1280):
        sec, nano = divmod(ns, 10**9)
        header = NS(stamp=NS(sec=sec, nanosec=nano), frame_id=frame)
        self.advisor.remember(kind, NS(header=header, width=width, height=720))

    def advice(self, **overrides):
        body = dict(
            stamp=self.capture,
            frame_id="optical",
            proposal=dict(action="inspect_region", region={"pass": True}),
        )
        self.advisor.advice(NS(data=json.dumps(body | overrides)))

    def result(self, status, stamp):
        msg = json.loads(self.advisor.out.publish.call_args.args[0].data)
        self.assertEqual((msg["status"], msg["stamp"]), (status, stamp))
        return msg

    def test_exact_pair_and_camera_info_boundaries(self):
        a = self.advisor
        self.cache("rgb")
        self.cache("depth", self.now + 1)
        self.cache("depth", frame="other")
        self.assertFalse(a.has_depth((10, 1), "optical"))
        self.cache("depth")
        self.assertTrue(a.has_depth((10, 1), "optical"))
        self.assertFalse(a.has_depth((10, 2), "optical"))
        self.assertFalse(a.has_depth((10, 1), "other"))
        self.cache("info", self.now - 200_000_001, "")
        self.cache("info", frame="other")
        self.cache("info", self.now - 1, "", width=640)
        self.assertFalse(a.is_ready_for_stamp(self.now))
        self.cache("info", self.now - 200_000_000, "")
        self.assertTrue(a.is_ready_for_stamp(self.now))
        self.cache("rgb", frame="other")
        self.assertFalse(a.is_ready_for_stamp(self.now))
        self.assertTrue(a.is_ready_for_stamp(self.now, "optical"))
        self.advice()
        self.assertFalse(a.is_ready_for_stamp(self.now, "optical"))

    def test_status_stamps_and_supersession(self):
        self.advice(proposal={"action": "skip"})
        self.result("skip", self.capture)
        self.advice(
            proposal=dict(action="inspect_region", region={"pass": True, "score": 0.0, "threshold": 0.4})
        )
        self.result("skip", self.capture)
        self.advice(proposal={})
        self.result("invalid_advice", self.capture)
        self.advice()
        self.advice()
        self.result("duplicate", self.capture)
        self.now += 1
        replacement = dict(sec=10, nanosec=2)
        self.advice(stamp=replacement)
        self.result("superseded", self.capture)
        self.now += 1_500_000_001
        self.advisor.poll()
        self.assertEqual(self.result("expired", replacement)["missing"], "rgb")
        self.assertIsNone(self.advisor.pending)
        self.advisor.advice(NS(data="{"))
        self.result("invalid_advice", None)

    def test_capture_transform_exact_time_and_projection_expiry(self):
        a = self.advisor
        for kind in a.cache:
            self.cache(kind)
        self.advice()
        a.buffer.lookup_transform.side_effect = TransformException("not ready")
        a.poll()
        self.assertIsNotNone(a.pending)
        a.out.publish.assert_not_called()
        a.buffer.lookup_transform.side_effect = None
        with (
            patch("metric_advisor.matrix", return_value=np.eye(4)),
            patch("metric_advisor.project", return_value={"x": 2.0}),
        ):
            a.poll()
        for call in a.buffer.lookup_transform.call_args_list:
            self.assertEqual(call.args[2].nanoseconds, self.now)
        self.assertEqual(self.result("candidate", self.capture)["capture_base"], dict(x=0.0, y=0.0))
        self.now += 1
        newer = dict(sec=10, nanosec=2)
        for kind in a.cache:
            self.cache(kind, self.now)
        self.advice(stamp=newer)

        def delayed_projection(*_):
            self.now += 1_500_000_001
            return {"x": 3.0}

        with (
            patch("metric_advisor.matrix", return_value=np.eye(4)),
            patch("metric_advisor.project", delayed_projection),
        ):
            a.poll()
        self.assertEqual(self.result("expired", newer)["reason"], "projection_exceeded_capture_age")

    def test_depth_telemetry_from_real_projection(self):
        a = self.advisor
        key = self.now, "optical"
        gray = np.zeros((720, 1280), np.uint8)
        depth = np.full((360, 640), np.nan, np.float32)
        a.cache["info"][key] = calibration()
        a.cache["rgb"][key] = NS(data=cv2.imencode(".png", gray)[1].tobytes())
        a.cache["depth"][key] = image_msg(depth)
        self.advice(proposal={"action": "inspect_region", "region": REGION | {"pass": True}})
        with patch("metric_advisor.matrix", side_effect=[MOUNT, np.eye(4)]):
            a.poll()
        msg = self.result("rejected", self.capture)
        self.assertEqual(msg["reason"], "depth_insufficient_tile_support")
        self.assertEqual(msg["anchor_xy"], REGION["point_xy"])
        self.assertEqual(msg["max_patch_valid_px"], 0)
        self.assertEqual(msg["valid_aim_px"], 0)
        self.assertEqual(msg["optical_frame"], "optical")

    def test_projection_rejection_and_age_limits(self):
        a = self.advisor
        for kind in a.cache:
            self.cache(kind)
        self.now -= 1
        self.assertFalse(a.is_ready_for_stamp(self.now + 1, "optical"))
        self.advice()
        self.result("expired", self.capture)
        self.now += 1_500_000_001
        self.assertTrue(a.is_ready_for_stamp(self.now - 1_500_000_000))
        self.advice()
        with (
            patch("metric_advisor.matrix", return_value=np.eye(4)),
            patch("metric_advisor.project", side_effect=ValueError("depth_unstable_patch")),
        ):
            a.poll()
        self.assertEqual(self.result("rejected", self.capture)["reason"], "depth_unstable_patch")
        self.now += 1
        self.advice()
        self.result("expired", self.capture)
