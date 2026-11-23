"""Offline callback tests using actual ROS messages and the metric per-frame cache."""
import base64
from collections import OrderedDict, deque
from contextlib import redirect_stdout
import io
import json
import unittest
from unittest.mock import Mock

from sensor_msgs.msg import CompressedImage, Image
from std_msgs.msg import String

from vm_bridge import Bridge, MetricAdvisor, SECOND


def image(kind, ns, frame, payload):
    msg = kind()
    msg.header.stamp.sec, msg.header.stamp.nanosec = divmod(ns, SECOND)
    msg.header.frame_id = frame
    msg.data = payload
    return msg


class SamplerTest(unittest.TestCase):
    def setUp(self):
        # Execute callbacks directly. No DDS participant, robot or executor is started.
        self.metric = MetricAdvisor.__new__(MetricAdvisor)
        self.metric.cache = {key: OrderedDict() for key in ("rgb", "depth", "info")}
        self.bridge = Bridge.__new__(Bridge)
        self.bridge.history = deque(maxlen=48)
        self.bridge.pending = None
        self.bridge.sequence = 0
        self.bridge.running = True
        self.bridge.always = False
        self.bridge.has_depth = self.metric.has_depth
        self.clock = Mock()
        self.bridge.get_clock = Mock(return_value=self.clock)
        self.bridge.advice = Mock()
        self.frame = "oak_rgb_optical"
        # Real epoch seconds; neighboring nanoseconds cannot alias in the exact cache.
        self.end = 1_790_000_000 * SECOND + 123_456_789
        self.clock.now.return_value.nanoseconds = self.end
        self.stamps = [self.end - round((17 - i) * SECOND / 6) for i in range(18)]
        for i, stamp in enumerate(self.stamps):
            msg = image(CompressedImage, stamp, self.frame, bytes([i]))
            self.bridge.camera(msg)
            self.metric.remember("rgb", msg)

    def depth(self, index, frame=None, offset=0):
        msg = image(Image, self.stamps[index] + offset, frame or self.frame, b"d")
        self.metric.remember("depth", msg)

    def request(self):
        with redirect_stdout(io.StringIO()) as stream:
            self.bridge.request(None)
        line = stream.getvalue()
        if line:
            self.assertTrue(line.startswith("TB4_PACKET "))
            return json.loads(line.removeprefix("TB4_PACKET "))

    def test_newest_same_source_pair_and_exact_clip(self):
        for index in (14, 16):
            self.depth(index)
        self.depth(17, frame="other_camera")
        self.depth(17, offset=1)
        packet = self.request()
        self.assertEqual(packet["frame_id"], self.frame)
        self.assertEqual(packet["stamp"], dict(zip(("sec", "nanosec"), divmod(self.stamps[16], SECOND))))
        self.assertEqual([base64.b64decode(s)[0] for s in packet["clip"]], list(range(2, 17, 2)))

    def test_uses_previous_fresh_pair_when_newest_clip_has_a_gap(self):
        self.depth(16)
        self.depth(17)
        self.bridge.history = deque(item for i, item in enumerate(self.bridge.history) if i != 7)
        packet = self.request()
        self.assertEqual(packet["stamp"], dict(zip(("sec", "nanosec"), divmod(self.stamps[16], SECOND))))
        self.assertEqual([base64.b64decode(s)[0] for s in packet["clip"]], list(range(2, 17, 2)))

    def test_requires_metric_rgb_and_depth_at_request(self):
        self.depth(17)
        self.metric.cache["rgb"].clear()
        self.assertIsNone(self.request())

    def test_stale_future_and_missing_pairs(self):
        self.assertIsNone(self.request())
        self.depth(13)
        self.assertIsNone(self.request())
        self.depth(17)
        self.clock.now.return_value.nanoseconds = self.end - SECOND
        self.assertIsNone(self.request())

    def test_duplicate_gap_and_camera_switch(self):
        self.depth(17)
        last = self.bridge.history[-1][1]
        self.bridge.camera(last)
        self.assertEqual(len(self.bridge.history), 18)
        # Remove the three RGB samples around one of the target slots.
        self.bridge.history = deque(item for i, item in enumerate(self.bridge.history) if not 6 <= i <= 8)
        self.assertIsNone(self.request())
        self.bridge.camera(image(CompressedImage, self.end, "other_camera", b"x"))
        self.assertEqual(len(self.bridge.history), 1)
        self.assertIsNone(self.request())

    def test_only_matching_timely_reply_can_publish_once(self):
        self.depth(17)
        reply = self.request()
        reply.pop("clip")
        self.assertIsNone(self.request())
        self.bridge.accept_reply(dict(reply, request_id=-1))
        self.bridge.accept_reply(dict(reply, frame_id="other_camera"))
        self.bridge.accept_reply(dict(reply, stamp={"sec": 1, "nanosec": 2}))
        self.bridge.advice.publish.assert_not_called()
        self.bridge.accept_reply(reply)
        self.bridge.accept_reply(reply)
        self.bridge.advice.publish.assert_called_once()
        sent = json.loads(self.bridge.advice.publish.call_args.args[0].data)
        self.assertEqual(sent["stamp"], reply["stamp"])

    def test_late_and_finished_replies_are_discarded(self):
        self.depth(17)
        reply = self.request()
        self.clock.now.return_value.nanoseconds = self.end + 1_500_000_001
        self.bridge.accept_reply(reply)
        self.bridge.advice.publish.assert_not_called()
        self.clock.now.return_value.nanoseconds = self.end
        reply = self.request()
        self.bridge.status(String(data='{"state":"finished"}'))
        self.assertIsNone(self.request())
        self.bridge.accept_reply(reply)
        self.bridge.advice.publish.assert_not_called()


if __name__ == "__main__":
    unittest.main()
