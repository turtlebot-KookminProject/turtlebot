"""Sample same-camera RGB clips and return advice to the co-located metric node."""
import argparse
import base64
from collections import deque
import json
import os
import queue
import sys
import threading
import time

import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CompressedImage
from std_msgs.msg import Empty, String

if __package__:
    from .metric_advisor import MetricAdvisor
else:
    from metric_advisor import MetricAdvisor


SECOND = 1_000_000_000
# MacViewGoal accepts captures from 0.5 s before the request through its deadline.
MAX_INPUT_AGE_NS = SECOND // 2
MAX_ADVICE_AGE_NS = 1_500_000_000


def sample_packet(history, now_ns, has_depth):
    """History is one increasing optical-frame sequence. Probe its exact cache keys."""
    for end in range(len(history) - 1, 6, -1):
        stamp_ns, last = history[end]
        age_ns = now_ns - stamp_ns
        if age_ns > MAX_INPUT_AGE_NS:
            break
        if age_ns < 0:
            continue
        stamp = last.header.stamp
        frame = last.header.frame_id
        if not has_depth((stamp.sec, stamp.nanosec), frame):
            continue

        # Anchor to this capture. No frames later than the depth pair are eligible.
        prefix = list(history)[:end + 1]
        clip = []
        for i in range(8):
            target = stamp_ns - round((7 - i) * SECOND / 3)
            capture_ns, msg = min(prefix, key=lambda item: abs(item[0] - target))
            if abs(capture_ns - target) > 160_000_000:
                break
            clip.append(msg)
        # An older fresh pair may have a complete clip even when the newest does not.
        if len(clip) == 8:
            return {"stamp": {"sec": stamp.sec, "nanosec": stamp.nanosec},
                    "frame_id": frame, "input_age_s": age_ns / SECOND,
                    "clip": [base64.b64encode(msg.data).decode("ascii") for msg in clip]}
    return None


class Bridge(Node):
    def __init__(self, rgb_topic, has_depth, always=False):
        super().__init__("mac_jepa_transport")
        self.has_depth = has_depth
        self.always = always
        self.running = False
        self.history = deque(maxlen=48)
        self.incoming = queue.Queue(maxsize=4)
        self.closed = threading.Event()
        self.sequence = 0
        self.pending = None
        self.next_periodic = time.monotonic() + 4
        self.advice = self.create_publisher(String, "/demo/mac_view_advice", 5)
        self.create_subscription(CompressedImage, rgb_topic, self.camera, qos_profile_sensor_data)
        self.create_subscription(String, "/mission/status", self.status, 5)
        self.create_subscription(Empty, "/demo/request_mac_view", self.request, 5)
        self.create_timer(0.04, self.tick)
        threading.Thread(target=self.read, daemon=True).start()

    def camera(self, msg):
        header = msg.header
        if not header.frame_id or not 0 < len(msg.data) <= 8 * 1024 * 1024:
            return
        stamp = header.stamp.sec * SECOND + header.stamp.nanosec
        if self.history:
            previous, last = self.history[-1]
            if header.frame_id != last.header.frame_id or stamp < previous:
                self.history.clear()
                self.pending = None
            elif stamp == previous:
                return
        self.history.append((stamp, msg))

    def status(self, msg):
        try:
            self.running = json.loads(msg.data)["state"] == "running"
        except (ValueError, TypeError, KeyError):
            self.running = False
        if not self.running and not self.always:
            self.pending = None

    def request(self, _):
        if self.running:
            self.send_clip()

    def send_clip(self):
        now = time.monotonic()
        if self.pending and now < self.pending[3]:
            return
        now_ns = self.get_clock().now().nanoseconds
        packet = sample_packet(self.history, now_ns, self.has_depth)
        if packet is None:
            return
        self.sequence += 1
        packet["request_id"] = self.sequence
        self.pending = (self.sequence, packet["stamp"], packet["frame_id"], now + 1.5)
        print("TB4_PACKET " + json.dumps(packet), flush=True)

    def read(self):
        try:
            for line in sys.stdin:
                try:
                    reply = json.loads(line)
                    if isinstance(reply, dict):
                        self.incoming.put_nowait(reply)
                except (ValueError, queue.Full):
                    continue
        finally:
            self.closed.set()

    def accept_reply(self, reply):
        if not self.pending:
            return
        seq, stamp, frame, deadline = self.pending
        if (reply.get("request_id"), reply.get("stamp"), reply.get("frame_id")) != (seq, stamp, frame):
            return
        self.pending = None
        capture_ns = stamp["sec"] * SECOND + stamp["nanosec"]
        age = self.get_clock().now().nanoseconds - capture_ns
        if time.monotonic() <= deadline and 0 <= age <= MAX_ADVICE_AGE_NS:
            self.advice.publish(String(data=json.dumps(reply, allow_nan=False)))

    def tick(self):
        try:
            self.accept_reply(self.incoming.get_nowait())
        except queue.Empty:
            pass
        now = time.monotonic()
        if self.always and now >= self.next_periodic:
            self.next_periodic = now + 12
            self.send_clip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--always", action="store_true")
    options, ros_args = parser.parse_known_args()
    rclpy.init(args=ros_args)
    rgb = os.getenv("TB4_JEPA_RGB_TOPIC", "/oakd/rgb/image_raw/compressed")
    depth = os.getenv("TB4_JEPA_DEPTH_TOPIC", "/oakd/stereo/image_raw")
    info = os.getenv("TB4_JEPA_INFO_TOPIC", "/oakd/rgb/camera_info")
    metric = MetricAdvisor(rgb, depth, info)
    bridge = Bridge(rgb, metric.has_depth, options.always)
    executor = SingleThreadedExecutor()
    executor.add_node(metric)
    executor.add_node(bridge)
    try:
        while rclpy.ok() and not bridge.closed.is_set():
            executor.spin_once(timeout_sec=0.1)
    finally:
        executor.shutdown()
        bridge.destroy_node()
        metric.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
