"""Convert capture-stamped image advice to a metric observation candidate."""

import argparse
from collections import OrderedDict
import json
import math
from pathlib import Path

import cv2
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, CompressedImage, Image
from std_msgs.msg import String
from tf2_ros import Buffer, TransformException, TransformListener

if __package__:
    from .metric_geometry import depth_array, matrix, project, rectification, rectify_inputs
else:
    from metric_geometry import depth_array, matrix, project, rectification, rectify_inputs

__all__ = [
    "MetricAdvisor",
    "stamp_key",
    "depth_array",
    "matrix",
    "project",
    "rectification",
    "rectify_inputs",
    "HERE",
    "MAX_AGE_S",
]

HERE = Path(__file__).resolve().parent
MAX_AGE_S = 1.5


def stamp_key(stamp, frame):
    return stamp.sec * 10**9 + stamp.nanosec, frame


class MetricAdvisor(Node):
    def __init__(self, rgb, depth, info):
        super().__init__("mac_metric_advisor")
        self.cache = {n: OrderedDict() for n in ("rgb", "depth", "info")}
        self.buffer = Buffer()
        self.listener = TransformListener(self.buffer, self)
        self.last = {}
        self.pending = None
        for kind, typ, topic in (
            ("rgb", CompressedImage, rgb),
            ("depth", Image, depth),
            ("info", CameraInfo, info),
        ):
            self.create_subscription(
                typ, topic, lambda m, n=kind: self.remember(n, m), qos_profile_sensor_data
            )
        self.create_subscription(String, "/demo/mac_view_advice", self.advice, 5)
        self.out = self.create_publisher(String, "/demo/mac_view_candidate", 5)
        self.create_timer(0.04, self.poll)

    def remember(self, kind, msg):
        cache = self.cache[kind]
        cache[stamp_key(msg.header.stamp, msg.header.frame_id)] = msg
        while len(cache) > 48:
            cache.popitem(last=False)

    def has_depth(self, key, optical_frame):
        """Check the RGB and depth caches for the same (sec, nanosec) and frame."""
        if not isinstance(key, tuple) or len(key) != 2 or not isinstance(optical_frame, str):
            return False
        sec, ns = key
        if not optical_frame or type(sec) is not int or type(ns) is not int or not 0 <= ns < 10**9:
            return False
        capture = (sec * 10**9 + ns, optical_frame)
        return capture in self.cache["rgb"] and capture in self.cache["depth"]

    def _info_key(self, key):
        infos = self.cache["info"]
        for exact in (key, (key[0], "")):
            if exact in infos:
                return exact
        # Some OAK-D drivers publish asynchronous, unframed RGB CameraInfo.
        compatible = (
            k
            for k, info in infos.items()
            if k[1] in ("", key[1])
            and abs(k[0] - key[0]) <= 200_000_000
            and (info.width, info.height) == (1280, 720)
        )
        return min(compatible, key=lambda k: abs(k[0] - key[0]), default=None)

    def _age(self, stamp_ns):
        return (self.get_clock().now().nanoseconds - stamp_ns) / 10**9

    def is_ready_for_stamp(self, stamp_ns, frame_id=None):
        """Read-only admission check. Capture-time TF is resolved when advice arrives."""
        if type(stamp_ns) is not int or stamp_ns <= 0 or not 0 <= self._age(stamp_ns) <= MAX_AGE_S:
            return False
        if frame_id is None:
            frames = [f for ns, f in self.cache["rgb"] if ns == stamp_ns and f]
            if len(frames) != 1:
                return False
            frame_id = frames[0]
        key = (stamp_ns, frame_id)
        if stamp_ns <= self.last.get(frame_id, -1) or not self.has_depth(divmod(stamp_ns, 10**9), frame_id):
            return False
        calibration = self.cache["info"].get(self._info_key(key))
        return calibration is not None and (calibration.width, calibration.height) == (1280, 720)

    def emit(self, status, *, stamp=None, **fields):
        self.out.publish(String(data=json.dumps(dict(status=status, stamp=stamp, **fields), allow_nan=False)))

    def advice(self, msg):
        stamp = None
        try:
            advice = json.loads(msg.data)
            source = advice["stamp"]
            sec, ns = source["sec"], source["nanosec"]
            if type(sec) is not int or type(ns) is not int or not 0 <= ns < 10**9:
                raise ValueError("invalid_stamp")
            stamp = dict(sec=sec, nanosec=ns)
            frame = advice["frame_id"]
            key = (sec * 10**9 + ns, frame)
            if not isinstance(frame, str) or not frame:
                raise ValueError("invalid_optical_frame")
            if key[0] <= 0:  # TF time zero is a request for the latest transform.
                raise ValueError("invalid_capture_time")
            p = advice["proposal"]
            if p["action"] != "inspect_region" or p["region"]["pass"] is not True:
                self.emit("skip", stamp=stamp, reason="model_gate")
                return
            region = p["region"]
            if "score" in region or "threshold" in region:
                score, threshold = region["score"], region["threshold"]
                if not math.isfinite(score) or not math.isfinite(threshold) or score < threshold:
                    self.emit("skip", stamp=stamp, reason="model_score")
                    return
            if not 0 <= self._age(key[0]) <= MAX_AGE_S:
                self.emit("expired", stamp=stamp, reason="capture_age")
                return
            if key[0] <= self.last.get(frame, -1):
                self.emit("duplicate", stamp=stamp, reason="already_processed")
                return
            if self.pending:
                self.emit("superseded", stamp=self.pending[1], reason="newer_advice")
            self.last[frame] = key[0]
            self.pending = (key, stamp, p["region"])
        except (ValueError, KeyError, TypeError, OverflowError) as exc:
            self.emit("invalid_advice", stamp=stamp, reason=str(exc))

    def poll(self):
        if self.pending is None:
            return
        key, stamp, region = self.pending
        info_key = self._info_key(key)
        missing = next((n for n in ("rgb", "depth") if key not in self.cache[n]), None)
        if missing is None and info_key is None:
            missing = "info"
        if not 0 <= self._age(key[0]) <= MAX_AGE_S:
            self.pending = None
            self.emit("expired", stamp=stamp, reason="capture_age", missing=missing or "capture_tf")
            return
        if missing:
            return
        t = Time(nanoseconds=key[0], clock_type=self.get_clock().clock_type)
        try:
            mount = matrix(self.buffer.lookup_transform("base_link", key[1], t).transform)
            base = matrix(self.buffer.lookup_transform("map", "base_link", t).transform)
            pose = project(
                region,
                self.cache["rgb"][key],
                self.cache["depth"][key],
                self.cache["info"][info_key],
                mount,
                base,
            )
            age = self._age(key[0])
            if 0 <= age <= MAX_AGE_S:
                self.emit(
                    "candidate",
                    stamp=stamp,
                    optical_frame=key[1],
                    pose=pose,
                    age_s=age,
                    capture_base=dict(x=float(base[0, 3]), y=float(base[1, 3])),
                )
            else:
                self.emit("expired", stamp=stamp, reason="projection_exceeded_capture_age")
        except TransformException:
            return
        except (ValueError, KeyError, TypeError, OverflowError, cv2.error) as exc:
            self.emit(
                "rejected", stamp=stamp, optical_frame=key[1], reason=str(exc), **getattr(exc, "details", {})
            )
        self.pending = None


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rgb", default="/oakd/rgb/image_raw/compressed")
    parser.add_argument("--depth", default="/oakd/stereo/image_raw")
    parser.add_argument("--info", default="/oakd/rgb/camera_info")
    args, ros_args = parser.parse_known_args()
    rclpy.init(args=ros_args)
    node = MetricAdvisor(args.rgb, args.depth, args.info)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
