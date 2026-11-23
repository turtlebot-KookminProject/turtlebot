"""Publish compact floor-object hypotheses from registered OAK-D depth on the Mac."""

import argparse
from collections import OrderedDict
import json
import math
import time

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String
from tf2_ros import Buffer, TransformListener, TransformException

from compact_detector import CompactObjectDetector
from sensor_geometry import depth_array, matrix, rectification, stamp_key
from tracks import Tracks


def camera_grid(msg, info):
    z = depth_array(msg)
    if msg.width * info.height != msg.height * info.width or (
        info.height,
        info.width,
    ) not in ((360, 640), (720, 1280)):
        raise ValueError("calibration_dimensions")
    k = np.array(info.k, dtype=float).reshape(3, 3)
    if not np.isfinite(k).all() or min(k[0, 0], k[1, 1]) <= 0:
        raise ValueError("invalid_calibration")
    d = np.asarray(info.d)
    if not np.isfinite(d).all():
        raise ValueError("distortion")
    if np.any(abs(d) > 1e-7):
        if info.distortion_model not in ("plumb_bob", "rational_polynomial") or len(
            d
        ) not in (4, 5, 8):
            raise ValueError("distortion_model")
        # Cached rectification expects the pinhole matrix in the full 1280-pixel RGB grid.
        k_full = k.copy()
        k_full[:2] *= 1280.0 / info.width
        maps = rectification(tuple(k_full.ravel()), tuple(d), msg.width, msg.height)
        z = cv2.remap(
            z,
            *maps,
            cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=float("nan"),
        )
    k[:2] *= msg.width / info.width
    return z, k


class ObjectAdvisor(Node):
    def __init__(self, depth, info):
        super().__init__("mac_compact_object_advisor")
        self.model = CompactObjectDetector()
        self.tracks = Tracks()
        self.buffer = Buffer()
        self.listener = TransformListener(self.buffer, self)
        self.depth = None
        self.info = OrderedDict()
        self.last_stamp = None
        self.source_frame = None
        self.out = self.create_publisher(String, "/demo/mac_compact_objects", 5)
        self.create_subscription(
            Image, depth, self.receive_depth, qos_profile_sensor_data
        )
        self.create_subscription(
            CameraInfo, info, self.receive_info, qos_profile_sensor_data
        )
        self.create_timer(0.04, self.tick)

    def emit(self, status, **values):
        self.out.publish(
            String(data=json.dumps(dict(status=status, **values), allow_nan=False))
        )

    def receive_depth(self, m):
        key = stamp_key(m.header.stamp, m.header.frame_id)
        if not key[1] or key[0] <= 0:
            return
        if self.source_frame != key[1]:
            self.tracks = Tracks()
            self.source_frame = key[1]
            self.last_stamp = None
            self.depth = None
        if self.last_stamp is not None and key[0] - self.last_stamp < 850_000_000:
            return
        if self.depth is None or key[0] > self.depth[0][0]:
            self.depth = (key, m)

    def receive_info(self, m):
        self.info[stamp_key(m.header.stamp, m.header.frame_id)] = m
        while len(self.info) > 48:
            self.info.popitem(last=False)

    def tick(self):
        if self.depth is None:
            return
        key, m = self.depth
        age = (self.get_clock().now().nanoseconds - key[0]) * 1e-9
        if not 0 <= age <= 1.0:
            self.depth = None
            self.emit("expired", stamp_ns=key[0])
            return
        if key not in self.info:
            return
        stamp = Time(nanoseconds=key[0], clock_type=self.get_clock().clock_type)
        try:
            mount = matrix(
                self.buffer.lookup_transform("base_link", key[1], stamp).transform
            )
            odom = matrix(
                self.buffer.lookup_transform("odom", "base_link", stamp).transform
            )
            base = matrix(
                self.buffer.lookup_transform("map", "base_link", stamp).transform
            )
        except TransformException:
            return
        except ValueError as exc:
            self.depth = None
            self.emit("rejected", stamp_ns=key[0], reason=str(exc))
            return
        self.last_stamp = key[0]
        self.depth = None
        try:
            t0 = time.monotonic()
            z, k = camera_grid(m, self.info[key])
            objects = self.model.detect(z, k, mount)
            for i, o in enumerate(objects):
                o["index"] = i
            pose = (*odom[:2, 3], math.atan2(odom[1, 0], odom[0, 0]))
            self.tracks.update(key[0] * 1e-9, objects, pose)
            for o in objects:
                o["center_map_m"] = (base @ np.r_[o["center_base_m"], 1])[:3].tolist()
                o["visible_point_map_m"] = (base @ np.r_[o["visible_point_base_m"], 1])[
                    :3
                ].tolist()
                o["corroborated"] = o.pop("prior_index") is not None
                o.pop("index")
            self.emit(
                "observed",
                stamp_ns=key[0],
                frame_id="map",
                optical_frame=key[1],
                objects=objects,
                processing_s=time.monotonic() - t0,
            )
        except (ValueError, cv2.error) as exc:
            self.emit("rejected", stamp_ns=key[0], reason=str(exc))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--depth", default="/oakd/stereo/image_raw")
    parser.add_argument("--info", default="/oakd/rgb/camera_info")
    args, ros = parser.parse_known_args()
    rclpy.init(args=ros)
    node = ObjectAdvisor(args.depth, args.info)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
