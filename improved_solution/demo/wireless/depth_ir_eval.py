#!/usr/bin/env python3
"""Record aligned depth and replay the demo's raised-surface and furniture-end detectors."""

from __future__ import annotations

import argparse
from collections import Counter, deque
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import struct
import sys
from tempfile import NamedTemporaryFile
import time
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from numpy.typing import NDArray


DEPTH_TOPIC = "/oakd/stereo/image_raw"
INFO_TOPIC = "/oakd/rgb/camera_info"
SAMPLE_PERIOD_NS = 400_000_000  # demo_autopilot._observe_raised
PAIR_WAIT_SEC = 1.0


def stamp_ns(stamp):
    return stamp.sec * 1_000_000_000 + stamp.nanosec


def decode_raw_depth(msg):
    import numpy as np

    encodings = {"16UC1": "u2", "32FC1": "f4"}
    if msg.encoding not in encodings:
        raise ValueError(f"unsupported depth encoding {msg.encoding!r}")
    dtype = np.dtype(encodings[msg.encoding]).newbyteorder(">" if msg.is_bigendian else "<")
    if (msg.height <= 0 or msg.width <= 0 or msg.step < msg.width * dtype.itemsize
            or len(msg.data) != msg.height * msg.step):
        raise ValueError("invalid raw depth image dimensions or row step")
    image = np.ndarray((msg.height, msg.width), dtype=dtype, buffer=msg.data,
                       strides=(msg.step, dtype.itemsize))
    if msg.encoding == "16UC1":
        return image.astype(np.float32) * 0.001
    return image.astype(np.float32, copy=False)


def decode_compressed_depth(msg):
    import cv2
    import numpy as np

    encoding, _, transport = msg.format.partition(";")
    encoding, transport = encoding.strip().upper(), transport.lower().split()
    if encoding not in ("16UC1", "32FC1") or transport not in (
            ["compresseddepth"], ["compresseddepth", "png"]):
        raise ValueError(f"unsupported compressedDepth format {msg.format!r}; use a raw republisher for RVL")
    # compressed_depth_image_transport prefixes the PNG with its 12-byte ConfigHeader.
    header = struct.Struct("<iff")
    data = memoryview(msg.data)
    if data[header.size:header.size + 8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("compressedDepth payload is missing its PNG")
    try:
        image = cv2.imdecode(np.frombuffer(data[header.size:], np.uint8), cv2.IMREAD_UNCHANGED)
    except cv2.error as exc:
        raise ValueError("compressedDepth PNG decode failed") from exc
    if image is None or image.dtype != np.uint16 or image.ndim != 2:
        raise ValueError("compressedDepth PNG must decode to a 16-bit grayscale image")
    if encoding == "16UC1":
        return image.astype(np.float32) * 0.001
    _, quant_a, quant_b = header.unpack_from(data)
    if not math.isfinite(quant_a) or quant_a <= 0 or not math.isfinite(quant_b):
        raise ValueError("invalid compressedDepth inverse-depth parameters")
    denominator = image.astype(np.float32) - quant_b
    return np.divide(quant_a, denominator, out=np.full(image.shape, np.nan, np.float32),
                     where=(image != 0) & (denominator > 0))


def pixel_stride(k):
    return max(1, round(float(k[0, 0]) * .02356))  # demo's fixed angular spacing


@dataclass(frozen=True)
class DepthFrame:
    stamp: int
    info_stamp: int
    optical_frame: str
    image_shape: tuple[int, int]
    k: NDArray
    translation: tuple
    quaternion: tuple
    depth_m: NDArray


def sample_frame(msg, info, transform, decode):
    import numpy as np

    depth = decode(msg)
    if depth.shape != (info.height, info.width) or msg.header.frame_id != info.header.frame_id:
        raise ValueError("aligned depth and CameraInfo must have matching dimensions and frame IDs")
    k = np.asarray(info.k, float).reshape(3, 3)
    if not np.isfinite(k).all() or min(k[0, 0], k[1, 1]) <= 0:
        raise ValueError("CameraInfo has invalid pinhole intrinsics")
    stride = pixel_stride(k)
    t, q = transform.translation, transform.rotation
    translation = (t.x, t.y, t.z)
    quaternion = (q.x, q.y, q.z, q.w)
    if not all(map(math.isfinite, translation + quaternion)) or not any(quaternion):
        raise ValueError("invalid camera transform")
    return DepthFrame(stamp_ns(msg.header.stamp), stamp_ns(info.header.stamp), msg.header.frame_id,
                      depth.shape, k, translation, quaternion,
                      depth[stride // 2::stride, stride // 2::stride].copy())


def save_recording(path, frames, fixed_frame, occupancy):
    import numpy as np

    arrays = dict(
        fixed_frame=fixed_frame,
        depth_stamps_ns=[f.stamp for f in frames],
        camera_info_stamps_ns=[f.info_stamp for f in frames],
        optical_frames=[f.optical_frame for f in frames],
        image_shapes=[f.image_shape for f in frames],
        camera_k=[f.k for f in frames],
        translation=[f.translation for f in frames],
        quaternion_xyzw=[f.quaternion for f in frames],
        depth_m=np.stack([f.depth_m for f in frames]),
    )
    if occupancy is not None:
        arrays["map_grid"], arrays["map_resolution"], arrays["map_origin"] = occupancy
    with NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as temp:
        temp_path = Path(temp.name)
        try:
            np.savez_compressed(temp, **arrays)
            temp.close()
            os.replace(temp_path, path)
        finally:
            temp_path.unlink(missing_ok=True)


def record(args, ros_args):
    try:
        import rclpy
        from nav_msgs.msg import OccupancyGrid
        from rclpy.executors import ExternalShutdownException
        from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
        from rclpy.time import Time
        from sensor_msgs.msg import CameraInfo, CompressedImage, Image
        from tf2_ros import Buffer, TransformException, TransformListener
    except ImportError as exc:
        raise RuntimeError("record requires a sourced ROS 2 environment") from exc

    import numpy as np
    from scipy.spatial.transform import Rotation

    compressed = args.transport == "compressedDepth"
    depth_topic = args.depth_topic or (DEPTH_TOPIC + "/compressedDepth" if compressed else DEPTH_TOPIC)
    decode = decode_compressed_depth if compressed else decode_raw_depth
    frames, calibrations, pending = [], {}, deque()
    drop_reasons = Counter()
    last_error = None
    received = 0
    next_sample = 1  # A zero ROS stamp means "latest" to TF.
    occupancy = None

    def on_depth(msg):
        nonlocal next_sample, received
        if time.monotonic() >= end:
            return
        received += 1
        stamp = stamp_ns(msg.header.stamp)
        if stamp <= 0 or not msg.header.frame_id:
            drop_reasons["invalid_depth_header"] += 1
        elif stamp >= next_sample:
            next_sample = stamp + SAMPLE_PERIOD_NS
            pending.append((msg, time.monotonic() + PAIR_WAIT_SEC))

    def on_info(msg):
        # CameraInfo calibration can be reused across stamps, as in the demo.
        # sample_frame also checks that dimensions agree before storing it.
        calibrations[msg.header.frame_id] = msg

    def on_map(msg):
        nonlocal occupancy
        if (msg.header.frame_id == args.fixed_frame and msg.info.resolution > 0
                and msg.info.height > 0 and msg.info.width > 0
                and len(msg.data) == msg.info.height * msg.info.width):
            origin = msg.info.origin
            q = origin.orientation
            try:
                yaw = Rotation.from_quat((q.x, q.y, q.z, q.w)).as_euler("zyx")[0]
            except ValueError:
                return
            occupancy = (np.asarray(msg.data, dtype=np.int8).reshape(msg.info.height, msg.info.width),
                         msg.info.resolution, (origin.position.x, origin.position.y, yaw))

    def collect_ready():
        nonlocal last_error
        while pending:
            msg, deadline = pending[0]
            info = calibrations.get(msg.header.frame_id)
            try:
                if info is None:
                    raise TransformException(f"no CameraInfo for {msg.header.frame_id}")
                pose = tf.lookup_transform(args.fixed_frame, msg.header.frame_id,
                                           Time.from_msg(msg.header.stamp)).transform
            except TransformException as exc:
                if time.monotonic() < deadline:
                    return  # Keep spinning so delayed TF / CameraInfo can arrive.
                drop_reasons["camera_info" if info is None else "exact_time_tf"] += 1
                last_error = str(exc)
            else:
                try:
                    frame = sample_frame(msg, info, pose, decode)
                    if frames and frame.depth_m.shape != frames[0].depth_m.shape:
                        raise ValueError("sample dimensions changed during the recording")
                except ValueError as exc:
                    drop_reasons["invalid_depth_or_calibration"] += 1
                    last_error = str(exc)
                else:
                    frames.append(frame)
            pending.popleft()

    rclpy.init(args=ros_args)
    try:
        node = rclpy.create_node("depth_ir_eval")
        try:
            tf = Buffer(node=node)
            listener = TransformListener(tf, node)
            depth_subscription = node.create_subscription(
                CompressedImage if compressed else Image, depth_topic, on_depth, qos_profile_sensor_data)
            node.create_subscription(CameraInfo, args.camera_info_topic, on_info, qos_profile_sensor_data)
            if args.map_topic:
                map_qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
                node.create_subscription(OccupancyGrid, args.map_topic, on_map, map_qos)
            end = time.monotonic() + args.seconds
            while time.monotonic() < end:
                rclpy.spin_once(node, timeout_sec=.05)
                collect_ready()
            # Finish pairing frames from the capture window while still receiving TF.
            node.destroy_subscription(depth_subscription)
            while pending:
                rclpy.spin_once(node, timeout_sec=.05)
                collect_ready()
            listener.unregister()
        finally:
            node.destroy_node()
    except ExternalShutdownException as exc:
        raise KeyboardInterrupt from exc
    finally:
        rclpy.try_shutdown()

    summary = dict(depth_topic=depth_topic, fixed_frame=args.fixed_frame, received=received,
                   recorded=len(frames), dropped=dict(drop_reasons), map_saved=occupancy is not None)
    if last_error is not None:
        summary["last_drop"] = last_error
    if not frames:
        raise RuntimeError(f"no usable depth frames: {json.dumps(summary)}")
    save_recording(args.output, frames, args.fixed_frame, occupancy)
    print(json.dumps(dict(summary, output=str(args.output)), indent=2))


def replay(path):
    import numpy as np
    from scipy.spatial.transform import Rotation

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from furniture_ends import FurnitureEnds
    from raised_surfaces import RaisedLayer

    layer = RaisedLayer(track_geometry=True)
    with np.load(path, allow_pickle=False) as archive:
        stamps = archive["depth_stamps_ns"]
        if not len(stamps) or np.any(np.diff(stamps) < SAMPLE_PERIOD_NS):
            raise ValueError("recording needs increasing depth stamps spaced at least 0.4 s apart")
        for _, depth, k, translation, quat in zip(stamps, archive["depth_m"], archive["camera_k"],
                                                 archive["translation"], archive["quaternion_xyzw"],
                                                 strict=True):
            # This is the sampled lattice and pinhole projection in _observe_raised.
            rows, cols = np.nonzero(np.isfinite(depth) & (depth > .2) & (depth < layer.max_range))
            z = depth[rows, cols]
            stride = pixel_stride(k)
            u, v = cols * stride + stride // 2, rows * stride + stride // 2
            points = np.column_stack(((u - k[0, 2]) * z / k[0, 0],
                                      (v - k[1, 2]) * z / k[1, 1], z))
            if len(points):
                layer.add(Rotation.from_quat(quat).apply(points) + translation, camera_xy=translation[:2])

        xyz, _ = layer.geometry()
        mapped = "map_grid" in archive
        memory = FurnitureEnds(.15, .25)  # Demo defaults.
        if mapped:
            memory.refresh(archive["map_grid"], float(archive["map_resolution"]),
                           archive["map_origin"], layer, map_version=0)
        elif len(xyz):
            # detect_ends needs grid bounds. Cover only the observed geometry
            # with an all-free grid so it can run its depth-panel branch.
            cells = np.floor(xyz[:, :2] / layer.cell).astype(int)
            lo, hi = cells.min(axis=0) - 1, cells.max(axis=0) + 1
            grid = np.zeros(tuple((hi - lo + 1)[::-1]), np.int8)
            origin_x, origin_y = lo * layer.cell
            memory.refresh(grid, layer.cell, (origin_x, origin_y, 0.), layer, map_version=0)

        return dict(fixed_frame=str(archive["fixed_frame"]), frames=len(stamps),
                    map_source="recorded" if mapped else "depth_only",
                    raised_points=len(xyz), raised_cells=len(layer.cells),
                    furniture_ends=len(memory.current),
                    furniture_ends_by_source=dict(Counter(record.end.sensor for record in memory.current)))


def positive_seconds(value):
    seconds = float(value)
    if not math.isfinite(seconds) or seconds <= 0:
        raise argparse.ArgumentTypeError("seconds must be finite and positive")
    return seconds


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    capture = commands.add_parser("record", help="subscribe to depth, CameraInfo, TF and optional map",
                                  epilog="Use --fixed-frame odom for static SIL or field capture without SLAM. "
                                         "The wireless bridge uses --transport compressedDepth.")
    capture.add_argument("output", type=Path, help="output .npz recording")
    capture.add_argument("--seconds", type=positive_seconds, default=12.0, help="capture time (default 12 s)")
    capture.add_argument("--fixed-frame", default="map", help="exact-time TF target (default map)")
    capture.add_argument("--transport", choices=("raw", "compressedDepth"), default="raw",
                         help="raw aligned depth by default, or compressedDepth PNG")
    capture.add_argument("--depth-topic", help=f"default {DEPTH_TOPIC}, with /compressedDepth for PNG")
    capture.add_argument("--camera-info-topic", default=INFO_TOPIC, help=f"default {INFO_TOPIC}")
    capture.add_argument("--map-topic", default="/map", help="optional occupancy grid in the fixed frame (default /map)")
    offline = commands.add_parser("eval", help="report detector counts from an .npz without ROS",
                                  epilog="Raised points are confirmed 3-D bins. "
                                         "Depth-only counts lack the recorded map's LiDAR wall filtering.")
    offline.add_argument("input", type=Path, help="recorded .npz file")
    argv = list(sys.argv[1:] if argv is None else argv)
    ros_index = argv.index("--ros-args") if "--ros-args" in argv else len(argv)
    args = parser.parse_args(argv[:ros_index])
    try:
        if args.mode == "record":
            if args.output.suffix.lower() != ".npz":
                parser.error("record output must have a .npz extension")
            record(args, argv[ros_index:])
        else:
            if ros_index != len(argv):
                parser.error("--ros-args is only available when recording")
            print(json.dumps(replay(args.input), indent=2))
    except KeyboardInterrupt:
        return 130
    except (ImportError, KeyError, OSError, RuntimeError, ValueError) as exc:
        print(f"{parser.prog}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
