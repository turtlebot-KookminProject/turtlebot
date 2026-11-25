"""Local tests of depth transport, detector sampling and ROS-free replay."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sil.render import Scene
from wireless import depth_ir_eval as evaluator


SCRIPT = Path(evaluator.__file__).resolve()
OPTICAL_FRAME = "oakd_rgb_camera_optical_frame"


def header(nanoseconds):
    seconds, remainder = divmod(nanoseconds, 1_000_000_000)
    return SimpleNamespace(frame_id=OPTICAL_FRAME,
                           stamp=SimpleNamespace(sec=seconds, nanosec=remainder))


def raw_message(pixels, encoding="16UC1", stamp=1_000_000_000):
    height, width = pixels.shape
    return SimpleNamespace(header=header(stamp), encoding=encoding, height=height, width=width,
                           step=pixels.strides[0], is_bigendian=pixels.dtype.byteorder == ">",
                           data=pixels.tobytes())


def png_message(pixels, encoding="16UC1", quant_a=0., quant_b=0.):
    ok, png = cv2.imencode(".png", pixels)
    assert ok
    return SimpleNamespace(format=f"{encoding}; compressedDepth png",
                           data=struct.pack("<iff", 0, quant_a, quant_b) + png.tobytes())


def camera_transform(matrix):
    x, y, z, w = Rotation.from_matrix(matrix[:3, :3]).as_quat()
    tx, ty, tz = matrix[:3, 3]
    return SimpleNamespace(translation=SimpleNamespace(x=tx, y=ty, z=tz),
                           rotation=SimpleNamespace(x=x, y=y, z=z, w=w))


class DepthIrEvalTest(unittest.TestCase):
    def test_cli_help_without_site_packages(self):
        for subcommand in ([], ["record"], ["eval"]):
            with self.subTest(subcommand=subcommand):
                proc = subprocess.run([sys.executable, "-B", "-S", str(SCRIPT), *subcommand, "--help"],
                                      check=True, capture_output=True, text=True)
                self.assertIn("usage:", proc.stdout)

    def test_raw_handles_padded_big_endian_rows_and_float_depth(self):
        padded = np.array([[0, 800, 65535], [2345, 1200, 65535]], dtype=">u2")
        msg = raw_message(padded)
        msg.width = 2
        np.testing.assert_allclose(evaluator.decode_raw_depth(msg), [[0, .8], [2.345, 1.2]])

        metres = np.array([[np.nan, 1.25], [np.inf, .75]], dtype=">f4")
        out = evaluator.decode_raw_depth(raw_message(metres, "32FC1"))
        np.testing.assert_array_equal(out, metres)
        self.assertEqual(out.dtype, np.float32)

    def test_compressed_png_decodes_mm_and_inverse_metres(self):
        mm = np.array([[0, 800], [2345, 1200]], np.uint16)
        np.testing.assert_array_equal(evaluator.decode_compressed_depth(png_message(mm)),
                                      evaluator.decode_raw_depth(raw_message(mm)))
        encoded = np.array([[0, 50], [30, 10]], np.uint16)
        msg = png_message(encoded, "32FC1", quant_a=80., quant_b=10.)
        np.testing.assert_array_equal(evaluator.decode_compressed_depth(msg), [[np.nan, 2.], [4., np.nan]])
        msg.data = msg.data[:12]
        with self.assertRaisesRegex(ValueError, "missing its PNG"):
            evaluator.decode_compressed_depth(msg)

    def test_sampling_uses_focal_length_and_checks_alignment(self):
        image = np.arange(30 * 70, dtype=np.uint16).reshape(30, 70)
        msg = raw_message(image)
        info = SimpleNamespace(width=70, height=30, header=header(900_000_000),
                               k=[760., 0., 35., 0., 760., 15., 0., 0., 1.])
        pose = camera_transform(np.eye(4))
        frame = evaluator.sample_frame(msg, info, pose, evaluator.decode_raw_depth)
        self.assertEqual(evaluator.pixel_stride(frame.k), 18)
        np.testing.assert_array_equal(frame.depth_m, evaluator.decode_raw_depth(msg)[9::18, 9::18])
        self.assertEqual(frame.info_stamp, 900_000_000)
        info.width = 69
        with self.assertRaisesRegex(ValueError, "matching dimensions"):
            evaluator.sample_frame(msg, info, pose, evaluator.decode_raw_depth)
        info.width, info.header.frame_id = 70, "wrong_optical_frame"
        with self.assertRaisesRegex(ValueError, "matching dimensions and frame IDs"):
            evaluator.sample_frame(msg, info, pose, evaluator.decode_raw_depth)

    def test_odom_record_retries_exact_tf_and_drains_delayed_samples(self):
        first, second = 1_000_000_003, 1_400_000_003
        image = np.full((3, 4), 1700, np.uint16)
        info = SimpleNamespace(width=4, height=3, header=header(first),
                               k=[80., 0., 2., 0., 80., 1., 0., 0., 1.])
        image_topic, info_topic = "/oakd/stereo/image_raw", "/oakd/rgb/camera_info"
        events = iter([
            [(info_topic, info), (image_topic, raw_message(image, stamp=0))],
            [(image_topic, raw_message(image, stamp=first))],
            [(image_topic, raw_message(image, stamp=first + 100_000_000))],
            [(image_topic, raw_message(image, stamp=second))],
        ])
        subscriptions, lookups = {}, []
        node, listener = Mock(), Mock()
        wall_time = 0.

        def subscribe(_type, topic, callback, _qos):
            subscriptions[topic] = callback
            return topic

        def spin_once(_node, timeout_sec):
            nonlocal wall_time
            wall_time += timeout_sec
            for topic, msg in next(events, []):
                subscriptions[topic](msg)

        class MissingTransform(Exception):
            pass

        def lookup(target, source, stamp):
            stamp = evaluator.stamp_ns(stamp)
            lookups.append((target, source, stamp))
            if wall_time < {first: .14, second: .29}[stamp]:
                raise MissingTransform("transform has not arrived yet")
            matrix = np.eye(4)
            matrix[0, 3] = float(stamp == second)
            return SimpleNamespace(transform=camera_transform(matrix))

        node.create_subscription.side_effect = subscribe
        node.destroy_subscription.side_effect = subscriptions.pop
        ros = {
            "rclpy": SimpleNamespace(init=Mock(), try_shutdown=Mock(), create_node=Mock(return_value=node),
                                     spin_once=spin_once),
            "rclpy.executors": SimpleNamespace(ExternalShutdownException=type("Shutdown", (Exception,), {})),
            "rclpy.qos": SimpleNamespace(DurabilityPolicy=SimpleNamespace(TRANSIENT_LOCAL=1),
                                         QoSProfile=Mock(), qos_profile_sensor_data=object()),
            "rclpy.time": SimpleNamespace(Time=SimpleNamespace(from_msg=lambda stamp: stamp)),
            "nav_msgs.msg": SimpleNamespace(OccupancyGrid=object()),
            "sensor_msgs.msg": SimpleNamespace(CameraInfo=object(), CompressedImage=object(), Image=object()),
            "tf2_ros": SimpleNamespace(Buffer=Mock(return_value=SimpleNamespace(lookup_transform=lookup)),
                                       TransformException=MissingTransform,
                                       TransformListener=Mock(return_value=listener)),
        }
        with TemporaryDirectory() as temp:
            path = Path(temp) / "capture.npz"
            with (patch.dict(sys.modules, ros), patch.object(evaluator.time, "monotonic", lambda: wall_time),
                  redirect_stdout(io.StringIO()) as stdout):
                rc = evaluator.main(["record", str(path), "--fixed-frame", "odom", "--seconds", ".21"])
            self.assertEqual(rc, 0)
            summary = json.loads(stdout.getvalue())
            self.assertEqual(summary["recorded"], 2)
            self.assertEqual(summary["dropped"], {"invalid_depth_header": 1})
            self.assertFalse(summary["map_saved"])
            self.assertEqual(set(lookups), {("odom", OPTICAL_FRAME, first), ("odom", OPTICAL_FRAME, second)})
            self.assertGreater(lookups.count(("odom", OPTICAL_FRAME, second)), 1)
            with np.load(path, allow_pickle=False) as archive:
                np.testing.assert_array_equal(archive["depth_stamps_ns"], [first, second])
                np.testing.assert_array_equal(archive["translation"][:, 0], [0., 1.])

    def test_static_sil_depth_replays_without_map_and_with_wall_masking(self):
        world = {"geometry": [{"name": "desk_panel", "center": [1.75, 0., .53],
                               "size": [.10, .85, .46]}], "targets": []}
        scene = Scene(world, "1280x720")
        matrix = np.array([[0., 0., 1., 0.], [-1., 0., 0., 0.],
                           [0., -1., 0., .24], [0., 0., 0., 1.]])
        _, image = scene.render(matrix)
        pose = camera_transform(matrix)
        info = SimpleNamespace(width=scene.width, height=scene.height, k=scene.k.ravel(),
                               header=header(1_000_000_000))
        stamps = [1_100_000_003, 1_500_000_003]
        frames = [evaluator.sample_frame(raw_message(image, stamp=stamp), info, pose,
                                         evaluator.decode_raw_depth) for stamp in stamps]
        with TemporaryDirectory() as temp:
            path = Path(temp) / "sil.npz"
            evaluator.save_recording(path, frames[:1], "odom", None)
            once = evaluator.replay(path)
            self.assertEqual((once["raised_points"], once["furniture_ends"]), (0, 0))

            evaluator.save_recording(path, frames, "odom", None)
            with np.load(path, allow_pickle=False) as data:
                np.testing.assert_array_equal(data["depth_stamps_ns"], stamps)
                np.testing.assert_array_equal(data["image_shapes"], [[720, 1280], [720, 1280]])
                self.assertEqual(data["depth_m"].shape, (2, 30, 53))
                np.testing.assert_allclose(data["translation"], [matrix[:3, 3]] * 2)
            proc = subprocess.run([sys.executable, "-B", str(SCRIPT), "eval", str(path)],
                                  check=True, capture_output=True, text=True)
            result = json.loads(proc.stdout)
            self.assertEqual(result["map_source"], "depth_only")
            self.assertEqual(result["fixed_frame"], "odom")
            self.assertGreater(result["raised_points"], 0)
            self.assertEqual(result["furniture_ends_by_source"], {"depth": 1})
            self.assertEqual(result["furniture_ends"], 1)

            grid = np.zeros((120, 140), np.int8)
            grid[:, 74] = 100  # x = 1.70 m, now a mapped wall instead of a free-space panel.
            evaluator.save_recording(path, frames, "map", (grid, .05, (-2., -3., 0.)))
            mapped = evaluator.replay(path)
            self.assertEqual(mapped["map_source"], "recorded")
            self.assertEqual(mapped["raised_points"], result["raised_points"])
            self.assertEqual(mapped["furniture_ends"], 0)


if __name__ == "__main__":
    unittest.main()
