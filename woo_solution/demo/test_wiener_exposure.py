"""Motion retry contracts with the real pairing, TF, RGB-D and hint callbacks."""

import json
import os
import runpy
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import cv2
import numpy as np
import test_rgb_transport as transport
from osp_tb4 import motion_rgb
from osp_tb4.core import MIN_CONFIRM_EDGE_PX, aruco_components

K = np.array([[1000.0, 0.0, 640.0], [0.0, 1000.0, 360.0], [0.0, 0.0, 1.0]])
EMPTY = ([], None, [])


def marker():
    return NS(header=NS(), pose=NS(position=NS(), orientation=NS()), scale=NS(), color=NS())


marker.ARROW, marker.SPHERE, marker.ADD = 0, 2, 0


def marker_array(markers=None):
    return NS(markers=[] if markers is None else markers)


def tag(edge):
    x, y = 600, 320
    c = np.float32([[[x, y], [x + edge, y], [x + edge, y + edge], [x, y + edge]]])
    return [c], np.int32([[113]]), []


class ExposureTests(unittest.TestCase):
    def setUp(self):
        f = transport.DetectorTest()
        f.setUp()
        self.addCleanup(f.doCleanups)
        self.fixture = f
        self.frame = np.full((720, 1280, 3), 235, np.uint8)
        self.depth = np.full((360, 640), 1000, np.uint16)
        self.h = transport.header(ns=300_000_000)
        self.dep = NS(header=self.h, width=640, height=360, encoding="16UC1")
        messages = patch.dict(f.detector.process_pair.__globals__, Marker=marker, MarkerArray=marker_array)
        messages.start()
        self.addCleanup(messages.stop)

    def node(self, **params):
        self.fixture.params.update(
            motion_published_retry=True, marker_hints=True, motion_retry_min_interval_s=0.0
        )
        self.fixture.params.update(params)
        with patch.dict(os.environ, TB4_EXPOSURE_TIMING=""):
            n = self.fixture.detector()
        n.info(NS(k=K))
        n.detector = Mock()
        n.detector.detectMarkers.return_value = EMPTY
        n.bridge.imgmsg_to_cv2.return_value = self.depth
        n.tf.lookup_transform.return_value.transform = NS(
            translation=NS(x=0.0, y=0.0, z=0.0), rotation=NS(x=-0.5, y=0.5, z=-0.5, w=0.5)
        )
        n.get_logger = Mock()
        return n

    def odom(self, n, yaw=-1.0, header=None):
        n._on_odom(NS(header=header or self.h, twist=NS(twist=NS(angular=NS(z=yaw)))))

    def test_default_legacy_retry_and_master_off(self):
        n = self.node()
        self.assertFalse(n.motion_exposure_sync or n.motion_wiener_gray)
        self.assertIs(n.restore, motion_rgb.restore_bgr)
        self.assertEqual(n.motion_exposure_sec, 0.025)
        self.odom(n)
        n.restore = Mock(return_value=(None, {"status": "image_gate"}))
        n.process_pair((self.h, self.frame), self.dep)
        self.assertEqual(n.restore.call_args.kwargs, {"yaw_rate_z": -1.0})
        self.fixture.params["motion_published_retry"] = False
        self.fixture.params["motion_wiener_gray"] = True
        self.assertIsNone(self.fixture.detector().restore)

    def test_v45_pinned_launch_profile(self):
        arm = json.loads((Path(__file__).parent / "field_arms" /
                          "cand_hc_combo_v113_clean_rp40_v45_sim.json").read_text())
        overrides = arm["overrides"]
        # The frozen launch file only forwards the master switch to the detector.
        params = {"motion_published_retry": overrides["motion_published_retry"], "marker_hints": False}
        with patch.dict(os.environ, arm["extra_env"], TB4_AUTOPILOT_PARAMS=json.dumps(overrides)):
            n = self.node(**params)
            self.assertTrue(n.motion_exposure_sync and n.motion_wiener_gray)
            self.assertIs(n.restore, motion_rgb.restore_gray)
            self.assertIsNone(n.hint_pub)
            self.odom(n, yaw=-0.4)
            n.restore = Mock(return_value=(None, {"status": "image_gate"}))
            n.process_pair((self.h, self.frame), self.dep)
            self.assertEqual(n.restore.call_args.args[0].shape, (720, 1280))
            self.assertEqual(n.restore.call_args.kwargs["exposure_s"], 0.025)
            self.assertEqual(self.node(**params, motion_exposure_sec=0.008).motion_exposure_sec, 0.008)
            os.environ["TB4_MOTION_PARAMS_FROM_ENV"] = "0"
            self.assertIs(self.node(**params).restore, motion_rgb.restore_bgr)

    def test_motion_environment_cannot_interrupt_ros_declarations(self):
        valid = '{"motion_wiener_gray":true,"motion_exposure_sync":true,"motion_exposure_sec":0.025}'
        profiles = (valid, '{"motion_wiener_gray":', "[]", '{"motion_wiener_gray":"true"}',
                    '{"motion_exposure_sec":0.060}', '{"motion_exposure_sec":NaN}', "")
        ros = {"motion_wiener_gray": False, "motion_exposure_sync": True, "motion_exposure_sec": 0.008}
        for mode in (None, "0", "1"):
            for raw in profiles:
                for explicit in (False, True):
                    with self.subTest(mode=mode, raw=raw, explicit=explicit), patch.dict(
                        os.environ, TB4_AUTOPILOT_PARAMS=raw
                    ), patch.dict(self.fixture.params):
                        if mode is None:
                            os.environ.pop("TB4_MOTION_PARAMS_FROM_ENV", None)
                        else:
                            os.environ["TB4_MOTION_PARAMS_FROM_ENV"] = mode
                        n = self.node(**(ros if explicit else {}))
                        gray = mode == "1" and raw == valid and not explicit
                        self.assertIs(n.motion_wiener_gray, gray)
                        self.assertIs(n.motion_exposure_sync, explicit or gray)
                        self.assertEqual(n.motion_exposure_sec, 0.008 if explicit else 0.025)
                        self.assertIs(n.restore, motion_rgb.restore_gray if gray else motion_rgb.restore_bgr)

    def test_motion_environment_ignores_only_invalid_fields(self):
        for seconds in (True, None, -0.001, 0.051, "0.004", float("nan"), float("inf"), 0.004):
            raw = json.dumps({"motion_wiener_gray": 1, "motion_exposure_sync": True, "motion_exposure_sec": seconds})
            with self.subTest(seconds=seconds), patch.dict(
                os.environ, TB4_MOTION_PARAMS_FROM_ENV="1", TB4_AUTOPILOT_PARAMS=raw
            ):
                n = self.node()
                self.assertFalse(n.motion_wiener_gray)
                self.assertTrue(n.motion_exposure_sync)
                self.assertEqual(n.motion_exposure_sec, 0.004 if seconds == 0.004 else 0.0)

    def test_fixed_limit_and_frame_values_reach_both_restorers(self):
        for gray in (False, True):
            for sec in (0.004, 0.008, 0.023, 0.025):
                with self.subTest(gray=gray, sec=sec):
                    n = self.node(
                        motion_exposure_sync=not gray, motion_wiener_gray=gray, motion_exposure_sec=sec
                    )
                    self.odom(n)
                    self.assertIs(n.restore, motion_rgb.restore_gray if gray else motion_rgb.restore_bgr)
                    n.restore = Mock(return_value=(None, {"status": "image_gate"}))
                    for rgb, actual in [((self.h, self.frame), sec), ((self.h, self.frame, 0.017), 0.017)]:
                        n.process_pair(rgb, self.dep)
                        args, kwargs = n.restore.call_args
                        self.assertEqual(kwargs, {"yaw_rate_z": -1.0, "exposure_s": actual})
                        self.assertEqual(args[0].ndim, 2 if gray else 3)
                    self.assertEqual(n.restore.call_count, 2)

    def test_jpeg_exposure_stays_with_capture_in_either_order(self):
        n = self.node(motion_wiener_gray=True)
        self.odom(n)
        n.restore = Mock(return_value=(None, {"status": "image_gate"}))
        jpeg = cv2.imencode(".jpg", self.frame)[1].tobytes()
        early = transport.header(ns=290_000_000)
        n.rgb(NS(header=early, data=jpeg), exposure_s=0.008)
        n.depth(self.dep)
        n.rgb(NS(header=self.h, data=jpeg), exposure_s=0.023)
        n.depth(NS(header=early, width=640, height=360, encoding="16UC1"))
        later = transport.header(ns=310_000_000)
        n.rgb(NS(header=later, data=jpeg))
        n.depth(NS(header=later, width=640, height=360, encoding="16UC1"))
        self.assertEqual([c.kwargs["exposure_s"] for c in n.restore.call_args_list], [0.023, 0.008])
        self.assertEqual(n.metrics["motion_rgb_metadata_skip"], 1)

    def test_invalid_metadata_never_reaches_restore_or_legacy(self):
        for gray in (True, False):
            n = self.node(motion_wiener_gray=gray, motion_exposure_sync=True)
            n.restore = Mock(side_effect=AssertionError("unsafe retry"))
            bad = [0.0, float("nan"), float("inf"), -float("inf"), "0.5", True, None]
            for value in bad + [-0.008, 0.0501, 0.003, 0.033]:
                self.odom(n)
                n.process_pair((self.h, self.frame, value), self.dep)
            n.process_pair((self.h, self.frame), self.dep)
            for yaw in bad + [1.1, -2.0, 0.1]:
                n._odom_rates.clear()
                if yaw is not None:
                    self.odom(n, yaw)
                n.process_pair((self.h, self.frame, 0.008), self.dep)
            for h in (transport.header(ns=249_999_999), NS(stamp=NS(sec=0, nanosec=0))):
                n._odom_rates.clear()
                self.odom(n, header=h)
                n.process_pair((self.h, self.frame, 0.023), self.dep)
            n.restore.assert_not_called()
            n.pub.publish.assert_not_called()
            n.hint_pub.publish.assert_not_called()
            self.assertEqual(n._last_motion_retry, -float("inf"))

    def test_invalid_odom_blocks_nearby_valid_sample_at_capture(self):
        bad = [True, False, "0.8", "bad", 10**400, -(10**400), None]
        bad.extend([np.nan, np.inf, -np.inf, 0, -1.001, 1.001])
        for gray in (False, True):
            n = self.node(motion_exposure_sync=not gray, motion_wiener_gray=gray)
            n.restore = Mock(return_value=(None, {"status": "image_gate"}))
            for i, angular in enumerate([NS(z=v) for v in bad] + [NS()]):
                with self.subTest(gray=gray, case=i):
                    self.h.stamp.sec += 1
                    earlier = transport.header(ns=self.h.stamp.nanosec - 1_000_000)
                    earlier.stamp.sec = self.h.stamp.sec
                    self.odom(n, -0.8, earlier)
                    self.assertEqual(n._yaw_rate_at(self.h.stamp), -0.8)
                    n._on_odom(NS(header=self.h, twist=NS(twist=NS(angular=angular))))
                    self.assertIsNone(n._yaw_rate_at(self.h.stamp))
                    n.process_pair((self.h, self.frame, 0.008), self.dep)
                    n.restore.assert_not_called()
            self.assertEqual(n.detector.detectMarkers.call_count, len(bad) + 1)
            self.assertEqual(n.metrics["motion_rgb_metadata_skip"], len(bad) + 1)
            self.assertEqual(n._last_motion_retry, -float("inf"))
            n.hint_pub.publish.assert_not_called()
            n.pub.publish.assert_not_called()
            self.odom(n, -1)
            n.process_pair((self.h, self.frame, 0.008), self.dep)
            n.restore.assert_called_once()
            self.assertEqual(n.restore.call_args.kwargs["yaw_rate_z"], -1.0)
            self.odom(n, True)
            n.process_pair((self.h, self.frame, 0.008), self.dep)
            n.restore.assert_called_once()

    def test_retries_never_enter_quality_even_above_threshold(self):
        self.assertEqual(MIN_CONFIRM_EDGE_PX, 21.0)
        for gray in (True, False):
            for hints in (True, False):
                n = self.node(motion_wiener_gray=gray, motion_exposure_sync=True, marker_hints=hints)
                n.restore = Mock(
                    return_value=(self.frame[:, :, 0] if gray else self.frame, {"status": "retry"})
                )
                for i, edge in enumerate((16, 20, 21, 32, 72, 72, 72, 72, 72)):
                    h = transport.header(ns=100_000_000)
                    h.stamp.sec += i
                    self.odom(n, header=h)
                    n.detector.detectMarkers.side_effect = [EMPTY, tag(edge)]
                    n.process_pair((h, self.frame, 0.023), NS(header=h, encoding="16UC1"))
                    self.assertEqual(n.detector.detectMarkers.call_args.args[0].ndim, 2)
                self.assertEqual(n.metrics["motion_rgb_hint_candidates"], 9)
                self.assertEqual(n.metrics["observations"], 0)
                n.pub.publish.assert_not_called()
                n.debug.publish.assert_not_called()
                self.assertFalse(
                    n.best_depth or n.seen or n.last_sample or n.phone_history or n.saved_restored_ids
                )
                self.assertFalse(list(n.output_dir.iterdir()))
                if hints:
                    self.assertEqual(n.hint_pub.publish.call_count, 9)
                    msg = n.hint_pub.publish.call_args.args[0].markers[0]
                    self.assertEqual((msg.ns, msg.id), ("aruco_hint", 113))
                    self.assertEqual(json.loads(msg.text)["reason"], "motion_rgb")
                else:
                    self.assertIsNone(n.hint_pub)

    def test_real_decoder_restores_hint_then_native_reobservation(self):
        n = self.node(motion_wiener_gray=True)
        n.dictionary, n.params, n.detector = aruco_components()
        draw = getattr(cv2.aruco, "generateImageMarker", None) or cv2.aruco.drawMarker
        image = np.full((720, 1280), 235, np.uint8)
        image[300:364, 600:664] = draw(n.dictionary, 113, 64)
        blurred = cv2.cvtColor(cv2.blur(image, (15, 1)), cv2.COLOR_GRAY2BGR)
        self.odom(n, yaw=0.6)
        n.process_pair((self.h, blurred, 0.025), self.dep)
        n.pub.publish.assert_not_called()
        n.hint_pub.publish.assert_called_once()
        hint = n.hint_pub.publish.call_args.args[0].markers[0]
        self.assertEqual((hint.id, json.loads(hint.text)["reason"]), (113, "motion_rgb"))
        self.assertFalse(n.seen or n.last_sample or n.phone_history)
        h = transport.header(ns=350_000_000)
        self.odom(n, "bad", h)
        n.process_pair((h, cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)), NS(header=h, encoding="16UC1"))
        n.pub.publish.assert_called_once()
        raw = n.pub.publish.call_args.args[0].markers[0]
        meta = json.loads(raw.text)
        self.assertEqual((raw.ns, raw.id), ("raw_aruco", 113))
        self.assertTrue(meta["quiet_zone_passed"])
        self.assertGreaterEqual(meta["minimum_edge_px"], MIN_CONFIRM_EDGE_PX)
        self.assertEqual(n.metrics["motion_rgb_retry"], 1)

    def test_native_precedence_including_rejected_and_provisional(self):
        n = self.node(motion_wiener_gray=True)
        self.odom(n)
        n.restore = Mock(side_effect=AssertionError("native marker already decoded"))
        for edge in (20, 21, 64):
            n.detector.detectMarkers.return_value = tag(edge)
            with patch.dict(
                n.process_pair.__globals__,
                quiet_zone_sides=lambda *_: 4,
                square_marker_candidate=lambda *_: True,
                ippe_square_pose=lambda *a, **k: None,
                marker_geometry=lambda *_, edge=edge: {
                    "size_m": 0.05,
                    "normal": np.array([0.0, 0.0, -1.0]),
                    "minimum_edge_px": edge,
                },
            ):
                n.process_pair((self.h, self.frame, 0.008), self.dep)
            msg = n.pub.publish.call_args.args[0].markers[0]
            self.assertEqual((msg.ns, msg.id), ("raw_aruco", 113))
            self.assertEqual(json.loads(msg.text)["minimum_edge_px"], edge)
        self.assertEqual(n.metrics["provisional"], 1)
        self.depth.fill(0)
        n.process_pair((self.h, self.frame, 0.008), self.dep)
        n.restore.assert_not_called()
        self.assertEqual(n.detector.detectMarkers.call_count, 4)

    def test_invalid_depth_width_and_throttle(self):
        n = self.node(motion_wiener_gray=True)
        n.detector.detectMarkers.return_value = ([], np.array([], dtype=np.int32), [])
        n.motion_retry_min_interval = 10.0
        n.restore = Mock(return_value=(None, {"status": "image_gate"}))
        self.odom(n, yaw=0.8)
        n.process_pair((self.h, self.frame, 0.004), self.dep)
        self.depth.fill(0)
        n.process_pair((self.h, self.frame, 0.008), self.dep)
        n.restore.assert_not_called()
        self.depth.fill(1000)
        for _ in range(2):
            n.process_pair((self.h, self.frame, 0.008), self.dep)
        n.restore.assert_called_once()
        self.assertEqual(n.metrics["motion_rgb_throttled"], 1)


class WienerTests(unittest.TestCase):
    def test_fractional_width_uses_gray_without_estimator_or_bgr(self):
        gray = np.random.default_rng(18).integers(0, 256, (720, 1280), dtype=np.uint8)
        original = gray.copy()
        with (
            patch.object(motion_rgb, "_estimate", side_effect=AssertionError),
            patch.object(cv2, "cvtColor", side_effect=AssertionError),
        ):
            out, gate = motion_rgb.restore_gray(gray, K, yaw_rate_z=-0.64, exposure_s=0.023)
        self.assertAlmostEqual(gate["gyro_width_px"], 14.72)
        self.assertEqual((out.shape, out.dtype), (gray.shape, gray.dtype))
        self.assertFalse(np.shares_memory(out, gray))
        np.testing.assert_array_equal(original, gray)
        self.assertFalse(np.array_equal(out, gray))
        for source in (gray[::2], gray.astype(np.float32), gray[:, :, None]):
            self.assertIsNone(motion_rgb.restore_gray(source, K, yaw_rate_z=0.64, exposure_s=0.023)[0])
        for k in (K * 0, K * np.nan, K[:2], None):
            self.assertIsNone(motion_rgb.restore_gray(gray, k, yaw_rate_z=0.64, exposure_s=0.023)[0])

    def test_bgr_prediction_and_disagreement_use_supplied_seconds(self):
        img = np.zeros((720, 1280, 3), np.uint8)
        with patch.object(motion_rgb, "_estimate", return_value=(7, 10, 0.9)):
            for sec, status in [
                (0.004, "retry"),
                (0.008, "retry"),
                (0.023, "gyro_disagreement"),
                (0.025, "gyro_disagreement"),
            ]:
                _, gate = motion_rgb.restore_bgr(img, K, yaw_rate_z=-1.0, exposure_s=sec)
                self.assertAlmostEqual(gate["gyro_width_px"], sec * 1000)
                self.assertEqual(gate["status"], status)

    def test_launch_routes_options_to_detector(self):
        modules = {
            name: Mock()
            for name in (
                "ament_index_python.packages",
                "launch",
                "launch.actions",
                "launch.event_handlers",
                "launch.events",
                "launch.launch_description_sources",
                "launch.substitutions",
                "launch_ros.actions",
            )
        }
        modules[
            "ament_index_python.packages"
        ].get_package_share_directory.return_value = "/share/slam_toolbox"
        modules["launch.substitutions"].LaunchConfiguration.side_effect = lambda key: NS(
            perform=lambda ctx: ctx[key]
        )
        defaults = {}
        modules["launch.actions"].DeclareLaunchArgument.side_effect = lambda k, **kw: defaults.update(
            {k: kw.get("default_value")}
        )
        params = {
            "motion_published_retry": True,
            "motion_exposure_sync": True,
            "motion_wiener_gray": True,
            "motion_exposure_sec": 0.004,
        }
        with (
            patch.dict(sys.modules, modules),
            patch.dict(os.environ, TB4_AUTOPILOT_PARAMS=json.dumps(params)),
        ):
            launch = runpy.run_path(str(Path(__file__).with_name("demo.launch.py")))
            launch["generate_launch_description"]()
            launch["setup"](dict(defaults, camera_transport="rgbjpeg", run_dir="/tmp/test"))
            nodes = {c.kwargs["name"]: c.kwargs for c in modules["launch_ros.actions"].Node.call_args_list}
            detector = nodes["aruco_depth"]["parameters"][0]
            for key, value in params.items():
                self.assertEqual(detector[key], value)
            self.assertFalse(set(params).intersection(nodes["autopilot"]["parameters"][0]))
            params.update(motion_exposure_sync=False, motion_wiener_gray=False)
            os.environ["TB4_AUTOPILOT_PARAMS"] = json.dumps(params)
            modules["launch_ros.actions"].Node.reset_mock()
            launch["setup"](dict(defaults, camera_transport="rgbjpeg", run_dir="/tmp/test"))
            nodes = {c.kwargs["name"]: c.kwargs for c in modules["launch_ros.actions"].Node.call_args_list}
            detector = nodes["aruco_depth"]["parameters"][0]
            self.assertNotIn("motion_exposure_sec", detector)
            self.assertNotIn("motion_wiener_gray", detector)
            self.assertEqual(nodes["autopilot"]["parameters"][0]["motion_exposure_sec"], 0.004)
