"""Offline metric geometry regressions. RGB coordinates use the original 1280x720 grid."""

import unittest
from types import SimpleNamespace as NS

import cv2
import numpy as np

from metric_geometry import depth_array, local_depth, matrix, project


K = np.array([[600.0, 0.0, 640.0], [0.0, 600.0, 360.0], [0.0, 0.0, 1.0]])
MOUNT = np.array([[0.0, 0.0, 1.0, 0.0], [-1.0, 0.0, 0.0, 0.0], [0.0, -1.0, 0.0, 0.20], [0.0, 0.0, 0.0, 1.0]])
REGION = dict(image_wh=[1280, 720], point_xy=[640, 360], tile_bbox_xyxy=[600, 320, 680, 400])


def image_msg(array):
    h, w = array.shape
    return NS(
        data=array.tobytes(), width=w, height=h, step=array.strides[0], encoding="32FC1", is_bigendian=False
    )


def calibration(k=K, distortion=()):
    return NS(k=k, d=distortion, distortion_model="plumb_bob", width=1280, height=720)


class MetricGeometryTests(unittest.TestCase):
    def setUp(self):
        self.gray = np.zeros((720, 1280), np.uint8)
        self.z = np.full((360, 640), np.nan, np.float32)

    def measure(self, **kwargs):
        box = REGION["tile_bbox_xyxy"]
        return local_depth(self.gray, self.z, box, REGION["point_xy"], box, **kwargs)

    def pose(self, **kwargs):
        rgb = NS(data=cv2.imencode(".png", self.gray)[1].tobytes())
        args = dict(
            region=REGION,
            rgb=rgb,
            depth=image_msg(self.z),
            info=calibration(),
            mount=MOUNT,
            base_to_map=np.eye(4),
        )
        return project(**(args | kwargs))

    def test_supported_neighbour_of_missing_centre(self):
        self.z[177:184, 324:331] = 1.72
        result = self.measure()
        u, v = result["aim"]
        self.assertGreater(u, 640)
        self.assertLessEqual(u, 660)
        self.assertAlmostEqual(result["depth_m"], self.z[v // 2, u // 2])
        self.assertGreaterEqual(result["depth_support_px"], 15)

    def test_far_tile_background_and_neighbour_tile_excluded(self):
        self.z[:, 337:] = 3.0
        with self.assertRaisesRegex(ValueError, "insufficient_tile_support"):
            self.measure()
        self.z.fill(1.0)
        with self.assertRaisesRegex(ValueError, "insufficient_tile_support"):
            local_depth(self.gray, self.z, [638, 358, 642, 362], [640, 360], [638, 358, 642, 362])

    def test_sparse_stripe_and_disconnected_pixels(self):
        self.z[179:182, :] = 2.1
        with self.assertRaisesRegex(ValueError, "disconnected_support"):
            self.measure()
        self.z.fill(2.1)
        self.z[::3, :] = np.nan
        with self.assertRaisesRegex(ValueError, "disconnected_support"):
            self.measure()

    def test_mixed_patch_and_separate_stable_surfaces(self):
        self.z.fill(1.0)
        self.z[:, ::2] = 1.5
        with self.assertRaisesRegex(ValueError, "unstable_patch"):
            self.measure()
        self.z[:, :316] = 1.0
        self.z[:, 316:324] = 1.12
        self.z[:, 324:] = 1.24
        with self.assertRaisesRegex(ValueError, "ambiguous_surfaces"):
            self.measure()

    def test_visible_card_constrains_alternative_and_support(self):
        self.gray[342:380, 605:643] = 245
        self.z.fill(3.0)
        self.z[170:191, 301:322] = np.nan
        with self.assertRaisesRegex(ValueError, "insufficient_quad_support"):
            self.measure()
        self.z[177:185, 314:321] = 1.23
        m = self.measure()
        self.assertEqual(m["aim_source"], "quad")
        self.assertAlmostEqual(m["depth_m"], 1.23, places=5)
        self.assertLess(m["aim"][0], 643)

    def test_raw_sensor_support_after_remapping(self):
        self.z.fill(1.0)
        raw_x = np.full_like(self.gray, 640, dtype=np.float32)
        raw_y = np.full_like(self.gray, 360, dtype=np.float32)
        with self.assertRaisesRegex(ValueError, "disconnected_support"):
            self.measure(raw_maps=(raw_x, raw_y))
        raw_x.fill(680.0)  # the neighbouring raw tile
        with self.assertRaisesRegex(ValueError, "insufficient_tile_support"):
            self.measure(raw_maps=(raw_x, raw_y))

    def test_depth_bounds_and_stride(self):
        for value in (0.18, 5.5, np.inf, np.nan):
            self.z.fill(value)
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "insufficient_tile_support"):
                self.measure()
        for endian in ("<", ">"):
            values = np.full((360, 644), 1350, dtype=endian + "u2")
            values[:, 640:] = 65000
            msg = NS(
                width=640,
                height=360,
                encoding="16UC1",
                is_bigendian=endian == ">",
                step=644 * 2,
                data=values.tobytes(),
            )
            np.testing.assert_allclose(depth_array(msg), 1.35, atol=1e-6)
            msg.step -= 10
            with self.assertRaisesRegex(ValueError, "depth_stride"):
                depth_array(msg)

    def test_corridor_six_points_and_braking_margin(self):
        self.z[178:183, 318:323] = 2.0  # one corridor sample on the stride-four lattice
        self.z[80:96:4, 320] = 2.0  # four more, above obstacle height
        with self.assertRaisesRegex(ValueError, "corridor_unobserved"):
            self.pose()
        self.z[96, 320] = 2.0
        pose = self.pose()
        self.assertAlmostEqual(pose["advance_m"], 0.95)
        self.z[172, 320] = 0.7
        pose = self.pose()
        self.assertTrue(pose["corridor_limited"])
        self.assertAlmostEqual(pose["advance_m"], 0.4, places=6)
        self.assertEqual(pose["target_xy"], [2.0, 0.0])

    def test_travel_calibration_region_and_transform_gates(self):
        self.z.fill(5.3)
        with self.assertRaisesRegex(ValueError, "travel_limit"):
            self.pose()
        info = calibration(distortion=[0.1] * 5)
        info.distortion_model = "unknown"
        with self.assertRaisesRegex(ValueError, "unsupported_distortion_model"):
            self.pose(info=info)
        with self.assertRaisesRegex(ValueError, "invalid_calibration"):
            self.pose(info=calibration(k=np.zeros((3, 3))))
        with self.assertRaisesRegex(ValueError, "invalid_region"):
            self.pose(region=REGION | dict(point_xy=[680, 360]))
        t = NS(rotation=NS(x=0.0, y=0.0, z=0.0, w=0.9), translation=NS(x=0.0, y=0.0, z=0.0))
        with self.assertRaisesRegex(ValueError, "invalid_transform"):
            matrix(t)
        t.rotation = NS(x=0.0, y=0.0, z=2**-0.5, w=2**-0.5)
        np.testing.assert_allclose(matrix(t)[:3, 0], [0, 1, 0], atol=1e-12)
