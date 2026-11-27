"""Unit tests for rear wired-cable LiDAR filtering."""
import math
import unittest

import numpy as np

from rear_cable_filter import adjust_stamp, filter_rear_cable


def _make_scan(default_r=3.0, n=720):
    angle_min = -math.pi
    angle_inc = math.tau / (n - 1)
    ranges = [default_r] * n
    return np.asarray(ranges, dtype=np.float32), angle_min, angle_inc, 0.15, 12.0


def _set_base_point(ranges, angle_min, angle_inc, tx, ty, yaw, base_deg, base_r):
    a_b = math.radians(base_deg)
    px = base_r * math.cos(a_b) - tx
    py = base_r * math.sin(a_b) - ty
    a_laser = math.atan2(py, px) - yaw
    r_laser = math.hypot(px, py)
    angles = angle_min + np.arange(len(ranges)) * angle_inc
    diff = np.abs((angles - a_laser + math.pi) % math.tau - math.pi)
    idx = int(np.argmin(diff))
    ranges[idx] = r_laser
    return idx


class RearCableFilterTests(unittest.TestCase):
    MOUNT = (-0.04, 0.0, math.pi / 2.0)  # real TurtleBot 4 rplidar_link -> base_link

    def test_removes_narrow_rear_cable_cluster_under_rplidar_mount(self):
        ranges, amin, ainc, rmin, rmax = _make_scan()
        cable_idxs = [
            _set_base_point(ranges, amin, ainc, *self.MOUNT, deg, 0.235)
            for deg in (154.6, 155.0, 155.5, 156.0)
        ]
        out, removed = filter_rear_cable(ranges, amin, ainc, rmin, rmax, *self.MOUNT)
        self.assertEqual(removed, len(set(cable_idxs)))
        for idx in cable_idxs:
            self.assertTrue(math.isinf(out[idx]))

    def test_preserves_wide_rear_wall_or_furniture(self):
        ranges, amin, ainc, rmin, rmax = _make_scan()
        wall_idxs = [
            _set_base_point(ranges, amin, ainc, *self.MOUNT, 180.0 + d, 0.30)
            for d in np.linspace(-18.0, 18.0, 80)
        ]
        # Even with a small 2-ray inf dropout inside the wall, it stays intact.
        mid = wall_idxs[len(wall_idxs) // 2]
        ranges[mid] = float("inf")
        ranges[mid + 1] = float("inf")
        out, removed = filter_rear_cable(ranges, amin, ainc, rmin, rmax, *self.MOUNT)
        self.assertEqual(removed, 0)
        for idx in wall_idxs:
            if idx not in (mid, mid + 1):
                self.assertTrue(math.isfinite(out[idx]))

    def test_preserves_wall_crossing_rear_cone_boundary(self):
        ranges, amin, ainc, rmin, rmax = _make_scan()
        wall_idxs = [
            _set_base_point(ranges, amin, ainc, *self.MOUNT, deg, 0.31)
            for deg in np.linspace(130.0, 155.0, 30)
        ]
        out, removed = filter_rear_cable(ranges, amin, ainc, rmin, rmax, *self.MOUNT)
        self.assertEqual(removed, 0)
        for idx in wall_idxs:
            self.assertTrue(math.isfinite(out[idx]))

    def test_preserves_narrow_front_and_side_obstacles(self):
        ranges, amin, ainc, rmin, rmax = _make_scan()
        kept = []
        for center_deg in (0.0, 90.0, -90.0, 120.0, -125.0):
            for off in (-0.4, 0.0, 0.4):
                kept.append(_set_base_point(ranges, amin, ainc, *self.MOUNT, center_deg + off, 0.25))
        out, removed = filter_rear_cable(ranges, amin, ainc, rmin, rmax, *self.MOUNT)
        self.assertEqual(removed, 0)
        for idx in kept:
            self.assertTrue(math.isfinite(out[idx]))

    def test_preserves_rear_object_beyond_max_range(self):
        ranges, amin, ainc, rmin, rmax = _make_scan()
        far_idxs = [
            _set_base_point(ranges, amin, ainc, *self.MOUNT, deg, 0.50)
            for deg in (174.5, 175.0, 175.5)
        ]
        out, removed = filter_rear_cable(ranges, amin, ainc, rmin, rmax, *self.MOUNT)
        self.assertEqual(removed, 0)
        for idx in far_idxs:
            self.assertTrue(math.isfinite(out[idx]))

    def test_wraparound_rear_cluster_with_zero_yaw(self):
        ranges, amin, ainc, rmin, rmax = _make_scan()
        idxs = [0, 1, 718, 719]
        for idx in idxs:
            ranges[idx] = 0.24
        out, removed = filter_rear_cable(ranges, amin, ainc, rmin, rmax, 0.0, 0.0, 0.0)
        self.assertEqual(removed, 4)
        for idx in idxs:
            self.assertTrue(math.isinf(out[idx]))

    def test_adjust_stamp_midpoint_and_offset_across_second_boundary(self):
        self.assertEqual(adjust_stamp(100, 50_000_000, 0.1216), (99, 956_200_000))

    def test_adjust_stamp_disabled_is_noop(self):
        self.assertEqual(
            adjust_stamp(42, 123_456_789, 0.1216, compensate_scan_midpoint=False, stamp_offset_sec=0.0),
            (42, 123_456_789),
        )

    def test_adjust_stamp_invalid_scan_time_skips_midpoint(self):
        for bad_scan_time in (0.0, -0.1, float("nan"), 2.0):
            with self.subTest(scan_time=bad_scan_time):
                self.assertEqual(adjust_stamp(10, 50_000_000, bad_scan_time), (10, 17_000_000))

    def test_adjust_stamp_clamps_to_zero(self):
        self.assertEqual(adjust_stamp(0, 10_000_000, 0.1216), (0, 0))


if __name__ == "__main__":
    unittest.main()
