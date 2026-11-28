"""Unit tests for RoomEndFilter (front/back chair-end strip exclusion via live SLAM PCA)."""
import math
import unittest

import numpy as np

from room_end_filter import RoomEndFilter


class RoomEndFilterTests(unittest.TestCase):
    def test_rotated_long_room_excludes_ends_and_ignores_thin_reflection_leak(self):
        res = 0.05
        h, w = 640, 640
        grid = np.full((h, w), -1, dtype=np.int8)
        origin = (-12.0, -7.0, 0.0)
        theta = 0.25
        ct, st = math.cos(theta), math.sin(theta)
        rr, cc = np.indices((h, w))
        wx = origin[0] + (cc + 0.5) * res
        wy = origin[1] + (rr + 0.5) * res
        lx = ct * (wx - 5.0) + st * (wy - 9.0)   # long axis: [-9.5, +9.5] -> 19.0 m
        ly = -st * (wx - 5.0) + ct * (wy - 9.0)  # short axis: [-5.5, +5.5] -> 11.0 m
        room = (np.abs(lx) <= 9.5) & (np.abs(ly) <= 5.5)
        grid[room] = 0
        # Thin 0.15 m glass-reflection leak extending 3.5 m beyond the front end
        leak = (lx > -13.0) & (lx < -9.5) & (np.abs(ly) <= 0.08)
        grid[leak] = 0

        filt = RoomEndFilter(margin_m=2.2)
        def world_pt(along, across):
            return (5.0 + ct * along - st * across, 9.0 + st * along + ct * across)

        front_chair = world_pt(-8.5, 0.0)
        mid_box = world_pt(0.0, 1.0)
        mid_edge = world_pt(-6.5, -2.0)
        back_chair = world_pt(8.5, 0.5)
        mask = filt.allowed([front_chair, mid_box, mid_edge, back_chair], grid, res, origin, map_version=1)
        self.assertEqual(mask.tolist(), [False, True, True, False])

        # Soft fallback returns all candidates if every candidate sits in the excluded end strips.
        only_ends = [front_chair, back_chair]
        self.assertEqual(filt.filter_soft(only_ends, grid, res, origin, map_version=1), only_ends)

    def test_small_room_does_not_activate(self):
        grid = np.zeros((160, 160), dtype=np.int8)  # 8 m x 8 m square
        filt = RoomEndFilter(margin_m=2.2)
        pts = [(0.5, 4.0), (4.0, 4.0), (7.5, 4.0)]
        self.assertTrue(np.all(filt.allowed(pts, grid, 0.05, (0.0, 0.0, 0.0), map_version=2)))


if __name__ == "__main__":
    unittest.main()
