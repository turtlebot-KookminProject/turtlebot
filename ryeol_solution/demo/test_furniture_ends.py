"""Mac-safe tests for furniture geometry, camera evidence and route selection."""

import math
import unittest

import numpy as np

from camera_framing import CAM_BACK, CAM_Z
from furniture_ends import End, FurnitureEnds, choose_look
from local_views import furniture_end_poses, furniture_route_costs
from raised_surfaces import RaisedLayer


CELL = .05
ORIGIN = (-4., -4., 0.)
K = np.array([[509.28, 0., 320.], [0., 509.28, 193.78], [0., 0., 1.]])
LOOK_EAST = np.array([[0., -1., 0.], [0., 0., -1.], [1., 0., 0.]])


def panel(x=.025, width=.65, height=.65, y=0.):
    ys, zs = np.meshgrid(y + np.arange(-width/2, width/2 + .001, CELL),
                         height + np.array([-.025, .025]))
    return np.column_stack((np.full(ys.size, x), ys.ravel(), zs.ravel()))


def confirmed(points, camera=(-2., 0.)):
    layer = RaisedLayer(track_geometry=True)
    for _ in range(2):
        layer.add(points, camera_xy=camera)
    return layer


class FurnitureEndsTest(unittest.TestCase):
    def setUp(self):
        self.grid = np.zeros((160, 160), np.int8)
        self.end = End((.025, 0.), (-1., 0.), .65, "depth")
        self.memory = FurnitureEnds(.15, .25)

    def refresh(self, points):
        layer = confirmed(points)
        self.memory.refresh(self.grid, CELL, ORIGIN, layer, 1)
        return layer

    def poses(self):
        return list(furniture_end_poses(self.memory, self.grid, CELL, ORIGIN, K, 360,
                                        lambda xy: True))

    def test_height_bins_need_distinct_frames_and_preserve_legacy_layer(self):
        layer = RaisedLayer(track_geometry=True)
        points = panel()
        layer.add(np.repeat(points, 4, axis=0), camera_xy=(-2., 0.))
        self.assertEqual(len(layer.geometry()[0]), 0)
        layer.add(points, camera_xy=(-2., 0.))
        xyz, directions = layer.geometry()
        self.assertEqual(len(np.unique(xyz[:, 2])), 2)
        self.assertTrue((directions[:, 0] < 0).all())
        old = RaisedLayer()
        for _ in range(2):
            old.add(points)
        self.assertEqual(old.cells, layer.cells)
        self.assertEqual(old.geometry_version, 0)

    def test_raised_panel_faces_its_viewer_with_sensor_height(self):
        self.refresh(panel(height=.72))
        self.assertEqual(len(self.memory.current), 1)
        record = self.memory.current[0]
        self.assertEqual(record.end.sensor, "depth")
        np.testing.assert_allclose(record.end.normal, [-1., 0.], atol=.02)
        self.assertAlmostEqual(record.end.height, .72, delta=.04)
        poses = self.poses()
        self.assertEqual({pose[3] for pose in poses}, {0, -25, 25})
        for _, xy, yaw, angle in poses:
            self.assertLess(xy[0], record.end.xy[0])
            near, far = self.memory.band(record.end, math.cos(math.radians(angle)), K, 360)
            self.assertTrue(near < math.dist(xy, record.end.xy) + CAM_BACK < far)
            self.assertAlmostEqual(yaw, math.atan2(record.end.xy[1] - xy[1], record.end.xy[0] - xy[0]))

    def test_wall_and_narrow_chair_returns_do_not_create_ends(self):
        self.grid[:, 80] = 100
        self.refresh(np.vstack((panel(), panel(x=-1.025, width=.40))))
        self.assertEqual(self.memory.current, [])

    def test_lidar_locker_short_face_uses_attached_depth(self):
        # x=0..1.65, y=-.35..+.35. Only the west end has height evidence.
        self.grid[73:87, 80:113] = 100
        self.refresh(panel(x=-.025, height=.78))
        self.assertEqual(len(self.memory.current), 1)
        end = self.memory.current[0].end
        self.assertEqual(end.sensor, "lidar_depth")
        np.testing.assert_allclose(end.normal, [-1., 0.], atol=.02)
        self.assertAlmostEqual(end.height, .78, delta=.04)
        self.assertEqual(len(self.poses()), 3)

    def test_height_aware_chair_occlusion_selects_an_offset(self):
        chair = np.array([[-.825, y, .425] for y in (-.075, -.025, .025, .075)])
        self.refresh(np.vstack((panel(), chair)))
        self.assertEqual({p[3] for p in self.poses()}, {-25, 25})
        self.refresh(np.vstack((panel(), chair - [0., 0., .10])))
        self.assertIn(0, {p[3] for p in self.poses()})

    def test_attempted_identity_survives_geometry_gaps_and_shifts(self):
        self.memory.update([self.end])
        original = self.memory.current[0]
        original.attempted = True
        self.memory.update([])
        self.memory.update([End((.075, .08), (-1., 0.), .70, "lidar_depth"), self.end])
        self.assertEqual(self.memory.current, [original])
        self.assertEqual(self.poses(), [])
        self.memory.update([self.end, End((.025, 0.), (1., 0.), .65, "depth")])
        self.assertEqual(len(self.memory.records), 2)

    def observations(self, stamp, distance=1.70, y=0., still=True, depth=None, **kwargs):
        camera = np.array([self.end.xy[0] - distance, y, CAM_Z])
        image = np.full((360, 640), distance) if depth is None else depth
        return list(self.memory.observe(stamp, camera, LOOK_EAST, image, K, still, **kwargs))

    def test_natural_memory_needs_framed_consecutive_sharp_unoccluded_frames(self):
        self.memory.update([self.end])
        record = self.memory.current[0]
        self.assertEqual(self.observations(1., distance=1.0), [])
        self.assertEqual(self.observations(1.4, distance=4.0), [])
        self.assertEqual(self.observations(1.8, y=.95), [])
        self.assertEqual(self.observations(2.2), [])
        self.assertEqual(self.observations(2.6, still=False), [])
        self.assertEqual(self.observations(3.), [])
        self.assertEqual(self.observations(3.4, depth=np.full((360, 640), 1.2)), [])
        self.assertEqual(self.observations(3.8), [])
        self.assertEqual(self.observations(4.2), [record])
        self.assertEqual(record.completed, "natural")
        self.assertFalse(record.attempted)
        self.assertEqual(self.poses(), [])
        self.assertEqual(self.observations(4.6), [])

    def test_targeted_evidence_begins_on_arrival(self):
        self.memory.update([self.end])
        record = self.memory.current[0]
        self.assertEqual(self.observations(1., travelling=record), [])
        self.assertEqual(self.observations(1.4, travelling=record), [])
        self.assertEqual(self.observations(1.8, dwelling=record), [])
        self.assertEqual(self.observations(2.2, dwelling=record), [record])
        self.assertEqual(record.completed, "targeted")

    def test_motion_between_sampled_frames_breaks_natural_evidence(self):
        self.memory.update([self.end])
        self.assertEqual(self.observations(1.), [])
        self.assertEqual(self.observations(1.4, last_motion=1.2), [])
        self.assertEqual(self.observations(1.8, last_motion=1.2), self.memory.current)

    def test_infeasible_marker_size_band_has_no_poses(self):
        self.memory = FurnitureEnds(.03, .25)
        self.memory.update([self.end])
        self.assertEqual(self.poses(), [])

    def test_detour_budget_and_late_sweep_on_mapped_paths(self):
        self.memory.update([self.end])
        record = self.memory.current[0]
        robot, normal = (-2., 0.), (2., 0.)
        route = furniture_route_costs(self.grid, CELL, ORIGIN, robot, normal, .32)
        self.assertIsNotNone(route)
        self.assertAlmostEqual(route[2], 4.)
        poses = [(record, (-1., 0.), 0., 0), (record, (-1., 1.5), 0., 25)]
        policy = dict(speed=.30, turn_speed=.5, current_yaw=0., dwell=.8, remaining=30.)
        self.assertIsNone(choose_look(poses, *route, phase="detour", max_extra=.79, **policy))
        look = choose_look(poses, *route, phase="detour", max_extra=1., **policy)
        self.assertEqual(look.angle, 0)
        self.assertAlmostEqual(look.extra_sec, .8)
        self.assertIsNone(choose_look(poses[1:], *route, phase="detour", max_extra=1., **policy))
        late_route = furniture_route_costs(self.grid, CELL, ORIGIN, robot, None, .32)
        look = choose_look(poses[1:], *late_route, phase="late_sweep", max_extra=1., **policy)
        self.assertEqual(look.phase, "late_sweep")
        self.assertIsNone(choose_look(poses, *late_route, phase="late_sweep", max_extra=1.,
                                      **dict(policy, remaining=2.)))

    def test_unreachable_candidates_and_nominal_goals_are_excluded(self):
        self.grid[:, 80] = 100
        robot, other_side = (-2., 0.), (2., 0.)
        self.assertIsNone(furniture_route_costs(self.grid, CELL, ORIGIN, robot, other_side, .32))
        path, _, _ = furniture_route_costs(self.grid, CELL, ORIGIN, robot, None, .32)
        self.assertTrue(math.isinf(path(other_side)))


if __name__ == "__main__":
    unittest.main()
