"""ROS-free tests for the optional aligned-depth dropout model."""

import math
import unittest

import numpy as np

if __package__:
    from .render import Scene, pose_matrix
else:
    from render import Scene, pose_matrix


SEED = 2026
OPTICAL_POSE = np.array([
    [0., 0., 1., 0.],
    [-1., 0., 0., 0.],
    [0., -1., 0., 1.6],
    [0., 0., 0., 1.],
])


def wall_world(distance, targets=()):
    return dict(
        geometry=[dict(name='wall', center=[distance + .05, 0., 4.], size=[.1, 20., 8.])],
        targets=targets,
    )


def center_hole_fraction(scene, pose=OPTICAL_POSE):
    # Crop around the principal point to sample the wall near its stated distance.
    fractions = []
    for _ in range(8):
        _, depth = scene.render(pose)
        fractions.append(np.mean(depth[144:244, 224:416] == 0))
    return np.mean(fractions)


class DepthHoleTest(unittest.TestCase):
    def test_blank_wall_hole_fractions(self):
        passive = []
        for distance, expected in [(1., .25), (2., .37), (3., .49)]:
            with self.subTest(distance=distance):
                world = wall_world(distance)
                passive.append(center_hole_fraction(Scene(world, depth_holes='passive', seed=SEED)))
                active = center_hole_fraction(Scene(world, depth_holes='active', seed=SEED))
                self.assertAlmostEqual(passive[-1], expected, delta=.045)
                self.assertAlmostEqual(active, .05, delta=.025)
        self.assertLess(passive[0], passive[1])
        self.assertLess(passive[1], passive[2])

    def test_passive_incidence_at_same_center_distance(self):
        yaw = math.radians(60)
        oblique_pose = pose_matrix((0., 0., yaw)) @ OPTICAL_POSE
        frontal = Scene(wall_world(1.), depth_holes='passive', seed=SEED)
        oblique = Scene(wall_world(math.cos(yaw)), depth_holes='passive', seed=SEED)
        self.assertGreater(center_hole_fraction(oblique, oblique_pose),
                           center_hole_fraction(frontal) + .12)

    def test_paired_draws_and_passive_fallback(self):
        for distance in (2., 5.):
            with self.subTest(distance=distance):
                world = wall_world(distance)
                passive = Scene(world, depth_holes='passive', seed=SEED)
                repeat = Scene(world, depth_holes='passive', seed=SEED)
                other_seed = Scene(world, depth_holes='passive', seed=SEED + 1)
                active = Scene(world, depth_holes='active', seed=SEED)
                wall = Scene(world).render(OPTICAL_POSE)[1] == round(distance * 1000)
                self.assertTrue(wall.any())
                for _ in range(3):
                    p = passive.render(OPTICAL_POSE)[1][wall] == 0
                    a = active.render(OPTICAL_POSE)[1][wall] == 0
                    np.testing.assert_array_equal(p, repeat.render(OPTICAL_POSE)[1][wall] == 0)
                    self.assertFalse(np.array_equal(p, other_seed.render(OPTICAL_POSE)[1][wall] == 0))
                    if distance == 2.:
                        self.assertTrue(np.all(p[a]))
                        self.assertGreater(p.sum(), a.sum())
                        self.assertTrue(a.any())
                    else:
                        np.testing.assert_array_equal(p, a)

    def test_marker_and_white_border_keep_depth_at_both_resolutions(self):
        marker = dict(id=7, position=[2., 0., 1.6], normal_yaw=math.pi, size=.19)
        world = wall_world(2., [marker])
        for resolution in ('640x360', '1280x720'):
            clean_rgb, clean_depth = Scene(world, resolution).render(OPTICAL_POSE)
            self.assertTrue(np.all(clean_depth > 0))
            plate = clean_depth == 1998
            self.assertTrue(np.any(plate & (clean_rgb[:, :, 0] == 0)))
            self.assertTrue(np.any(plate & (clean_rgb[:, :, 0] == 255)))
            for mode in ('passive', 'active'):
                with self.subTest(resolution=resolution, mode=mode):
                    rgb, depth = Scene(world, resolution, depth_holes=mode, seed=SEED).render(OPTICAL_POSE)
                    np.testing.assert_array_equal(rgb, clean_rgb)
                    np.testing.assert_array_equal(depth[plate], clean_depth[plate])
                    self.assertTrue(np.any(depth == 0))
                    np.testing.assert_array_equal(depth[depth != 0], clean_depth[depth != 0])


if __name__ == '__main__':
    unittest.main()
