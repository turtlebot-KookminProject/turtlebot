"""ROS-independent tests for the optional first-leg camera credit."""
import math
import unittest
from types import SimpleNamespace

import numpy as np

from optical_leg import forward_cells, leg_model, path_prefix
from tsp_planner import plan_tsp_order


class RayFixture:
    cell_size = .15

    def __init__(self, bearings, ranges, seen=()):
        self.bearings, self.ranges, self.seen = np.array(bearings), np.array(ranges), seen

    def surfaces(self, grid, res, origin, xy):
        unit = np.column_stack((np.cos(self.bearings), np.sin(self.bearings)))
        self.raw = xy + unit * self.ranges[:, None]
        return self.bearings, self.raw

    def novel_mask(self, points):
        assert points is self.raw
        return ~np.isin(np.arange(len(points)), self.seen)


class OpticalLegTest(unittest.TestCase):
    def test_front_cone_frontal_range_and_wrap(self):
        path = np.array([[1.,0.], [0.,0.]])   # west, crossing the angular wrap
        vis = RayFixture([math.pi-.1, -math.pi+.1, 0., math.pi/2, math.pi, math.pi],
                         [1.,1.,1.,1.,3.,.3], seen=[1])
        self.assertEqual(forward_cells(path, vis, None, .05, (0,0,0), .30, 2.), 1)
        self.assertEqual(forward_cells(path[:1], vis, None, .05, (0,0,0), .30, 2.), 0)

    def test_sharp_turn_earns_no_credit(self):
        path = np.array([[0.,0.],[.65,0.],[.65,.36]])
        self.assertEqual(forward_cells(path, RayFixture([math.pi/4],[1.]), None,.05,(0,0,0),.4,2.), 0)

    def test_sensor_freshness_and_arm_modes(self):
        node = SimpleNamespace(optical_leg_mode="coverage",target_count=3,tracks={1:{"confirmed":True}},
             camera_k=np.array([[100.,0.,50.],[0.,100.,50.],[0.,0.,1.]]),camera_width_px=100,
             camera_height_px=100,_seen_cam_xy=(0.,0.),corner_route=SimpleNamespace(rgb={(10,0,"optical"):True}),
             scan_half_fov=lambda: .4, now=lambda:10.25, moving_range=2.,readable_range=2.3)
        def model(phase): return leg_model(node,phase,None,.05,(0,0,0))
        self.assertIsNone(model("coverage"))
        node.tracks[2] = {"confirmed":True}
        self.assertIsNotNone(model("coverage"))
        self.assertIsNone(model("frontier"))
        node.optical_leg_mode="coverage_frontiers"
        self.assertIsNotNone(model("frontier"))
        node.now=lambda:12.
        self.assertIsNone(model("coverage"))
        node.now=lambda:9.
        self.assertIsNone(model("frontier"))
        node.now=lambda:10.25
        node.camera_k=None
        self.assertIsNone(model("frontier"))

    def test_native_path_rotated_origin_and_unreachable_endpoint(self):
        cells = np.array([[0,0],[0,1],[0,2]])
        pred = [-9999,0,1]
        path = path_prefix(pred,0,2,cells,0,0,.2,(.3,.6,math.pi/2))
        np.testing.assert_allclose(path[0], [.2,.7])
        np.testing.assert_allclose(path[-1], [.2,1.1])
        pred[2] = -9999
        self.assertIsNone(path_prefix(pred,0,2,cells,0,0,.2,(.3,.6,math.pi/2)))

    def test_known_view_can_tip_a_close_tour_only(self):
        grid=np.zeros((80,100),np.int8)
        def run(goals, gain=None):
            cs=[{"xy": np.array(v), "kind":"coverage"} for v in goals]
            order,stats=plan_tsp_order(grid,.1,(0.,0.,0.),(4.,3.),0.,cs,
                                       v_max=.3,w_max=.73,min_sep=.2,optical_gain=gain)
            return tuple(order[0]["xy"]),stats
        def north(path): return 20 if path[-1,1] > 3.5 else 0
        goals=[(5.,3.),(4.,4.25)]
        self.assertEqual(run(goals)[0],goals[0])
        chosen,stats=run(goals,north)
        self.assertEqual(chosen,goals[1])
        self.assertLessEqual(stats["optical_extra_first_s"],8.)
        self.assertGreater(stats["tour_cost_s"],run(goals)[1]["tour_cost_s"])
        for gain in (lambda _:0,lambda _:float("nan"),lambda _:18):
            self.assertEqual(run(goals,gain)[0],goals[0])
        far=[(5.,3.),(4.,7.)]
        self.assertEqual(run(far,north)[0],far[0])

    def test_large_map_camera_tree_uses_native_wall_and_reachable_door(self):
        from tsp_planner import geodesic_matrix
        from osp_tb4.core import world_to_cell
        mask = np.ones((201,208),bool)
        mask[:,52] = False
        mask[114:118,52] = True
        res=.05
        start=(2.,5.)
        end=(3.6,5.)
        paths={}
        indices,_,_=geodesic_matrix(mask,res,(0,0,0),start,[end],paths)
        self.assertEqual(indices,[0])
        cells=[world_to_cell(xy,res,(0,0,0)) for xy in paths[0]]
        self.assertTrue(all(mask[rc] for rc in cells))
        crossings=[r for r,c in cells if c==52]
        self.assertTrue(crossings and all(114<=r<118 for r in crossings))

    def test_geodesic_credit_cannot_promote_sealed_goal(self):
        grid=np.zeros((70,75),np.int8)
        grid[20:55,40:69]=100
        grid[26:49,46:63]=0
        goals=[dict(xy=(5.2,3.2)),dict(xy=(1.8,2.)),dict(xy=(2.3,3.))]
        order,stats=plan_tsp_order(grid,.1,(0,0,0),(1.,1.),0.,goals,min_sep=.2,optical_gain=lambda path:10)
        self.assertEqual(stats["k"],2)
        np.testing.assert_allclose(order[-1]["xy"], goals[0]["xy"])
