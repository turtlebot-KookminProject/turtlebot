import unittest
import numpy as np
import yaml
from raised_costmap import CollisionMemory
from make_params import nav_params


class CollisionTest(unittest.TestCase):
    def setUp(self):
        self.m = CollisionMemory(); self.k = np.array([[40,0,40],[0,40,40],[0,0,1]])
        self.axes = np.array([[0,1,0],[0,0,-1],[1,0,0]])
        self.depth = np.full((81,81), 2.)

    def add(self,t,p):
        self.m.observe(t,p,np.array([0,0,.24]), self.axes,self.depth,self.k,5.)

    def snap(self,t,robot=(0,0)):
        return self.m.snapshot(t,robot,.25)

    def test_supported_height_and_distinct_frames(self):
        p=[[1,0,.32],[1,0,.33],[.5,0,.6],[.6,0,.27],[5.01,0,.32]]
        self.add(0,p); self.add(0,p); self.assertEqual(len(self.snap(0)),0)
        self.add(.4,p); self.assertEqual(len(self.snap(.4)),1)
        self.assertEqual(self.m.added,1)

    def test_expiry_without_depth_and_footprint(self):
        for t in (0,.4): self.add(t,[[1,0,.35]])
        self.assertEqual(len(self.snap(3,(.76,0))),0)
        self.assertEqual(len(self.snap(3)),1)
        self.assertEqual(len(self.snap(8.41)),0); self.assertEqual(self.m.expired,1)

    def test_clear_only_two_positive_free_frames(self):
        for t in (0,.4): self.add(t,[[1,0,.35]])
        for t,d in ((1,0.),(2,np.nan),(3,.6),(4,2.)):
            self.depth[:]=d; self.add(t,[]); self.assertEqual(len(self.snap(t)),1)
        self.add(5,[]); self.assertEqual(len(self.snap(5)),0); self.assertEqual(self.m.cleared,1)

    def test_lower_suboption(self):
        self.m=CollisionMemory(z_min=.26)
        for t in (0,.4): self.add(t,[[1,0,.27]])
        self.assertEqual(len(self.snap(1)),1)

    def test_reduced_inflation_preserves_robot_footprint(self):
        # Narrowed no-go band on every path (demo.sh start, SIL): radius 0.175, inflation 0.175 (= robot radius), scaling 10.0,
        # not the base yaml's 0.23 / 0.45 / 4.0. Explicit values still win.
        smaller = nav_params(.15, .7)
        larger = nav_params(.15, .7, robot_radius=.23, inflation_radius=.45, cost_scaling=4.0)
        for name in ("global_costmap", "local_costmap"):
            new = smaller[name][name]["ros__parameters"]
            old = larger[name][name]["ros__parameters"]
            self.assertEqual(new["inflation_layer"]["inflation_radius"], .175)
            self.assertEqual(new["inflation_layer"]["cost_scaling_factor"], 10.0)
            self.assertEqual(new["robot_radius"], .175)
            self.assertEqual(old["inflation_layer"]["inflation_radius"], .45)
            self.assertEqual(old["inflation_layer"]["cost_scaling_factor"], 4.0)
            self.assertEqual(old["robot_radius"], .23)
        self.assertNotIn("collision_monitor", smaller)  # removed from the stack 2026-11-20
        for radius in (.17, float("nan"), float("inf")):
            with self.subTest(radius=radius), self.assertRaises(ValueError):
                nav_params(.15, .7, inflation_radius=radius)

    def test_off_yaml_and_plugin_order(self):
        off=nav_params(.3,.7); self.assertEqual(yaml.safe_dump(off),yaml.safe_dump(nav_params(.3,.7,raised_costmap=False)))
        on=nav_params(.3,.7,raised_costmap=True)
        for k in ('global_costmap','local_costmap'):
            cm=on[k][k]['ros__parameters']; self.assertEqual(cm['plugins'][-2:],['raised_snapshot','inflation_layer'])
            source = cm.pop('raised_snapshot')['collision_depth']; self.assertEqual(source['topic'],'/demo/raised_obstacles')
            self.assertEqual(source['sensor_frame'],'base_link')
            self.assertLessEqual(source['min_obstacle_height'],.26); self.assertGreaterEqual(source['max_obstacle_height'],.38)
            cm['plugins'].remove('raised_snapshot')
        self.assertEqual(on,off)

    def test_global_costmap_uses_short_range_self_clearing_obstacle_layer(self):
        cfg = nav_params(.306, .40, raised_costmap=True, adaptive_velocity=True)
        gcm = cfg['global_costmap']['global_costmap']['ros__parameters']
        lcm = cfg['local_costmap']['local_costmap']['ros__parameters']
        self.assertEqual(
            gcm['plugins'],
            ['static_layer', 'obstacle_layer', 'virtual_layer', 'raised_snapshot', 'inflation_layer'],
        )
        obs = gcm['obstacle_layer']
        self.assertTrue(obs['footprint_clearing_enabled'])
        self.assertEqual(obs['combination_method'], 1)
        gscan = obs['scan']
        self.assertTrue(gscan['inf_is_valid'])
        self.assertTrue(gscan['clearing'])
        self.assertTrue(gscan['marking'])
        self.assertEqual(gscan['observation_persistence'], 0.0)
        self.assertEqual(gscan['obstacle_max_range'], 3.0)
        self.assertEqual(gscan['raytrace_max_range'], 6.5)

        self.assertIn('voxel_layer', lcm['plugins'])
        lscan = lcm['voxel_layer']['scan']
        self.assertTrue(lscan['inf_is_valid'])
        self.assertEqual(lscan['observation_persistence'], 0.0)
        self.assertEqual(lscan['obstacle_max_range'], 3.5)
        self.assertEqual(lscan['raytrace_max_range'], 6.5)

if __name__=='__main__': unittest.main()
