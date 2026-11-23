import math
import unittest
import numpy as np
from sweep_planner import blur_limit, headings, weave, wrap


class Sweep(unittest.TestCase):
    def test_footprints(self):
        h = .45
        a = np.array([-3.13, 3.1, .2, .4, .5])
        stops = headings(a, 0., h)
        self.assertEqual(len(stops), 2)
        self.assertTrue(all(min(abs(wrap(x-y)) for y in stops)<=h for x in a))
        self.assertLess(abs(stops[0]), 1.)
        self.assertEqual(headings([], 0., h), [])

    def test_weave(self):
        plan=lambda safe: weave((0,0),(4,0),25,safe,lambda x,y,yaw:y*(3-x))
        p,q=plan(lambda pts:True)
        self.assertGreater(p[1],0); self.assertLess(q[1],0)
        self.assertAlmostEqual(p[2],math.radians(25)); self.assertAlmostEqual(q[2],-p[2])
        self.assertFalse(plan(lambda pts:np.all(pts[:,0]<3.8)))
        self.assertTrue(.24 < blur_limit() < .25)

if __name__ == '__main__':
    unittest.main()
