import unittest
from end_census import EndCensus
from furniture_ends import End, FurnitureEnds, choose_look


class CensusTest(unittest.TestCase):
    def setUp(self):
        self.t = 0.; self.log = []
        self.c = EndCensus(lambda:self.t, lambda k,**v:self.log.append((k,v)))
        self.m = FurnitureEnds(.05,.25); self.m.census = self.c
        self.m.update([End((0.,0.),(1.,0.),.7,'depth')]); self.r = self.m.current[0]

    def test_change_or_ten_seconds_preserves_first_observation(self):
        self.c.result('no_pose');self.t=9;self.c.result('no_pose');self.t=10;self.c.result('no_pose');self.c.result('route_none')
        self.m.update([self.r.end]);self.c.finish(self.m.records)
        self.assertEqual([v['outcome'] for _,v in self.log],['no_pose','no_pose','route_none','final'])
        self.assertEqual(self.log[-1][1]['records'][0]['first_seen'],0)

    def test_cost_classification_does_not_change_winner(self):
        poses=[(self.r,(x,0),0,0) for x in (1,4,10,20)]
        args=dict(phase='detour',speed=1,turn_speed=1,current_yaw=0,dwell=1,max_extra=5,remaining=12)
        path=lambda p: float('inf') if p[0]==20 else p[0]
        choose=lambda c: choose_look(poses,path,lambda xy:xy[0],0,census=c,**args)
        self.assertEqual(choose(None),choose(self.c));self.assertEqual(self.c.counts[self.r.id],dict(admissible=1,detour_cap=1,remaining=1,unreachable=1,chosen=1))

class PanelEdgesTest(unittest.TestCase):
    def test_partial_square_outline_only_when_enabled(self):
        import numpy as np
        from furniture_ends import detect_ends
        a=np.arange(-.4,.401,.05); side=np.full_like(a,-.4); z=np.full_like(a,.65)
        xyz=np.vstack((np.column_stack((a,side,z)),np.column_stack((side,a,z))))
        n=np.tile([-.707,-.707],(len(xyz),1)); grid=np.zeros((100,100),int)
        args=(grid,.05,(-2.,-2.,0.),xyz,n,.05)
        self.assertEqual(detect_ends(*args),[])
        ends=detect_ends(*args,panel_edges=True)
        self.assertTrue(any(e.sensor=='depth_edge' and e.normal[0]<-.95 for e in ends))
        self.assertTrue(any(e.normal[1]<-.95 for e in ends))
        self.assertFalse(any(e.normal[0]>.95 or e.normal[1]>.95 for e in ends))

    def test_added_edge_reserves_time_and_rejects_long_trip(self):
        m=FurnitureEnds(.05,.25);m.update([End((0,0),(1,0),.65,'depth_edge')]);r=m.current[0]
        def run(path, left):
            return choose_look([(r,(1,0),0,0)],lambda _:path,None,0,phase='late_sweep',speed=1,turn_speed=1,current_yaw=0,dwell=.8,max_extra=8,remaining=left)
        self.assertIsNone(run(12.01,200));self.assertIsNone(run(12,149.9));self.assertIsNotNone(run(12,150))

if __name__=='__main__': unittest.main()
