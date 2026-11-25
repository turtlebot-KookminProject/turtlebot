import math, unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch
from end_batch import Batch, Look, order, prefix


def p(i,x,a=0):
    return Look(NS(id=i,attempted=False,completed=''),(float(x),0.),0.,a,'end_batch',0.,0.,0.)

class TestBatch(unittest.TestCase):
    def test_order_uses_path_and_unique(self):
        pts=[p(1,1),p(2,2),p(3,3),p(1,4)]
        def cost(a,b):
            return abs({0:0,1:6,2:1,3:3,4:8}[a[0]]-{0:0,1:6,2:1,3:3,4:8}[b[0]])
        self.assertEqual([v.record.id for v in order(pts,(0,0),None,cost)],[2,3,1])
    def test_budget_with_return(self):
        q,est,ret=prefix([p(1,2),p(2,4)],(0,0),0,(0,0),math.dist,1,1,1,68,60)
        self.assertEqual(([x.record.id for x in q],est,ret),([1],3,2))
    def test_zero_budget(self):
        self.assertFalse(prefix([p(1,1)],(0,0),0,None,math.dist,1,1,1,60,60)[0])
    def setUp(self):
        self.b=Batch();self.now=100.;self.n=NS(now=lambda:self.now,started=0,limit=600,travel_speed=.3,max_w=.7,scan_clearance=.32,tracks={},event=Mock(),rec=None,furniture_goal=True,cancel_requested=False,cancel=Mock(),furniture_dwell=None)
    def choose(self,views,late=True):
        with patch('end_batch.pair_cost',return_value=math.dist):
            return self.b.choose(self.n,[(p.record,p.xy,p.yaw,p.angle) for p in views],None,.1,None,(0,0),0,None,late,1.)
    def test_yield_and_cooldown(self):
        self.choose([p(1,1)]);self.n.tracks={7:{'confirmed':False,'stamps':[100.]}};self.b.tick(self.n,100.)
        self.n.cancel.assert_called_once();self.assertEqual(self.b.stats['yielded'],1);self.assertEqual(self.b.until,130.)
    def test_retry_angle_then_stop(self):
        views=[p(1,1),p(1,2,25)];q=self.choose(views);self.b.failure(self.n,q,'contact');self.assertFalse(q.record.attempted)
        self.assertIsNone(self.choose(views)); self.now+=31; q=self.choose(views);self.assertEqual(q.angle,25)
        self.b.failure(self.n,q,'abort');self.now+=31;self.assertIsNone(self.choose(views));self.assertFalse(q.record.completed)
    def test_no_path_after_plan(self):
        self.choose([p(1,1)]);self.assertIsNone(self.choose([]));self.assertEqual(self.b.failed,{1:[0]})
    def test_threshold_and_arrival(self):
        self.assertIsNone(self.choose([p(1,1),p(2,2)],False));q=self.choose([p(i,i) for i in range(1,7)],False);self.assertLessEqual(len(self.b.queue),5);self.n.action_start=98.;self.b.arrived(self.n,q);self.assertTrue(q.record.attempted);self.assertFalse(q.record.completed)
    def test_off_delegates_to_original_greedy(self):
        import demo_autopilot as da
        n=Mock(started=0.,limit=600.,raised=Mock(),batch=None,camera_height_px=720.,furniture_sweep_after=420.,furniture_low_frontiers=1,furniture_detour_sec=8.,travel_speed=.3,max_w=.7,scan_dwell=.8,scan_clearance=.32,virtual_clearance=.32)
        n.now.return_value=100.;n._pose.return_value=(0,0,0)
        with patch.object(da,'furniture_end_poses',return_value=[p(1,1)]),patch.object(da,'furniture_route_costs',return_value=(1,2,3)),patch.object(da,'choose_look') as greedy:
            self.assertIs(da.DemoAutopilot._furniture_look(n,None,.1,(0,0,0),(0,0),(2,0),2),greedy.return_value);self.assertEqual(greedy.call_args.kwargs['phase'],'detour')

if __name__=='__main__':unittest.main()
