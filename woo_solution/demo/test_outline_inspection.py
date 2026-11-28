"""Offline field regressions on synthetic occupancy, costs and synchronized frame headers."""
import ast
import json
import math
import os
import tempfile
import unittest
from itertools import combinations
from pathlib import Path
from unittest.mock import patch

from types import SimpleNamespace as NS

import numpy as np
from outline_inspection import OutlineInspection, cell
from tiered_seen import Tiers

HERE = Path(__file__).resolve().parent
from corner_probe import interior
from outline_inspection import CAM_BACK, QUEUE_AGE, QUEUE_CAP, camera_model, first_hit, framed, tier_clear


def header(t, frame="map"):
    return NS(frame_id=frame, stamp=NS(sec=int(t), nanosec=round((t-int(t))*1e9)))


class SensorFixture:
    def now(self):
        return self.t

    def grid_info(self):
        return self.g, self.res, self.origin

    def robot(self):
        return self.xy

    def _goal_mask(self, points, *args, soft):
        assert soft
        return np.ones(len(points), dtype=bool)

    def event(self, kind, **data):
        self.events.append((kind, data))


def tiers(points=()):
    t = Tiers.__new__(Tiers)
    t.tier,t.all_tiers,t.clearance,t.max_z = 1,False,.25,0.
    t._cell_version,t._centres,t._blocked = None,None,False
    t.probe,t.starve_s = None,0.
    layer = NS(cell=.10,version=1,world_cells=lambda:np.asarray(points,float).reshape(-1,2))
    return t,layer


def setup(grid=None, robot=(2.4,3.2), origin=(0.,0.,0.), res=.05):
    node = SensorFixture()
    if grid is None:
        grid = np.zeros((150,225),np.int8)
        grid[61:70,83:96] = 100
    node.g,node.xy,node.origin,node.res = grid,np.asarray(robot),origin,res
    node.tiers,node.raised = tiers()
    node.started, node.limit, node.travel_speed = 0., 600., .3
    node.scan_clearance = node.virtual_clearance = node.observe_until = 0.
    node.events = []
    node.t=100.
    node.max_w=.7
    node.rec,node.finished=None,False
    origin_msg = NS(position=NS(x=0., y=0.), orientation=NS(x=0., y=0., z=0., w=1.))
    node.map_msg = NS(header=header(node.t))
    node.sweep_cost = NS(header=header(node.t), data=grid.ravel().copy(), info=NS(origin=origin_msg))
    info=node.sweep_cost.info
    info.height,info.width=grid.shape
    info.resolution=res
    info.origin.position.x,info.origin.position.y=origin[:2]
    info.origin.orientation.z,info.origin.orientation.w=math.sin(origin[2]/2),math.cos(origin[2]/2)
    node.camera_width_px,node.camera_height_px=1280,720
    node.camera_k=np.array([[1018.552,0.,639.598],[0.,1018.552,387.568],[0.,0.,1.]])
    return node


def inputs(node,route,t):
    node.t=t
    node.map_msg.header=node.sweep_cost.header=header(t)
    route.paired(node,header(t,'cam'))


def rank(node,route,yaw=0.,remaining=500):
    return route.rank(node,*node.grid_info(),node.xy,yaw,remaining)


class OutlineTests(unittest.TestCase):
    def setUp(self):
        self.n=setup()
        self.r=OutlineInspection(.175)
        inputs(self.n,self.r,100.)

    def views(self):
        return rank(self.n,self.r)

    def test_distinct_xy_both_ends_and_ranges(self):
        # Reach both ends from a lateral start; count physical regions and separation.
        self.n.xy=np.array([4.45,2.45])
        views=self.views()
        self.assertGreaterEqual(len(views),8)
        self.assertTrue(all(math.dist(a.xy,b.xy)>=.23 for a,b in combinations(views,2)))
        self.assertGreaterEqual(len({v.band for v in views}),2)
        self.assertTrue(any(v.xy[0]<4.15-.2 for v in views))
        self.assertTrue(any(v.xy[0]>4.75+.2 for v in views))
        self.assertGreaterEqual(len({round((v.yaw+math.pi)/(math.pi/4))%8 for v in views}),5)
        self.assertTrue(all(self.r.valid(self.n,v) for v in views))
        self.assertTrue(all(self.n.g[tuple(cell(v.target,.05,self.n.origin))]>=65 for v in views))

    def test_physical_and_cost_and_policy_entire_path(self):
        self.n.sweep_cost.data=self.n.g.copy()
        self.n.sweep_cost.data[:,70]=100
        self.n.sweep_cost.data=self.n.sweep_cost.data.ravel()
        self.n.g[49:54,60:65]=-1
        self.n._goal_mask=lambda pts,*a,soft: np.asarray(pts)[:,1]>2.75
        vv=self.views()
        self.assertTrue(vv)
        foot=interior((self.n.g>=0)&(self.n.g<25),.05,self.r.clearance)
        for v in vv:
            p=self.r.plans[v.xy]
            rc=cell(p.path,.05,self.n.origin)
            self.assertTrue(np.all(foot[tuple(rc.T)]))
            self.assertTrue(np.all(np.abs(np.diff(rc,axis=0)).sum(axis=1)==1))
            self.assertLess(max(rc[:,1]),70-4)
            self.assertGreater(min(np.asarray(p.path)[:,1]),2.75)
        self.n.sweep_cost.data[:]=99
        self.assertFalse(self.r.valid(self.n,vv[0]))
        self.assertFalse(self.views())

    def test_tier_veto_generates_alternate_and_dispatch_rechecks(self):
        first=self.views()[0]
        self.n.tiers,self.n.raised=tiers([first.xy])
        self.assertFalse(self.r.valid(self.n,first))
        views=self.views()
        self.assertGreater(self.r.stats['corner_diag']['counts']['tier_removed_generation'],0)
        self.assertTrue(views)
        self.assertGreater(math.dist(views[0].xy,first.xy),.25)
        self.assertEqual(views,self.n.tiers.safe_hops(self.n,self.n.xy,views,key=lambda v:v.xy))
        self.assertFalse(self.n.tiers._blocked)
        self.n.tiers,self.n.raised=tiers([self.n.xy])
        self.assertFalse(self.views())
        self.assertFalse(self.n.tiers._blocked)
        self.n.raised=None
        self.assertFalse(self.views())

    def test_hard_tier_parity_real_safe_hops_and_height_filter(self):
        rand=np.random.default_rng(7)
        robot=np.array([1.,-4.])
        points=rand.normal(size=(43,2))+robot
        for mode,all_tiers,max_z in ((1,False,0.),(1,False,.32),(2,True,.32),(2,False,0.)):
            t,layer=tiers(rand.normal(size=(6,2))+robot)
            self.n.tiers,self.n.raised=t,layer
            t.tier,t.all_tiers,t.max_z=mode,all_tiers,max_z
            layer.geometry_version,layer._voxels=1,{}
            layer.geometry=lambda:(np.array([[1.6,-4.,.28],[1.,-3.8,.88]]),None)
            expected=t.safe_hops(self.n,robot,list(map(tuple,points)))
            got=points[tier_clear(self.n,robot,points)]
            np.testing.assert_array_equal(got,np.array(expected).reshape(-1,2))

    def test_independent_optical_projection_and_unknown_corner(self):
        model=camera_model(self.n)
        for h in (360,720):
            k=tuple(a*h/720 for a in model)
            for z in (.32,.52,.79,1.08,1.33,1.59):
                for incidence in (.5,.85,1.):
                    if not framed(k,z,incidence):
                        continue
                    fx,fy,cx,cy,w,height=k
                    tilt=math.sqrt(1-incidence**2)
                    for size in (.05,.25):
                        x=np.array([-.5,.5])*size
                        zz=z+x*tilt
                        px=cx+fx*x*incidence/zz
                        self.assertGreaterEqual(px[1]-px[0],22.)
                        self.assertTrue(np.all((px>6)&(px<w-6)))
                        self.assertTrue(np.all(cy-fy*size*.5/zz>=6))
                        self.assertTrue(np.all(cy+fy*size*.5/zz<=height-6))
        self.assertFalse(framed(model,1.,.02))
        self.assertFalse(framed(None,1.,1.))
        g=np.zeros((4,4),np.int8)
        g[1,2]=-1
        g[3,3]=100
        self.assertIsNone(first_hit(g,np.array([0,0]),np.array([3,3])))

    def test_deferred_queue_survives_ordinary_travel_stale_entries_are_inert(self):
        self.n.xy=np.array([.40,3.25])
        # Separate the first pose from the outline with a full independent cost barrier.
        cg=self.n.g.copy();cg[:,32]=100
        self.n.sweep_cost.data=cg.ravel()
        self.assertEqual(self.views(),[])
        self.assertGreater(len(self.r.queue),0)
        self.n.xy=np.array([3.1,3.25])  # later ordinary goal, same current cost barrier
        inputs(self.n,self.r,125.)
        self.assertTrue(self.views())
        self.assertGreater(self.r.stats['corner_diag']['counts']['recalled_views'],0)
        self.assertLessEqual(len(self.r.queue),QUEUE_CAP)
        # Lose a polygon midpoint, but retain physical support: queued samples still reprice.
        import outline_inspection as impl
        original=impl.outlines
        def edges_changed(*a):
            labels,faces,centers=original(*a)
            return labels,[],centers
        with patch.object(impl,'outlines',edges_changed):
            self.assertTrue(self.views())
            self.assertGreater(self.r.stats['corner_diag']['counts']['retained_sides_revalidated'],0)
            self.n.g[:]=0
            self.assertFalse(self.views())
            inputs(self.n,self.r,126+QUEUE_AGE)
            self.assertFalse(self.views())
            self.assertEqual(self.r.queue,[])

    def test_reobserved_component_merging_into_wall_invalidates_choice(self):
        v=self.views()[0]
        self.n.g[65,83:155]=100
        self.n.map_msg=NS(header=header(self.n.t))
        self.assertFalse(self.r.valid(self.n,v))
        self.assertFalse(self.views())

    def test_spatially_distinct_unjoined_components_in_rotated_map(self):
        from corner_probe import world
        g=self.n.g.copy()
        g[72:82,80:94]=100   # separate measured component, leave free gap
        g[74:82,81:93]=-1    # open concave side
        origin=(7.,-3.,.89)
        robot=world(np.array([61,67]),.05,origin)
        n=setup(g,robot,origin)
        inputs(n,self.r,100.)
        views=rank(n,self.r)
        self.assertTrue(views)
        reg={tuple(np.round(p.center,3)) for p in self.r.queue}
        self.assertEqual(len(reg),2)
        self.assertTrue(all(self.r.valid(n,p) for p in views))
        # Confirm every inspection ray actually sees an occupied endpoint.
        for v in views:
            go,goal=cell([v.xy,v.target],.05,origin)
            np.testing.assert_equal(first_hit(g,go,goal),goal)

    def test_budget_freshness_and_actual_frontier_fallback(self):
        self.assertFalse(rank(self.n,self.r,remaining=26))
        self.n.t+=3.
        self.assertFalse(self.views())
        inputs(self.n,self.r,103.)
        self.n.camera_width_px=None
        self.assertFalse(self.views())
        self.n.camera_width_px=1280
        self.n.tiers,self.n.raised=tiers([self.n.xy])
        self.n.surface_route=self.n.corner_route=self.r
        self.n.target_count,self.n.tracks=3,{}
        self.n.batch=self.n.perimeter=self.n.furniture_ends=None
        self.n._restricting=lambda:False
        self.n._marker_pull=lambda *a:None
        self.n.blocked=NS(zones=[])
        self.n.face_coverage=False
        self.n._pose=lambda:(*self.n.xy,0.)
        self.n.measured=lambda _,f:f()
        ordinary=[np.array([.5,1.])]
        self.n._frontier_views=lambda *a:ordinary
        self.n._prefer_interior=extract('demo_autopilot.py','_prefer_interior',{}).__get__(self.n)
        fn=extract('demo_autopilot.py','_frontier_then_local',dict(
            frontier_goals_outside=lambda *a,**k:ordinary,np=np,TransformException=RuntimeError))
        self.assertIs(fn(self.n,*self.n.grid_info(),self.n.xy),ordinary)
        self.n.tiers,self.n.raised=tiers()
        inputs(self.n,self.r,112.)
        target=fn(self.n,*self.n.grid_info(),self.n.xy)
        np.testing.assert_equal(target[0],self.r.choice.xy)
        v=self.r.choice
        for i in range(3):
            self.r.dispatch(v,120+50*i)
            self.r.active=None
        self.assertFalse(self.r.due(500,100,1,True))

    def test_dwell_distinct_fresh_exact_pairs_and_deadline(self):
        v=self.views()[0]
        self.r.result(self.n,v,4,False)
        pts=np.array([[*v.target,z] for z in (.20,.24,.28)])
        def depth(t,h):
            self.n.t=t
            self.r.measured(self.n,h,pts,v.xy,v.yaw,.35)
        h=header(99.99,'cam')
        depth(100.,h)
        self.r.paired(self.n,h)
        self.assertFalse(self.r.hits)
        h=header(100.3,'cam')
        depth(100.4,h)
        self.r.paired(self.n,header(100.3,'other'))
        self.assertFalse(self.r.hits)
        self.r.paired(self.n,h)
        self.r.paired(self.n,h)
        self.assertEqual(len(self.r.hits),1)
        h=header(101.5,'cam')
        self.n.t=101.6
        self.r.paired(self.n,h)
        self.r.measured(self.n,h,pts+[0,0,.65],v.xy,v.yaw,.35)
        self.assertIsNotNone(self.r.waiting)
        depth(101.6,h)
        self.assertEqual(len(self.r.hits),2)
        self.assertIsNone(self.r.waiting)
        self.assertTrue(self.n.events[-1][1]['verified'])
        self.assertEqual(self.n.observe_until,101.6)
        self.r.result(self.n,v,4,False)
        self.n.t=self.r.until
        self.r.tick_dwell(self.n)
        self.assertFalse(self.n.events[-1][1]['verified'])
        self.assertEqual(self.n.events[-1][1]['matched_frames'],0)
        self.n.t=599.
        self.r.result(self.n,v,4,False)
        self.assertEqual(self.r.until,600.)
        self.r.result(self.n,v,4,True)
        self.assertIsNone(self.r.waiting)

    def test_default_off_and_launch_routes_exact_pair_and_radius(self):
        def mk(*a,**kw):return kw
        env=dict(Node=mk,IncludeLaunchDescription=mk,PythonLaunchDescriptionSource=mk,
                 get_package_share_directory=lambda _:'.',RegisterEventHandler=mk,OnProcessExit=mk,
                 LaunchConfiguration=lambda k:NS(perform=lambda ctx:ctx.get(k,'false')),
                 run_path=lambda _:dict(transit_replan_mode=lambda _:'periodic',
                                        prepare_transit=lambda _r,nav,*_:(nav,'navigate_transit.xml')),
                 SERVERS=[],HERE=HERE,Path=Path,os=os,json=json)
        build=extract('demo.launch.py','setup',env)
        with tempfile.TemporaryDirectory() as td:
            Path(td,'params_meta.json').write_text('{"robot_radius":0.211}')
            ctx=dict(run_dir=td,speed='.3',max_angular='.7',scan_angular='0',target_count='3',
                     time_limit='600',camera_transport='rgbjpeg',dashboard='false')
            for flag,expected in (({},False),({'outline_inspection':True},True),({'box_corner_probe':True},True)):
                with patch.dict(os.environ,TB4_AUTOPILOT_PARAMS=json.dumps(flag)):
                    actions=build(ctx)
                params={a['name']:a['parameters'][0] for a in actions if 'parameters' in a}
                self.assertEqual(params['aruco_depth']['box_corner_probe'],expected)
                self.assertEqual(params['autopilot'].get('outline_inspection',False),flag.get('outline_inspection',False))
                self.assertEqual(params['autopilot']['prior_dir'],'')
                self.assertEqual(params['autopilot'].get('corner_footprint_radius'),.211 if expected else None)
            flags = dict(outline_inspection=True, recovery_swept_handoff=True)
            Path(td, 'studio_room_allowed.yaml').touch()
            with patch.dict(os.environ, TB4_PRIOR_DIR=td, TB4_AUTOPILOT_PARAMS=json.dumps(flags)):
                actions = build(dict(ctx, prior_room='true', room_scope='glass', scan_wall='true'))
            params = {a['name']: a['parameters'][0] for a in actions if 'parameters' in a}
            self.assertIn('glass_scan_wall', params)
            self.assertEqual(params['autopilot']['prior_dir'], td)
            self.assertTrue(params['autopilot']['outline_inspection'])
            self.assertTrue(params['demo_relay']['recovery_swept_handoff'])
            clutter_flags = dict(outline_inspection=True, clutter_navigation=True)
            with patch.dict(os.environ, TB4_PRIOR_DIR=td, TB4_AUTOPILOT_PARAMS=json.dumps(clutter_flags)):
                actions = build(dict(ctx, prior_room='true', room_scope='glass', scan_wall='true'))
            cparams = {a['name']: a['parameters'][0] for a in actions if 'parameters' in a}
            self.assertIn('glass_scan_wall', cparams)
            self.assertEqual(cparams['autopilot']['prior_dir'], td)
            self.assertTrue(cparams['autopilot']['outline_inspection'])
            self.assertFalse(cparams['demo_relay']['recovery_swept_handoff'])
            for flags,prior in (({'outline_inspection':'true'},'false'),({'outline_inspection':True},'true'),
                                ({'outline_inspection':True,'prior_dir':'studio'},'false'),
                                ({'outline_inspection':True,'box_corner_probe':True},'false')):
                with patch.dict(os.environ,TB4_AUTOPILOT_PARAMS=json.dumps(flags)),self.assertRaises(ValueError):
                    build(dict(ctx,prior_room=prior))

    def test_cost_mask_avoids_double_erosion_and_prioritizes_box_from_snapped_start(self):
        from corner_probe import cost_mask
        g = np.zeros((200, 200), np.int8)
        g[96:104, 96:104] = 100   # 0.40 x 0.40 m solid interior box at (4.8..5.2, 4.8..5.2)
        g[78:81, 60:62] = 100      # 0.10 x 0.15 m small chair leg near start
        # Build realistic Nav2 costmap halo (99 within 0.15 m of 100 obstacles)
        cost = g.copy()
        for r0 in range(-3, 4):
            for c0 in range(-3, 4):
                if 0 < r0 * r0 + c0 * c0 <= 9:
                    shifted = np.roll(np.roll(g == 100, r0, axis=0), c0, axis=1)
                    cost[(shifted) & (cost < 99)] = 99
        # Verify cost_mask keeps corridor outside 99 halo (>= 0.305 m from 100 obstacle) traversable without double-eroding
        mask = cost_mask(cost, .05, (0., 0., 0.), g.shape, .05, (0., 0., 0.), .23)
        self.assertFalse(mask[83, 61])  # inside 99 halo
        self.assertTrue(mask[87, 61])   # 0.35 m from 100 (old double-erosion blocked up to row 89!)
        n = setup(g, robot=(3.30, 4.05), origin=(0., 0., 0.), res=.05)
        n.scan_clearance = 0.40  # field scan clearance must NOT block OutlineInspection BFS!
        n.sweep_cost.data = cost.ravel()
        # Robot starts 0.15 m from leg halo; snapped BFS + _travel_allowed finds box viewpoints!
        r = OutlineInspection(.175, max_goals=16, cooldown_s=6.0, max_path=7.5, sense_radius=9.0)
        inputs(n, r, 100.)
        views = rank(n, r)
        self.assertTrue(views)
        # First viewpoint targets the larger solid box around (5.0, 5.0), not the small leg
        self.assertLess(math.dist(views[0].target, (5.0, 5.0)), 0.35)
        self.assertTrue(r.valid(n, views[0]))
        for i in range(4):
            r.dispatch(views[0], 100. + 7. * i)
            r.active = None
        self.assertTrue(r.due(121. + views[0].seconds + 7., 400., 1, True))

def extract(file,name,env):
    tree=ast.parse((HERE/file).read_text())
    fn=next(f for f in ast.walk(tree) if isinstance(f,ast.FunctionDef) and f.name==name)
    exec(compile(ast.Module(body=[fn],type_ignores=[]),file,'exec'),env)
    return env[name]


if __name__=='__main__':
    unittest.main()
