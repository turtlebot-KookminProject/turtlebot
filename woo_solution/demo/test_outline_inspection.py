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
from outline_inspection import CAM_BACK, QUEUE_AGE, QUEUE_CAP, camera_model, first_hit, framed, path_tier_clear, tier_clear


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
        self.assertTrue(all(path_tier_clear(self.n,[self.r.plans[v.xy].path])[0] for v in views))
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
        hb_env={}
        extract('demo_autopilot.py','_measured_with_heartbeat',hb_env)
        fn=extract('demo_autopilot.py','_frontier_then_local',dict(
            frontier_goals_outside=lambda *a,**k:ordinary,np=np,TransformException=RuntimeError,**hb_env))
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

    def test_narrow_aisle_reachability_preserves_strict_endpoint_policy(self):
        import cv2
        g = np.zeros((200, 200), np.int8)
        # Two walls forming a 0.80 m narrow aisle (16 free cells: cols 92..107) touching map borders
        g[70:100, :92] = 100
        g[70:100, 108:] = 100
        # 0.40 x 0.40 m target box behind the aisle at (4.8..5.2, 6.3..6.7)
        g[126:134, 96:104] = 100

        # 1) Larger robot clearance (0.40 m) sealed the 0.80 m aisle before, now traverses via transit_clearance=0.22
        n_wide = setup(g.copy(), robot=(5.0, 2.8), origin=(0., 0., 0.), res=.05)
        mask_batch_sizes = []
        def tracking_goal_mask(pts, *args, soft):
            assert soft
            mask_batch_sizes.append(len(pts))
            return np.ones(len(pts), dtype=bool)
        n_wide._goal_mask = tracking_goal_mask
        r_wide = OutlineInspection(.365, max_goals=16, cooldown_s=6.0, max_path=7.5, sense_radius=9.0)
        inputs(n_wide, r_wide, 100.)
        views_wide = rank(n_wide, r_wide)
        self.assertTrue(views_wide)
        self.assertLess(math.dist(views_wide[0].target, (5.0, 6.5)), 0.45)
        self.assertTrue(all(r_wide.valid(n_wide, v) for v in views_wide))
        # _goal_mask only runs on final candidate endpoints, never on thousands of BFS cells
        self.assertTrue(mask_batch_sizes)
        self.assertLessEqual(max(mask_batch_sizes), 64)
        # Strict endpoint clearance (0.40 m) still rejects endpoints placed too close to an obstacle
        v0 = views_wide[0]
        obs_rc = cell((v0.xy[0] + .25, v0.xy[1]), .05, n_wide.origin)
        n_wide.g[obs_rc[0], obs_rc[1]] = 100
        n_wide.map_msg = NS(header=header(n_wide.t))
        self.assertFalse(r_wide.valid(n_wide, v0))

        # CornerRoute keeps strict .30 m start tolerance and full-path self.clearance
        from corner_route import CornerRoute
        cr = CornerRoute(.365)
        inputs(n_wide, cr, 100.)
        n_cr = setup(g.copy(), robot=(5.0, 2.8), origin=(0., 0., 0.), res=.05)
        inputs(n_cr, cr, 100.)
        self.assertEqual(cr.rank(n_cr, *n_cr.grid_info(), n_cr.xy, 0., 300.), [])  # 0.80 m aisle sealed for CornerRoute at 0.40 m
        self.assertEqual(cr._start_tolerance(.05), .30)

        # 2) Virtual wall alongside the aisle no longer blocks transit, while virtual/blocked/raised endpoints stay filtered
        n = setup(g.copy(), robot=(5.0, 2.8), origin=(0., 0., 0.), res=.05)
        n.virtual_clearance = 0.45
        virtual_pts = np.array([[4.80, 4.25], [5.80, 6.50]])  # [0] near aisle edge; [1] near east side of box
        blocked_center = np.array([5.0, 5.75])  # south side of box
        blocked_r = 0.55
        def policy_goal_mask(pts, grid_arg, res_arg, origin_arg, clr, vclr, soft):
            assert soft
            p = np.atleast_2d(np.asarray(pts, float))[:, :2]
            ok = np.linalg.norm(p - blocked_center, axis=1) >= blocked_r
            d_virt = np.linalg.norm(p[:, None, :] - virtual_pts[None, :, :], axis=2).min(axis=1)
            ok &= d_virt >= max(clr, vclr)
            occ = np.argwhere(grid_arg >= 65)
            if len(occ):
                from corner_probe import world
                occ_xy = world(occ, res_arg, origin_arg)
                d_map = np.linalg.norm(p[:, None, :] - occ_xy[None, :, :], axis=2).min(axis=1)
                ok &= d_map >= clr
            return ok
        n._goal_mask = policy_goal_mask
        r = OutlineInspection(.175, max_goals=16, cooldown_s=6.0, max_path=7.5, sense_radius=9.0)
        inputs(n, r, 100.)
        views = rank(n, r)
        self.assertTrue(views)
        self.assertGreater(r.stats['corner_diag']['counts'].get('policy_filtered', 0), 0)
        for v in views:
            self.assertGreaterEqual(math.dist(v.xy, blocked_center), blocked_r)
            self.assertGreaterEqual(min(math.dist(v.xy, vp) for vp in virtual_pts), 0.45)
            self.assertTrue(r.valid(n, v))
        # Post-ranking blocked zone over chosen destination must invalidate both _policy_mask and valid()
        chosen = views[0]
        blocked_center[:] = chosen.xy
        self.assertFalse(r._policy_mask(n, r.plans[chosen.xy].path, *n.grid_info()))
        self.assertFalse(r.valid(n, chosen))

    def test_start_local_snap_widened_and_near_obstacle_fallback(self):
        # 1) Widened 0.45 m snap onto traversable (robot is 0.35 m inside cost=99 halo)
        g = np.zeros((180, 180), np.int8)
        g[110:118, 86:94] = 100  # target box at (4.3..4.7, 5.5..5.9)
        cost = g.copy()
        cost[:77, :] = 99
        n = setup(g.copy(), robot=(4.525, 3.525), origin=(0., 0., 0.), res=.05)  # row 70; traversable starts at row 77 (0.35 m)
        n.sweep_cost.data = cost.ravel()
        r = OutlineInspection(.175, max_goals=16, cooldown_s=6.0, max_path=7.5, sense_radius=9.0)
        inputs(n, r, 100.)
        views = rank(n, r)
        self.assertTrue(views)
        counts = r.stats['corner_diag']['counts']
        self.assertEqual(counts['start_snapped'], 1)
        self.assertEqual(counts.get('no_safe_travel', 0), 0)
        self.assertTrue(r.valid(n, views[0]))
        self.assertLessEqual(math.dist(n.xy, r.plans[views[0].xy].path[0]), 0.45 + 0.05)

        # 2) Near-obstacle fallback onto safe[ws] & free when traversable has no cell within 0.45 m
        # Unknown strip in SLAM up to row 73 pushes SLAM interior(0.22) out to row 79 (0.50 m from row 69),
        # while sweep_cost is clear at row 78 (0.45 m from row 69, 4-adjacent to row 79 traversable).
        g2 = np.zeros((180, 180), np.int8)
        g2[110:118, 86:94] = 100
        g2[55:74, 70:110] = -1
        n2 = setup(g2, robot=(4.525, 3.475), origin=(0., 0., 0.), res=.05)  # row 69, col 90
        r2 = OutlineInspection(.175, max_goals=16, cooldown_s=6.0, max_path=7.5, sense_radius=9.0)
        inputs(n2, r2, 100.)
        views2 = rank(n2, r2)
        self.assertTrue(views2)
        c2 = r2.stats['corner_diag']['counts']
        self.assertEqual(c2['start_snapped'], 1)
        self.assertEqual(c2.get('no_safe_travel', 0), 0)
        self.assertEqual(tuple(cell(r2.plans[views2[0].xy].path[0], .05, n2.origin)), (78, 90))
        self.assertTrue(r2.valid(n2, views2[0]))

        # 3) Fallback onto (walk>=0)&(walk<25) when safe[ws] & free also has no cell within 0.45 m
        n3 = setup(g2.copy(), robot=(4.525, 3.475), origin=(0., 0., 0.), res=.05)
        cost3 = np.zeros_like(g2)
        cost3[:79, :] = 99
        cost3[110:118, 86:94] = 100
        n3.sweep_cost.data = cost3.ravel()
        r3 = OutlineInspection(.175, max_goals=16, cooldown_s=6.0, max_path=7.5, sense_radius=9.0)
        inputs(n3, r3, 100.)
        views3 = rank(n3, r3)
        self.assertTrue(views3)
        c3 = r3.stats['corner_diag']['counts']
        self.assertEqual(c3['start_snapped'], 1)
        self.assertEqual(c3.get('no_safe_travel', 0), 0)
        self.assertEqual(tuple(cell(r3.plans[views3[0].xy].path[0], .05, n3.origin)), (78, 90))
        self.assertTrue(r3.valid(n3, views3[0]))

        # 4) Completely trapped (>0.55 m from any traversable) still reports no_safe_travel cleanly
        g4 = np.zeros((180, 180), np.int8)
        g4[110:118, 86:94] = 100
        g4[56:85, 76:105] = 100
        g4[70, 90] = 0
        n4 = setup(g4, robot=(4.525, 3.525), origin=(0., 0., 0.), res=.05)
        r4 = OutlineInspection(.175, max_goals=16, cooldown_s=6.0, max_path=7.5, sense_radius=9.0)
        inputs(n4, r4, 100.)
        self.assertEqual(rank(n4, r4), [])
        self.assertEqual(r4.stats['corner_diag']['counts']['no_safe_travel'], 1)

    def test_offline_run5_map_reachability(self):
        import cv2, yaml
        run_dir = Path('/home/rnd/tb4_demo/runs/20261128_115015')
        map_pgm = run_dir / 'map.pgm'
        if not map_pgm.is_file():
            self.skipTest('Run 5 map.pgm not present')
        info = yaml.safe_load((run_dir / 'map.yaml').read_text())
        img = cv2.imread(str(map_pgm), cv2.IMREAD_UNCHANGED)
        raw_grid = np.full(img.shape, -1, np.int8)
        raw_grid[img >= 250] = 0
        raw_grid[img <= 10] = 100
        grid = np.flipud(raw_grid)
        res = info['resolution']
        origin = (*info['origin'][:2], info['origin'][2])
        events = [json.loads(line) for line in (run_dir / 'events.jsonl').read_text().splitlines()]
        sr = [e for e in events if e.get('event') == 'surface_route_plan'
              and e.get('corner_diag', {}).get('input_gate') == 'passed']
        self.assertGreaterEqual(len(sr), 10)

        old_unreach = new_unreach = total_placements = 0
        for e in sr:
            pose = e['corner_diag']['pose']
            robot = np.array(pose[:2], float)
            n = setup(grid.copy(), robot=robot, origin=origin, res=res)
            r_new = OutlineInspection(.365, max_goals=16, cooldown_s=6.0, max_path=7.5, sense_radius=9.0)
            inputs(n, r_new, 100.)
            views_new = rank(n, r_new, yaw=pose[2])
            c_new = r_new.stats['corner_diag']['counts']
            self.assertTrue(views_new)
            self.assertTrue(all(r_new.valid(n, v) for v in views_new))
            new_unreach += c_new.get('unreachable', 0)
            total_placements += c_new.get('placements', 0)

            r_old = OutlineInspection(.365, max_goals=16, cooldown_s=6.0, max_path=7.5, sense_radius=9.0)
            r_old._transit_clearance = lambda: r_old.clearance
            inputs(n, r_old, 100.)
            rank(n, r_old, yaw=pose[2])
            old_unreach += r_old.stats['corner_diag']['counts'].get('unreachable', 0)

        self.assertGreater(total_placements, 0)
        self.assertLess(new_unreach, old_unreach)

    def test_path_tier_clear_allows_detour_around_raised_box_and_blocks_path_collision(self):
        g = np.zeros((160, 160), np.int8)
        g[96:104, 96:104] = 100  # 0.40 x 0.40 m box around (5.0, 5.0)
        n = setup(g.copy(), robot=(4.0, 5.0), origin=(0., 0., 0.), res=.05)
        n.tiers, n.raised = tiers([(4.95, 5.0), (5.05, 5.0)])
        r = OutlineInspection(.175, max_goals=16, cooldown_s=6.0, max_path=3.5, sense_radius=6.0)
        inputs(n, r, 100.)
        views = rank(n, r)
        east_views = [v for v in views if v.xy[0] > 5.4]
        self.assertTrue(east_views)
        # Straight chord crosses the box's raised cells (tier_clear=False),
        # while BFS path detours around the box (path_tier_clear=True).
        self.assertTrue(any(not tier_clear(n, n.xy, [v.xy])[0] for v in east_views))
        self.assertTrue(all(r.valid(n, v) and path_tier_clear(n, [r.plans[v.xy].path])[0] for v in east_views))

        # Verify demo_autopilot._frontier_then_local keeps opposite-side view via filter_tiers.
        n.surface_route = n.corner_route = r
        n.target_count, n.tracks = 3, {}
        n.batch = n.perimeter = n.furniture_ends = None
        n._restricting = lambda: False
        n._marker_pull = lambda *a: None
        n.blocked = NS(zones=[])
        n.face_coverage = False
        n._pose = lambda: (*n.xy, 0.)
        n.measured = lambda _, f: f()
        ordinary = [np.array([.5, 1.])]
        n._frontier_views = lambda *a: ordinary
        n._prefer_interior = extract('demo_autopilot.py', '_prefer_interior', {}).__get__(n)
        hb_env = {}
        extract('demo_autopilot.py', '_measured_with_heartbeat', hb_env)
        fn = extract('demo_autopilot.py', '_frontier_then_local', dict(
            frontier_goals_outside=lambda *a, **k: ordinary, np=np, TransformException=RuntimeError, **hb_env))
        r.next_plan = -math.inf
        chosen = fn(n, *n.grid_info(), n.xy)
        self.assertIsNot(chosen, ordinary)
        self.assertFalse(n.tiers._blocked)
        self.assertIsNotNone(r.choice)
        self.assertTrue(path_tier_clear(n, [r.plans[r.choice.xy].path])[0])

        # Placing raised obstacles across both BFS detour corridors around x=5.0 blocks east views.
        r.next_plan = -math.inf
        r.choice = None
        n.tiers, n.raised = tiers([(4.95, 5.0), (5.05, 5.0), (5.0, 5.65), (5.0, 6.1), (5.0, 6.55), (5.0, 4.35), (5.0, 3.9), (5.0, 3.45)])
        views_blocked = rank(n, r)
        self.assertGreater(r.stats['corner_diag']['counts']['tier_removed_generation'], 0)
        self.assertFalse([v for v in views_blocked if v.xy[0] > 5.4])
        # Straight-path check directly confirms a colliding path is rejected.
        self.assertFalse(path_tier_clear(n, [[(4.0, 5.0), (4.5, 5.65), (5.0, 5.65), (5.8, 5.0)]])[0])

    def test_confirmed_marker_face_skipped_and_box_deprioritized(self):
        g = np.zeros((160, 160), np.int8)
        g[96:104, 76:84] = 100   # Box A centered near (4.0, 5.0)
        g[96:104, 116:124] = 100 # Box B centered near (6.0, 5.0)
        n = setup(g, robot=(5.0, 4.1), origin=(0., 0., 0.), res=.05)
        confirmed_xy = (4.0, 4.825)
        n.tracks = {1: {'confirmed': True, 'points': [np.array([*confirmed_xy, 0.2])]}}
        r = OutlineInspection(.175, max_goals=16, cooldown_s=6.0, max_path=4.5, sense_radius=6.0)
        inputs(n, r, 100.)
        views = rank(n, r, yaw=math.pi / 2)
        self.assertTrue(views)
        self.assertGreater(r.stats['corner_diag']['counts'].get('confirmed_marker_face', 0), 0)
        # Confirmed marker face itself is skipped; uninspected Box B outranks other faces of Box A.
        box_a_views = [v for v in views if math.dist(v.region, (4.0, 5.0)) < 0.35]
        self.assertTrue(all(math.dist(v.target, confirmed_xy) >= 0.35 for v in box_a_views))
        self.assertLess(math.dist(views[0].region, (6.0, 5.0)), 0.35)

    def test_path_tier_clear_adjacent_departure_and_veto_conditions(self):
        g = np.zeros((160, 160), np.int8)
        g[96:104, 96:104] = 100  # 0.40 x 0.40 m box around (5.0, 5.0)
        n = setup(g.copy(), robot=(4.025, 5.025), origin=(0., 0., 0.), res=.05)
        # Adjacent raised obstacle 0.18 m behind robot (west); radius = 0.25 + 0.10/sqrt(2) ~= 0.3207 m.
        n.tiers, n.raised = tiers([(3.845, 5.025)])
        r = OutlineInspection(.175, max_goals=16, cooldown_s=6.0, max_path=3.5, sense_radius=6.0)
        inputs(n, r, 100.)
        views = rank(n, r)
        self.assertTrue(views)
        self.assertTrue(all(r.valid(n, v) and path_tier_clear(n, [r.plans[v.xy].path])[0] for v in views))

        # Direct path_tier_clear checks: outward departure passes; non-outward, re-entry, endpoint collision fail.
        outward = [(4.025, 5.025), (4.075, 5.025), (4.125, 5.025), (4.175, 5.025), (4.225, 5.025), (4.325, 5.025)]
        tangential = [(4.025, 5.025), (4.025, 5.075), (4.075, 5.075), (4.175, 5.075), (4.275, 5.075)]
        reentry = [(4.025, 5.025), (4.075, 5.025), (4.125, 5.025), (4.175, 5.025), (4.125, 5.025), (4.175, 5.025), (4.325, 5.025)]
        end_inside = [(4.025, 5.025), (4.075, 5.025), (4.125, 5.025)]
        self.assertTrue(path_tier_clear(n, [outward])[0])
        self.assertFalse(path_tier_clear(n, [tangential])[0])
        self.assertFalse(path_tier_clear(n, [reentry])[0])
        self.assertFalse(path_tier_clear(n, [end_inside])[0])

        # Far raised obstacle along path or at endpoint still rejects.
        n.tiers, n.raised = tiers([(3.845, 5.025), (4.45, 5.025)])
        self.assertFalse(path_tier_clear(n, [outward])[0])

        # d0 <= 0.12 m rejects immediately in both path_tier_clear and rank().
        for obs_x in (3.905, 3.925):
            n.tiers, n.raised = tiers([(obs_x, 5.025)])
            self.assertFalse(path_tier_clear(n, [outward])[0])
            self.assertEqual(rank(n, r), [])

    def test_inspected_structures_and_low_score_confirmed_box_skipped(self):
        # (1) inspected_structures within 0.70 m skips Box A cleanly while keeping Box B.
        g = np.zeros((160, 160), np.int8)
        g[96:104, 76:84] = 100   # Box A near (4.0, 5.0)
        g[96:104, 116:124] = 100 # Box B near (6.0, 5.0)
        n = setup(g, robot=(5.0, 4.1), origin=(0., 0., 0.), res=.05)
        n.inspected_structures = [np.array([4.0, 5.0]), np.array([float('nan'), 1.0])]
        r = OutlineInspection(.175, max_goals=16, cooldown_s=6.0, max_path=4.5, sense_radius=6.0)
        inputs(n, r, 100.)
        views = rank(n, r, yaw=math.pi / 2)
        self.assertTrue(views)
        self.assertGreater(r.stats['corner_diag']['counts'].get('inspected_structure_skipped', 0), 0)
        self.assertTrue(all(math.dist(v.region, (4.0, 5.0)) >= 0.70 for v in views))
        self.assertTrue(all(math.dist(v.region, (6.0, 5.0)) < 0.35 for v in views))

        # (2) Penalized confirmed box with negative/non-positive score is skipped cleanly.
        g2 = np.zeros((160, 160), np.int8)
        g2[46:54, 96:104] = 100  # Box near (5.0, 2.5)
        n2 = setup(g2, robot=(5.0, 4.2), origin=(0., 0., 0.), res=.05)
        n2.tracks = {7: {'confirmed': True, 'points': [np.array([5.0, 2.325, 0.2])]}}
        r2 = OutlineInspection(.175, max_goals=16, cooldown_s=6.0, max_path=1.8, sense_radius=6.0)
        inputs(n2, r2, 100.)
        views2 = rank(n2, r2, yaw=-math.pi / 2)
        self.assertEqual(views2, [])
        self.assertGreater(r2.stats['corner_diag']['counts'].get('confirmed_box_low_score', 0), 0)

    def test_end_strip_keeps_boxes_and_confirmed_mode_skips_only_confirmed_structures(self):
        from room_end_filter import RoomEndFilter

        # 18 m x 8 m room with Box A in west end strip (x=1.2) and interior Box B (x=9.0).
        g = np.zeros((200, 400), np.int8)
        g[:, :] = -1
        g[20:180, 20:380] = 0
        g[96:104, 40:48] = 100   # Box near x = 1.2 m (inside west 2.2 m strip)
        g[96:104, 196:204] = 100 # Box near x = 9.0 m (interior)
        n = setup(g, robot=(2.4, 5.0), origin=(-1.0, 0.0, 0.0), res=.05)
        n.end_filter = RoomEndFilter(margin_m=2.2)
        n.outline_skip_inspected_structures = 'confirmed'
        # Unconfirmed structure_view sighting near Box A (1.2, 5.0) must NOT skip Box A.
        n.inspected_structures = [np.array([1.2, 5.0])]
        n.tracks = {}
        r = OutlineInspection(.175, max_goals=16, cooldown_s=6.0, max_path=4.5, sense_radius=6.0)
        inputs(n, r, 100.)
        views = rank(n, r)
        self.assertTrue(any(math.dist(v.region, (1.2, 5.0)) < 0.35 for v in views))

        # Once a confirmed marker sits near (1.2, 5.0), inspected_structures skips Box A.
        r.next_plan = -math.inf
        r.choice = None
        n.tracks = {11: {'confirmed': True, 'points': [np.array([1.2, 4.825, 0.2])]}}
        views_after = rank(n, r)
        self.assertGreater(r.stats['corner_diag']['counts'].get('inspected_structure_skipped', 0), 0)
        self.assertFalse(any(math.dist(v.region, (1.2, 5.0)) < 0.35 for v in views_after))

    def test_frontier_caps_throttle_outline_only_while_frontiers_remain(self):
        # Box A near (3.0, 3.8) (standoff < 2.0 m from robot at (3.0, 5.0)); Box B near (7.4, 5.0) (standoff > 2.0 m).
        g = np.zeros((160, 200), np.int8)
        g[72:80, 56:64] = 100    # Box A
        g[96:104, 144:152] = 100 # Box B
        n = setup(g, robot=(3.0, 5.0), origin=(0., 0., 0.), res=.05)
        r = OutlineInspection(
            .175,
            max_goals=16,
            cooldown_s=6.0,
            max_path=4.5,
            sense_radius=6.0,
            frontier_cooldown_s=30.0,
            frontier_max_path=2.0,
            frontier_max_goals=2,
        )
        inputs(n, r, 100.)

        # Without frontiers, full max_path=4.5 allows reaching Box B views.
        self.assertTrue(r.due(100., 500., 1, False))
        views_nf = rank(n, r, yaw=0.0)
        self.assertTrue(any(math.dist(v.region, (7.4, 5.0)) < 0.35 for v in views_nf))

        # With frontiers present, frontier_max_path=2.0 keeps near Box A views and excludes far Box B views.
        r.next_plan = -math.inf
        r.choice = None
        self.assertTrue(r.due(100., 500., 1, True))
        views_f = rank(n, r, yaw=-math.pi / 2)
        self.assertTrue(any(math.dist(v.region, (3.0, 3.8)) < 0.35 for v in views_f))
        self.assertFalse(any(math.dist(v.region, (7.4, 5.0)) < 0.35 for v in views_f))

        # Dispatch once at t=100; after base cooldown_s=6 passes (but <30s frontier_cooldown), only non-frontier is due.
        v1 = views_f[0]
        r.dispatch(v1, 100.)
        r.active = None
        t_mid = 100. + v1.seconds + 7.
        self.assertLess(t_mid, 130.)
        self.assertFalse(r.due(t_mid, 500., 1, True))
        self.assertTrue(r.due(t_mid, 500., 1, False))
        self.assertTrue(r.due(131., 500., 1, True))

        # After 2 dispatches, frontier_max_goals=2 blocks frontier OutlineInspection even past cooldown,
        # while non-frontier OutlineInspection still has budget up to max_goals=16.
        v2 = views_f[1] if len(views_f) > 1 else v1
        r.dispatch(v2, 131.)
        r.active = None
        self.assertFalse(r.due(200., 500., 1, True))
        self.assertTrue(r.due(200., 500., 1, False))

def extract(file,name,env):
    tree=ast.parse((HERE/file).read_text())
    fn=next(f for f in ast.walk(tree) if isinstance(f,ast.FunctionDef) and f.name==name)
    exec(compile(ast.Module(body=[fn],type_ignores=[]),file,'exec'),env)
    return env[name]


if __name__=='__main__':
    unittest.main()
