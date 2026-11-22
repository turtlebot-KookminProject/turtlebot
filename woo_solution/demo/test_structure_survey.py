"""Offline tests of the actual route API. Evaluation annotations never enter planner inputs."""
from collections import Counter
import json
import math
from pathlib import Path
import unittest

import cv2
import numpy as np
import yaml
from osp_tb4.core import VisibilityPlanner, cells_to_world, world_to_cell

from camera_framing import CAM_BACK, CAM_Z
from structure_survey import StructureSurvey, compact_sides
from surface_route import InterleavedRoute, wrap
from test_surface_route import planner_node, recorded_map, room


def rectangle_faces(row0, col0, row1, col1, res, origin):
    """Independent evaluation annotations, one centred vertical print on each occupied face."""
    mid_col, mid_row = (col0+col1)//2, (row0+row1)//2
    cells = [(row0,mid_col,-math.pi/2), (mid_row,col1,0.),
             (row1,mid_col,math.pi/2), (mid_row,col0,math.pi)]
    return [(cells_to_world(r,c,res,origin)[0], normal+origin[2]) for r,c,normal in cells]


def readable_faces(node, scene, view, faces):
    """Endpoint-only metric: a hypothetical low 5 cm print, 22 px, framing and a clear centre ray."""
    grid,res,origin = scene
    direction = np.array([math.cos(view.yaw),math.sin(view.yaw)])
    right = np.array([-direction[1],direction[0]])
    camera = view.xy - CAM_BACK*direction
    fx,fy,cx,cy = node.camera_k[0,0],node.camera_k[1,1],node.camera_k[0,2],node.camera_k[1,2]
    result = set()
    for j,(point,normal) in enumerate(faces):
        offset = point-camera
        distance = np.linalg.norm(offset)
        depth = offset@direction
        if depth <= .20:
            continue
        cosine = -offset@np.array([math.cos(normal),math.sin(normal)])/distance
        if cosine < .55 or fx*.05*cosine/distance < 22.:
            continue
        # Keep the whole print and six pixels of image border on all sides.
        if abs(offset@right)*fx/depth + .025*fx/depth > cx-6:
            continue
        top = cy-(.20+.025-CAM_Z)*fy/depth
        bottom = cy-(.20-.025-CAM_Z)*fy/depth
        if top < 6 or bottom > node.camera_height_px-6:
            continue
        samples = np.linspace(camera,point,1+math.ceil(distance/(res*.25)))
        cells = np.array([world_to_cell(p,res,origin) for p in samples])
        rr,cc = cells.T
        if np.any((rr<0)|(cc<0)|(rr>=grid.shape[0])|(cc>=grid.shape[1])):
            continue
        values = grid[rr,cc]
        if np.all(((values>=0)&(values<65)) | np.all(cells==cells[-1],axis=1)):
            result.add(j)
    return result


def observe_mock_depth(route, node, scene, view):
    """First hits of camera rays after ideal arrival; supply two height bands on mock faces."""
    grid,res,origin = scene
    camera = view.xy-CAM_BACK*np.array([math.cos(view.yaw),math.sin(view.yaw)])
    half = math.atan2(node.camera_k[0,2]-6,node.camera_k[0,0])*.9
    rays = VisibilityPlanner(max_range=2.)
    rays.angles = view.yaw+np.linspace(-half,half,61)
    _,hits = rays.surfaces(grid,res,origin,camera)
    if len(hits):
        points = np.vstack([np.column_stack((hits,np.full(len(hits),z))) for z in (.48,.77)])
        route.observe(points,camera,view.yaw,half)
        node.visibility.observe_points(points)


def mock_schedule(cls, start, horizon=180.):
    node,route,scene = planner_node(),cls(),room()
    faces = rectangle_faces(39,42,49,55,*scene[1:])+rectangle_faces(60,118,76,132,*scene[1:])
    wall_samples = []
    h,w = scene[0].shape
    for col in range(14,w-4,20):
        for row,normal in [(3,math.pi/2),(h-4,-math.pi/2)]:
            wall_samples.append((cells_to_world(row,col,*scene[1:])[0],normal))
    for row in range(14,h-4,20):
        for col,normal in [(3,0.),(w-4,math.pi)]:
            wall_samples.append((cells_to_world(row,col,*scene[1:])[0],normal))
    xy,yaw,now = np.array(start),0.,0.
    node.now = lambda: now
    read = set()
    walls = set()
    goals = 0
    while now < horizon:
        if not route.due(now,horizon-now,1,False):
            now += 1.
            continue
        views = route.rank(node,*scene,xy,yaw,horizon-now)
        if not views:
            now += 2.
            continue
        v = views[0]
        route.dispatch(v,now)
        xy,yaw,now = np.array(v.xy),v.yaw,now+v.seconds
        read.update(readable_faces(node,scene,v,faces))
        walls.update(readable_faces(node,scene,v,wall_samples))
        observe_mock_depth(route,node,scene,v)
        goals += 1
    return len(read),len(walls),goals


class StructureTests(unittest.TestCase):
    def test_support_and_independent_sides(self):
        grid = np.zeros((90,110), np.int8)
        grid[30:45,20:35] = 100
        grid[30:45,36:51] = 100  # a single free column still separates the two objects
        grid[31:44,21:34] = -1   # hollow scan outline
        grid[60,10:40] = 100     # a line without a corner
        grid[5:80,90:94] = 100   # a long flat wall
        sides = compact_sides(grid,.05,(0.,0.,0.))
        self.assertEqual(len(sides),8)
        for side in sides:
            r,c = world_to_cell(side.target,.05,(0.,0.,0.))
            self.assertEqual(grid[r,c],100)
            self.assertIn(c,range(20,51))
            self.assertIn(r,range(30,45))

    def test_partial_corner_uses_observed_free_side_only(self):
        g = np.full((80,80),-1,np.int8)
        g[:31,10:60] = 0
        g[20:60,:31] = 0
        g[31,31:47] = 100
        g[31:45,31] = 100
        faces = compact_sides(g,.05,(0.,0.,0.))
        self.assertEqual(len(faces),2)
        self.assertEqual({round(math.degrees(f.normal))%360 for f in faces},{180,270})

    def test_diagonal_touch_does_not_group_objects(self):
        grid = np.zeros((65,65),np.int8)
        grid[8:20,8:20] = grid[20:32,20:32] = 100
        faces = compact_sides(grid,.05,(0.,0.,0.))
        self.assertEqual(len(faces),8)
        self.assertTrue(all(f.length <= .61 for f in faces))

    def test_single_spurious_bridge_does_not_create_a_planar_face(self):
        grid = np.zeros((64,96),np.int8)
        grid[20:32,15:27] = grid[20:32,36:48] = 100
        grid[25,27:36] = 100
        self.assertEqual(compact_sides(grid,.05,(0.,0.,0.)),[])

    def test_rotated_component_and_rotated_map(self):
        g = np.zeros((100,100),np.int8)
        corners = cv2.boxPoints(((50.,50.),(19.,11.),32.)).round().astype(np.int32)
        cv2.fillConvexPoly(g,corners,100)
        origin = (-3.,2.,.7)
        sides = compact_sides(g,.05,origin)
        self.assertEqual(len(sides),4)
        for s in sides:
            self.assertEqual(g[world_to_cell(s.target,.05,origin)],100)
            self.assertLess(abs(math.sin(2*(s.normal-origin[2]-math.radians(32)))),.18)

    def test_no_raised_only_support_and_mask_or_time_bypass(self):
        node,route,scene = planner_node(),StructureSurvey(),room()
        grid,res,origin = scene
        robot = np.array([3.4,2.4])
        node.raised = type("Overlay", (), {"augment":lambda self,*a,**kw:grid})()
        raw = np.zeros_like(grid)
        self.assertEqual(route.rank(node,raw,res,origin,robot,0.,160.),[])
        node.raised = None
        node._goal_mask = lambda pts,*a,**kw: np.zeros(len(pts),bool)
        self.assertEqual(route.rank(node,*scene,robot,0.,160.),[])
        self.assertEqual(route.rank(planner_node(),*scene,robot,0.,6.),[])

    def test_unreachable_side_alternative_and_wide_fallback(self):
        node,route,scene = planner_node(),StructureSurvey(),room()
        grid,res,origin = scene
        robot = np.array([3.4,2.4])
        node._goal_mask = lambda pts,*a,**kw: pts[:,1] >= 1.9
        views = route.rank(node,*scene,robot,0.,180.)
        self.assertEqual(route.stats["survey_mode"],"compact")
        self.assertTrue(all(v.xy[1]>=1.9 for v in views))
        self.assertGreaterEqual(len({(v.target, v.normal) for v in views}),2)
        v = views[0]
        self.assertFalse(route.seen)
        route.dispatch(v,190.)
        self.assertFalse(route.seen)
        self.assertNotEqual(route.rank(node,*scene,robot,0.,180.)[0].target,v.target)
        route.round = 3
        wide = route.rank(node,*scene,robot,0.,180.)
        self.assertTrue(wide)
        self.assertEqual(route.stats["survey_mode"],"wide")
        grid[39:50,42:56] = grid[60:77,118:133] = 0
        fresh = StructureSurvey()
        self.assertTrue(fresh.rank(node,*scene,robot,0.,180.))
        self.assertEqual(fresh.stats["survey_mode"],"wide")

    def test_seen_faces_retire_to_lidar_supported_wide_views(self):
        node,route,scene = planner_node(),StructureSurvey(),room()
        grid,res,origin = scene
        overlay = grid.copy()
        overlay[65:70,62:78] = 100
        node.raised = type("Overlay",(),{"augment":lambda self,*a,**kw:overlay})()
        for side in compact_sides(*scene):
            t = np.array(side.target)
            camera = t + .55*np.array([math.cos(side.normal),math.sin(side.normal)])
            points = np.array([[*t,.20],[*t,.77]])
            route.observe(points,camera,wrap(side.normal+math.pi),.45)
        views = route.rank(node,*scene,np.array([3.4,2.4]),0.,180.)
        self.assertTrue(views)
        self.assertEqual(route.stats["survey_mode"],"wide_fallback")
        self.assertGreater(route.stats["compact_reject"]["camera_seen"],0)
        self.assertTrue(all(grid[world_to_cell(v.target,res,origin)]>=65 for v in views))

    def test_physical_slam_snapshot(self):
        route = StructureSurvey()
        scene = recorded_map()
        views = route.rank(planner_node(),*scene,np.zeros(2),0.,180.)
        self.assertTrue(views)
        self.assertTrue(all(scene[0][world_to_cell(v.target,*scene[1:])]>=65 for v in views))

    def test_mock_readable_faces_under_equal_time(self):
        for start in [(3.4,2.4),(1.4,1.4),(6.0,4.7)]:
            wide,compact = [mock_schedule(cls,start) for cls in (InterleavedRoute,StructureSurvey)]
            print("mock", start, "(readable compact sides, wall samples, goals): wide",wide,"survey",compact)
            self.assertGreater(compact[0],wide[0])

    def test_recorded_map_paired_views(self):
        # An independently read outline in the saved R720 occupancy image:
        # rows 60..74 and columns 337..355 enclose unknown cells. No world file,
        # marker metadata, IDs, poses from SIL truth, or obstacle labels are used.
        root = Path(__file__).resolve().parents[4]
        p = root/"outputs/field_review_20261122/e4/raw/runs/R720/bx_nochair_01/current"
        if not (p/"map.yaml").is_file():
            self.skipTest("optional archived E4 occupancy snapshot not installed")
        m = yaml.safe_load((p/"map.yaml").read_text())
        pix = cv2.imread(str(p/m["image"]),cv2.IMREAD_GRAYSCALE)[::-1]
        scene = (np.select([pix==0,pix==254],[100,0],default=-1).astype(np.int8),
                 m["resolution"], tuple(m["origin"]))
        faces = rectangle_faces(60,337,74,355,*scene[1:])
        self.assertTrue(all(scene[0][world_to_cell(pt,*scene[1:])]>=65 for pt,_ in faces))
        trail = np.array(json.loads((p/"trail.json").read_text()))
        metrics = json.loads((p/"perception_metrics.json").read_text())
        self.assertEqual((metrics["rgb_width"],metrics["rgb_height"]),(1280,720))
        with np.load(p/"visibility_memory.npz") as memory:
            seen,size = set(map(tuple,memory["seen_xy"])),float(memory["cell_size"])
        score = []
        for cls in (InterleavedRoute,StructureSurvey):
            node = planner_node()
            node.camera_k[:2] *= 2
            node.camera_height_px = 720
            node.travel_speed,node.max_w = .30,.70
            node.visibility.cell_size,node.visibility.seen = size,seen.copy()
            read = set()
            counts = Counter()
            # Sample the saved SLAM breadcrumb trail uniformly, including poses
            # far from the outline. Match pose, yaw, ordinary budgets and memory.
            for i in range(0,len(trail)-1,10):
                delta = trail[i+1]-trail[i]
                yaw = math.atan2(delta[1],delta[0])
                route = cls()
                # Include the one-in-three ordinary survey opportunity. These
                # independent starts carry no invented directional depth history.
                route.round = i//10+1
                views = route.rank(node,*scene,trail[i],yaw,180.)
                counts["starts"] += 1
                if views:
                    hits = readable_faces(node,scene,views[0],faces)
                    counts["goals"] += 1
                    counts["readable"] += bool(hits)
                    read.update(hits)
            score.append((len(read),counts["readable"]))
            print("recorded", cls.__name__, dict(counts), "distinct outline sides",len(read))
        self.assertGreaterEqual(score[1][0],score[0][0])
        self.assertGreater(score[1][1],score[0][1])


if __name__=="__main__":
    unittest.main()
