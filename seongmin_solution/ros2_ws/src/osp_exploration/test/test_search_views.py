import math
import numpy as np
from osp_exploration.search_views import visible_surfaces,search_view_goals
from osp_exploration.core import inspection_goals


def room():
    g=np.zeros((60,80),np.int16);g[[0,-1],:]=100;g[:,[0,-1]]=100
    return g


def test_wall_occludes_more_distant_surfaces():
    g=room();g[:,40]=100
    hits=visible_surfaces(g,.1,(0,0,0),(3.,3.,0.))
    assert hits and all(3.9<=x*.15<=4.1 for x,y in hits)


def test_unknown_occludes_surfaces_instead_of_counting_hidden_targets():
    g=room();g[:,35]=-1;g[:,40]=100
    assert not visible_surfaces(g,.1,(0,0,0),(3.,3.,0.))


def test_new_view_gain_drops_after_view_is_observed():
    g=room();options=search_view_goals(g,.1,(0,0,0),(3.,3.),set())
    assert options and options[0]['gain']>=2
    best=options[0];seen=visible_surfaces(g,.1,(0,0,0),(best['x'],best['y'],best['yaw']))
    again=search_view_goals(g,.1,(0,0,0),(3.,3.),seen,completed=[(best['x'],best['y'],best['yaw'])])
    same=[p for p in again if p['x']==best['x'] and p['y']==best['y'] and p['yaw']==best['yaw']]
    assert not same


def test_search_travel_cost_accounts_for_wall_detour():
    g=room();g[:48,40]=100
    views=inspection_goals(g,.1,(0,0,0),(3.,2.),radius=.32)
    far_side=[p for p in views if p['x']>4.5 and p['y']<2.5]
    assert far_side
    assert all(p['distance']>math.hypot(p['x']-3.,p['y']-2.)+2. for p in far_side)


def test_failed_view_is_skipped_without_blacklisting_other_camera_directions():
    g=room();options=search_view_goals(g,.1,(0,0,0),(3.,3.),set());p=options[0]
    again=search_view_goals(g,.1,(0,0,0),(3.,3.),set(),blocked=[(p['x'],p['y'],p['yaw'])])
    assert not any(v['x']==p['x'] and v['y']==p['y'] and v['yaw']==p['yaw'] for v in again)
    assert again


def test_unvisited_sector_wins_over_nearby_visited_surface_gain():
    from osp_exploration.search_views import sector_key
    g=np.zeros((80,160),np.int16);g[[0,-1],:]=100;g[:,[0,-1]]=100
    visits={(0,0):1,(0,1):1,(1,0):1,(1,1):1}
    options=search_view_goals(g,.1,(0,0,0),(2.,2.),set(),sector_visits=visits)
    assert options and all(p['sector_visits']==0 for p in options)
    assert sector_key(options[0]['x'],options[0]['y']) not in visits


def test_completed_pose_stays_blocked_even_if_map_gain_reappears():
    from osp_exploration.search_views import completed_view
    g=room();p=search_view_goals(g,.1,(0,0,0),(3.,3.),set())[0]
    completed=[(p['x'],p['y'],p['yaw'])]
    again=search_view_goals(g,.1,(0,0,0),(3.,3.),set(),completed=completed)
    assert again and not any(completed_view((v['x'],v['y'],v['yaw']),completed) for v in again)


def test_first_pass_does_not_skip_unvisited_camera_region_with_seen_lidar_surfaces():
    g=room();all_hits=set()
    for p in inspection_goals(g,.1,(0,0,0),(3.,3.),spacing=1.):
        for yaw in np.arange(8)*math.pi/4:all_hits.update(visible_surfaces(g,.1,(0,0,0),(p['x'],p['y'],yaw)))
    options=search_view_goals(g,.1,(0,0,0),(3.,3.),all_hits,sector_visits={})
    assert options and options[0]['gain']==0 and options[0]['reason']=='coverage_first_pass'


def test_face_memory_keeps_reverse_surface_views_separate():
    g=room();g[:,40]=100
    front=visible_surfaces(g,.1,(0,0,0),(3.,3.,0.),view_range=1.3,face_bins=8)
    back=visible_surfaces(g,.1,(0,0,0),(5.,3.,math.pi),view_range=1.3,face_bins=8)
    assert front and back and {p[:2] for p in front}&{p[:2] for p in back}
    assert not front&back


def test_distant_wall_is_not_marked_readable_for_small_marker_search():
    g=room();g[:,40]=100
    assert visible_surfaces(g,.1,(0,0,0),(2.,3.,0.))
    assert not visible_surfaces(g,.1,(0,0,0),(2.,3.,0.),view_range=1.3,face_bins=8)


def test_local_surface_mode_can_finish_unseen_faces_in_a_visited_sector():
    g=np.zeros((80,160),np.int16);g[[0,-1],:]=100;g[:,[0,-1]]=100
    visits={(0,0):1,(0,1):1}
    opts=search_view_goals(g,.1,(0,0,0),(2.,1.),set(),sector_visits=visits,view_range=1.,face_bins=8,local_surfaces=True,spacing=.5,robot_yaw=0.)
    assert opts and opts[0]['sector_visits']==1
    assert opts[0]['reason']=='surface_coverage' and opts[0]['gain']>=2


def test_search_uses_camera_origin_rather_than_robot_center_for_readable_range():
    g=np.zeros((80,80),np.int16);g[:,60]=100
    base=search_view_goals(g,.1,(0,0,0),(5.,3.5),set(),local_surfaces=True,view_range=.55,spacing=1.)
    assert base
    recessed=search_view_goals(g,.1,(0,0,0),(5.,3.5),set(),local_surfaces=True,view_range=.55,spacing=1.,camera_offset=(-.2,0.))
    assert not recessed


def test_local_surface_mode_leaves_heavily_visited_wall_for_new_region():
    g=np.zeros((80,160),np.int16);g[[0,-1],:]=100;g[:,[0,-1]]=100
    visits={(0,0):5,(0,1):5}
    opts=search_view_goals(g,.1,(0,0,0),(2.,1.),set(),sector_visits=visits,view_range=1.,face_bins=8,local_surfaces=True,spacing=.5,robot_yaw=0.)
    assert opts and opts[0]['sector_visits']==0


def test_coverage_tour_uses_reachable_views_and_shortens_open_route():
    from osp_exploration.core import navigation_mask, world_to_cell
    from osp_exploration.search_views import coverage_route

    grid = np.zeros((55, 75), dtype=np.int16)
    grid[[0, -1], :] = 100
    grid[:, [0, -1]] = 100
    grid[:37, 35] = 100
    origin = (0., 0., 0.)
    start = (1.5, 1.5)
    cell = world_to_cell(*start, origin, .1)
    safe = navigation_mask(grid, .1, cell, .32)
    route, stats = coverage_route(grid, .1, origin, start, set(), safe=safe,
                                  start_cell=cell, view_range=1., spacing=.55,
                                  face_bins=8)
    assert len(route) >= 2
    assert stats['optimized_m'] <= stats['nearest_neighbor_m'] + 1e-6
    assert stats['planned_surface_bins'] == len(set().union(*(p['surface_keys'] for p in route)))
    assert all(safe[world_to_cell(p['x'], p['y'], origin, .1)] for p in route)
    assert all(np.isfinite(p['distance']) for p in route)


def test_transit_camera_predicts_oblique_wall_hits_on_approach():
    from osp_exploration.core import navigation_mask, world_to_cell
    from osp_exploration.search_views import transit_camera_view

    grid = np.zeros((50, 80), dtype=np.int16)
    grid[20, :] = 100
    origin = (0., 0., 0.)
    start = world_to_cell(1., 1.45, origin, .1)
    safe = navigation_mask(grid, .1, start, .32)
    yaw, hits, distance = transit_camera_view(
        grid, .1, origin, safe, start, {'x': 5., 'y': 1.45},
        view_range=1.4, fov=1.25)
    assert abs(yaw) < .01
    assert hits and all(abs(y * .15 - 2.) < .16 for _, y, _ in hits)
    assert abs(distance - 4.) < .01


def test_readability_rejects_grazing_views_without_requiring_normal_alignment():
    from osp_exploration.search_views import SurfaceReadability

    grid = np.zeros((50, 80), dtype=np.int16)
    grid[20:, :] = 100
    model = SurfaceReadability(grid, .05, .037, 440.)
    rays = np.deg2rad([90., 55., 15.])
    accepted = model.readable(np.array([20]*3), np.array([30]*3),
                              rays, np.array([.9, .9, .9]), 0.)
    assert accepted.tolist() == [True, True, False]


def test_batched_tracing_matches_per_frame_tracing_on_rotated_map():
    from osp_exploration.search_views import SurfaceReadability, visible_surface_batch

    grid = np.zeros((40, 50), dtype=np.int16)
    grid[20, :] = 100
    grid[:, 41] = -1
    origin = (-1., -.5, .14)
    poses = [(1., .7, 1.4), (2., .8, .4), (-.8, .3, math.pi)]
    for model in (None, SurfaceReadability(grid, .07, .037, 440.)):
        expected = [visible_surfaces(grid, .07, origin, pose, view_range=1.2,
                                     fov=1.25, face_bins=8, readability=model)
                    for pose in poses]
        assert any(expected)
        assert visible_surface_batch(grid, .07, origin, poses, 1.2, 1.25, 8, model) == expected


def test_cspace_revisit_cost_prefers_alternative_and_keeps_required_passage():
    from osp_exploration.core import TravelHistory, grid_travel_distances, world_to_cell

    origin = (0., 0., 0.)
    safe = np.ones((9, 17), dtype=bool)
    safe[4, 8] = False
    start, goal = (4, 1), (4, 15)
    history = TravelHistory()
    for column in range(2, 16):
        history.update((column+.5)*.1, .35)
    cost = history.multipliers(safe.shape, origin, .1, 3.)
    assert cost[3, 8] > cost[5, 8]
    distances, parent = grid_travel_distances(safe, start, .1,
                                             multipliers=cost, with_predecessors=True)
    index = np.ravel_multi_index(goal, safe.shape)
    path = []
    while index >= 0:
        path.append(np.unravel_index(index, safe.shape))
        index = int(parent[index])
    assert any(row > 4 and col == 8 for row, col in path) and (4, 8) not in path
    safe[:, 8] = False
    safe[3, 8] = True
    assert np.isfinite(grid_travel_distances(safe, start, .1, multipliers=cost)[goal])
