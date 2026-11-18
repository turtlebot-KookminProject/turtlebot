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
