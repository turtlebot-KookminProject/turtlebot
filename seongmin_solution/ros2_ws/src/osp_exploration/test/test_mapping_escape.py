"""A near-wall start can escape margin inflation without crossing real obstacles."""
import numpy as np
from osp_exploration.core import navigation_mask,navigation_region,frontier_goals


def test_margin_only_pinch_has_short_escape_into_wider_free_space():
    grid=np.zeros((60,80),dtype=np.int16);grid[:6,:20]=100
    safe=navigation_mask(grid,.05,(11,15),.32)
    assert safe[11,15]  # .30m physical clearance, below .32m preferred margin
    assert not safe[5,15]
    assert not safe[6,15]


def test_unknown_does_not_inflate_but_remains_untraversable():
    grid = np.zeros((60, 80), dtype=np.int16)
    grid[:8, :] = -1
    safe, seed = navigation_region(grid, .05, (10, 20), .32)
    assert seed == (10, 20)
    assert not safe[:8].any()


def test_occupied_cells_still_block_a_physically_narrow_start():
    grid = np.zeros((60, 80), dtype=np.int16)
    grid[:8, :] = 100
    safe, seed = navigation_region(grid, .05, (10, 20), .32)
    assert seed is None
    assert not safe[10, 20] and not safe[:8].any()


def test_unknown_footprint_seeds_only_a_nearby_known_free_cell():
    grid = np.zeros((60, 80), dtype=np.int16)
    grid[28:33, 28:33] = -1
    safe, seed = navigation_region(grid, .05, (30, 30), .32)
    assert seed is not None and safe[seed]
    assert grid[seed] == 0
    assert not safe[grid < 0].any()
    grid[24:37, 24:37] = -1
    _, seed = navigation_region(grid, .05, (30, 30), .32)
    assert seed is None


def test_unknown_partition_is_not_crossed_by_frontier_path():
    grid=np.zeros((70,90),dtype=np.int16);grid[:,40:45]=-1
    goals=frontier_goals(grid,.05,(0,0,0),(1.,1.5),radius=.32)
    assert goals and all(g['x']<2. for g in goals)


def test_marker_approach_uses_same_safe_escape_as_exploration():
    from osp_exploration.inspection import marker_view_goal
    grid=np.zeros((80,100),dtype=np.int16);grid[:6,:]=100
    goal=marker_view_goal(grid,.05,(0,0,0),(1.025,.575),
                          {'x':2.,'y':1.5,'normal_x':-1.,'normal_y':0.},radius=.32)
    assert goal is not None and goal['y']>1.


def test_wall_fringe_is_ignored_but_a_real_opening_remains():
    import math
    grid=np.zeros((80,100),np.int16);grid[[0,-1],:]=100;grid[:,[0,-1]]=100
    grid[1,20:24]=-1  # Four-cell wall fringe (.2m).
    grid[1,50:75]=-1  # A substantial unmapped opening (1.25m).
    small=frontier_goals(grid,.05,(0,0,0),(2.,2.),radius=.32,min_cells=4)
    meaningful=frontier_goals(grid,.05,(0,0,0),(2.,2.),radius=.32,min_cells=math.ceil(.6/.05))
    assert len(small)>len(meaningful)
    assert meaningful and all(v['gain']>=12 for v in meaningful)
