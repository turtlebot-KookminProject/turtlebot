#!/usr/bin/env python3
"""local_views.camera_view_goals / coverage_view_goals: identical to v13 without a filter, and the
eligibility filter is applied before the top-k cut (field 2026-11-17: zone filter after the cut)."""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[1] / "outputs/tb4_isaac_exploration/src/osp_tb4"
if SRC.exists():
    sys.path.insert(0, str(SRC))
from osp_tb4.core import VisibilityPlanner, coverage_goals  # noqa: E402

from local_views import camera_view_goals, coverage_view_goals, dedup_scored_views, local_camera_views  # noqa: E402
from tsp_planner import deduplicate_candidates, segment_clear_of_obstacles  # noqa: E402

ok = []


def check(name, cond):
    ok.append(bool(cond))
    print(("PASS " if cond else "FAIL ") + name)


RES = 0.05
grid = np.zeros((160, 240), np.int16)          # 12 x 8 m room, origin (0, 0)
grid[:2, :] = grid[-2:, :] = 100
grid[:, :2] = grid[:, -2:] = 100
grid[60:100, 118:122] = 100                    # a pillar in the middle
origin = [0.0, 0.0, 0.0]
robot = np.array([2.0, 2.0])
vp = VisibilityPlanner(max_range=3.0)
vp.observe_points(np.array([[x, 0.05, 0.4] for x in np.arange(0.2, 4.0, 0.1)]))

ref = vp.goals(grid, RES, origin, robot, attempted=[])
new = camera_view_goals(vp, grid, RES, origin, robot, attempted=[])
check(f"viewpoints, no filter: same {len(ref)} goals as v13", len(ref) == len(new) and all(np.allclose(a, b) for a, b in zip(ref, new)))
obs = [robot]
ref = coverage_goals(grid, RES, origin, robot, obs, [])
new = coverage_view_goals(grid, RES, origin, robot, obs, [])
check(f"coverage, no filter: same {len(ref)} goals as v13", len(ref) == len(new) and all(np.allclose(a, b) for a, b in zip(ref, new)))

# eligible only right of x = 8 m: v13's top 5 are all left of it
top = vp.goals(grid, RES, origin, robot, attempted=[])
right = lambda pts: np.asarray(pts)[:, 0] > 8.0  # noqa: E731
check(f"v13 top-5 all outside the eligible region ({[round(float(p[0]), 1) for p in top]})", not any(right([p])[0] for p in top))
new = camera_view_goals(vp, grid, RES, origin, robot, attempted=[], eligible=right)
check(f"viewpoints filtered first: {len(new)} eligible goals returned", len(new) > 0 and all(right([p])[0] for p in new))
new = coverage_view_goals(grid, RES, origin, robot, obs, [], eligible=right)
check(f"coverage filtered first: {len(new)} eligible goals returned", len(new) > 0 and all(right([p])[0] for p in new))
views = local_camera_views(vp, grid, RES, origin, robot, max_path=4.0, eligible=lambda pts: np.asarray(pts)[:, 1] > 4.0)
check(f"local views filtered first: {len(views)} returned, all y > 4", all(v[1][1] > 4.0 for v in views))
none = camera_view_goals(vp, grid, RES, origin, robot, eligible=lambda pts: np.zeros(len(pts), bool))
check("nothing eligible -> empty list", none == [])

# Wave 13 LOS-aware spatial NMS checks
los_grid = np.zeros((160, 240), np.int16)
los_grid[60:100, 118:122] = 50  # occ_threshold >= 50 wall at x in [5.9, 6.1), y in [3.0, 5.0)
sub_grid = np.zeros((160, 240), np.int16)
sub_grid[60:100, 118:122] = 49
check("segment_clear_of_obstacles(None) returns True", segment_clear_of_obstacles(None, RES, origin, (5.25, 4.0), (6.75, 4.0)))
check("segment_clear_of_obstacles free path returns True", segment_clear_of_obstacles(los_grid, RES, origin, (2.0, 2.0), (4.0, 2.0)))
check("segment_clear_of_obstacles blocks >= 50 cell", not segment_clear_of_obstacles(los_grid, RES, origin, (5.25, 4.0), (6.75, 4.0)))
check("segment_clear_of_obstacles allows 49 (<50) cell", segment_clear_of_obstacles(sub_grid, RES, origin, (5.25, 4.0), (6.75, 4.0)))

v_opp_a = (10.0, np.array([5.25, 4.0]), 2.0, 12)
v_opp_b = (9.5, np.array([6.75, 4.0]), 3.0, 11)   # 1.50m across wall
v_free_b = (9.0, np.array([3.75, 4.0]), 2.5, 10)  # 1.50m in free space from v_opp_a
v_close_a = (8.5, np.array([5.75, 4.0]), 2.2, 9)
v_close_b = (8.0, np.array([6.25, 4.0]), 2.4, 8)  # 0.50m < 0.65m across wall

check("dedup_scored_views(grid=None) suppresses 1.50m < 2.2m", len(dedup_scored_views([v_opp_a, v_opp_b], 2.2)) == 1)
los_kept = dedup_scored_views([v_opp_a, v_opp_b, v_free_b], 2.2, grid=los_grid, resolution=RES, origin=origin)
check("dedup_scored_views(LOS) suppresses free <2.2m & keeps 1.50m opposite-box", len(los_kept) == 2 and np.isclose(los_kept[1][1][0], 6.75))
check("dedup_scored_views(LOS) suppresses <0.65m across wall", len(dedup_scored_views([v_close_a, v_close_b], 2.2, grid=los_grid, resolution=RES, origin=origin)) == 1)

cands_opp = [
    dict(xy=np.array([5.25, 4.0]), kind="coverage"),
    dict(xy=np.array([6.75, 4.0]), kind="coverage"),
    dict(xy=np.array([3.75, 4.0]), kind="coverage"),
]
check("deduplicate_candidates(grid=None) suppresses 1.50m < 2.2m", len(deduplicate_candidates(cands_opp[:2], min_sep=2.2, max_k=14)) == 1)
cands_kept = deduplicate_candidates(cands_opp, min_sep=2.2, max_k=14, grid=los_grid, resolution=RES, origin=origin)
check("deduplicate_candidates(LOS) keeps opposite-box 1.50m & drops free 1.50m", len(cands_kept) == 2 and np.isclose(cands_kept[1]["xy"][0], 6.75))
check("deduplicate_candidates(LOS) suppresses <0.65m across wall", len(deduplicate_candidates([dict(xy=np.array([5.75, 4.0]), kind="coverage"), dict(xy=np.array([6.25, 4.0]), kind="coverage")], min_sep=2.2, max_k=14, grid=los_grid, resolution=RES, origin=origin)) == 1)

print(f"{sum(ok)}/{len(ok)} passed")
sys.exit(0 if all(ok) else 1)
