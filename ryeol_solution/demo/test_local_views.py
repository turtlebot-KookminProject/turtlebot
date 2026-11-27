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

from local_views import camera_view_goals, coverage_view_goals, local_camera_views  # noqa: E402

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

print(f"{sum(ok)}/{len(ok)} passed")
sys.exit(0 if all(ok) else 1)
