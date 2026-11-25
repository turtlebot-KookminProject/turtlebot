#!/usr/bin/env python3
"""Unit tests for raised_surfaces.RaisedLayer and its effect on v13's camera planner."""

import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "outputs/tb4_isaac_exploration/src/osp_tb4"))
from raised_surfaces import RaisedLayer  # noqa: E402

ok = []

# Desk end face: x = 5.0, y 2.0..3.0, z 0.5..0.8 (points on the face as the depth camera sees it).
ys, zs = np.meshgrid(np.arange(2.0, 3.0, 0.03), np.arange(0.5, 0.8, 0.05))
face = np.c_[np.full(ys.size, 5.0), ys.ravel(), zs.ravel()]
floor = np.c_[np.random.default_rng(0).uniform(1, 4, (200, 2)), np.zeros(200)]
lidar_height = np.c_[np.full(20, 6.0), np.linspace(1, 3, 20), np.full(20, 0.19)]
L = RaisedLayer()
L.add(np.r_[face, floor, lidar_height], camera_xy=(2.0, 2.5))
ok.append(("one frame: nothing confirmed yet", len(L.cells) == 0))
L.add(np.r_[face, floor, lidar_height], camera_xy=(2.0, 2.5))
xs = L.world_cells()[:, 0]
ok.append((f"two frames: face cells {len(L.cells)}, all at x 5.0", len(L.cells) >= 15 and np.all(abs(xs - 5.0) < 0.05)))
ok.append(("floor and LiDAR-height points ignored", not any(abs(x - 6.0) < 0.1 for x in xs)))
far = RaisedLayer()
far.add(face, camera_xy=(-1.0, 2.5))
far.add(face, camera_xy=(-1.0, 2.5))
ok.append(("points beyond max_range (6 m) ignored", len(far.cells) == 0))

# Grid 8 x 6 m, 5 cm, origin (0, 0, 0), all free; one LiDAR-occupied cell.
res = 0.05
grid = np.zeros((120, 160), np.int16)
grid[10, 10] = 100
aug = L.augment(grid, res, [0.0, 0.0, 0.0], key=1)
r, c = int(2.5 / res), int(5.0 / res)
ok.append(("augmented grid marks the face occupied", aug[r, c] == 100 and grid[r, c] == 0))
ok.append(("original grid untouched", int((grid == 100).sum()) == 1))
ok.append(("cache returns the same array", L.augment(grid, res, [0.0, 0.0, 0.0], key=1) is aug))
rot = L.augment(grid, res, [8.0, 0.0, math.pi / 2], key=2)       # rotated map origin
rr = int(math.floor((-1.0 * (5.0 - 8.0) + 0.0) / res)); cc = int(math.floor((0.0 + 1.0 * 2.5) / res))
ok.append(("rotated origin handled", rot[rr, cc] == 100))

# v13 VisibilityPlanner: from (2, 2.5) facing the desk end, the face is a surface only with the layer.
from osp_tb4.core import VisibilityPlanner  # noqa: E402
vp = VisibilityPlanner(max_range=3.5)
_, s0 = vp.surfaces(grid, res, [0.0, 0.0, 0.0], (2.0, 2.5))
_, s1 = vp.surfaces(aug, res, [0.0, 0.0, 0.0], (2.0, 2.5))
hit = lambda s: int(np.sum(np.abs(s[:, 0] - 4.95) < 0.12)) if len(s) else 0  # noqa: E731
ok.append((f"planner surfaces on the face: without {hit(s0)}, with {hit(s1)}", hit(s0) == 0 and hit(s1) >= 3))

ok.append(("viewpoint next to the face is 'near'", L.near((5.1, 2.5))))
ok.append(("viewpoint 1.5 m away is not", not L.near((3.5, 2.5))))

for name, c in ok:
    print(("PASS " if c else "FAIL ") + name)
print(f"{sum(c for _, c in ok)}/{len(ok)} passed")
sys.exit(0 if all(c for _, c in ok) else 1)
