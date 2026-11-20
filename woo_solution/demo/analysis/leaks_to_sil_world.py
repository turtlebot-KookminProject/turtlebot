#!/usr/bin/env python3
"""Locate the real LiDAR leaks (mirror/glass) of the 11-16 runs in SIL world coordinates.

Chain: run map --(prior_room registration)--> studio_final --(11-06 bottom-anchored
registration)--> simulation map --(Isaac start pose)--> world.json.
Step 3 is checked here: world.json walls at LiDAR height must land on the
simulation map's occupied cells.
"""

import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
DEMO = HERE.parent
ROBOT = DEMO.parent
F = ROBOT / "evidence/studio_lap_20261106/final"
sys.path.insert(0, str(DEMO))
from prior_room import PriorRoom, cells_to_points, load_map  # noqa: E402

world = json.loads((DEMO / "sil/world.json").read_text())
sx, sy, syaw = world["start"]


def world_to_sim(p):
    c, s = math.cos(-syaw), math.sin(-syaw)
    d = np.asarray(p, float) - [sx, sy]
    return d @ np.array([[c, s], [-s, c]])


def sim_to_world(q):
    c, s = math.cos(syaw), math.sin(syaw)
    return np.asarray(q, float) @ np.array([[c, s], [-s, c]]) + [sx, sy]


# --- check step 3 -----------------------------------------------------------
sim, sres, sorg = load_map(F / "comparison_inputs/simulation_map_unknown_preserved.yaml")
occ_sim = sim <= 10
dist_sim = cv2.distanceTransform((~occ_sim).astype(np.uint8), cv2.DIST_L2, 5) * sres
pts = []
for g in world["geometry"]:
    lo = np.array(g["center"]) - np.array(g["size"]) / 2
    hi = np.array(g["center"]) + np.array(g["size"]) / 2
    if not g.get("collision", True) or lo[2] > 0.19 or hi[2] < 0.19:
        continue
    xs = np.arange(lo[0], hi[0] + 1e-6, 0.05)
    ys = np.arange(lo[1], hi[1] + 1e-6, 0.05)
    pts += [(x, lo[1]) for x in xs] + [(x, hi[1]) for x in xs] + [(lo[0], y) for y in ys] + [(hi[0], y) for y in ys]
q = world_to_sim(np.array(pts))
h = sim.shape[0]
c = np.floor((q[:, 0] - sorg[0]) / sres).astype(int)
r = h - 1 - np.floor((q[:, 1] - sorg[1]) / sres).astype(int)
ok = (c >= 0) & (c < sim.shape[1]) & (r >= 0) & (r < h)
d = dist_sim[r[ok], c[ok]]
print(f"world LiDAR-height outlines -> sim map: {ok.mean():.2%} inside, median distance to occupied {np.median(d):.3f} m, "
      f"{np.mean(d < 0.15):.1%} within 0.15 m")

# --- leaks per run ------------------------------------------------------------
reg_b = json.loads((F / "registration_bottom_anchored.json").read_text())
tx, ty, yaw = reg_b["transform_xy_yaw_deg"]
cb, sb = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
R_ss, t_ss = np.array([[cb, -sb], [sb, cb]]), np.array([tx, ty])
room = PriorRoom(DEMO / "prior")
out = {}
for run in sorted((DEMO / "wireless").glob("evidence_20261116_run*")):
    img, res, org = load_map(run / "map.yaml")
    reg = room.register(cells_to_points(img <= 10, res, org))
    free = cells_to_points(img >= 250, res, org)
    inside = room.allowed(free, reg)
    leak = free[~inside]
    # leak cells in world coordinates
    st = leak @ np.asarray(reg["R"]).T + np.asarray(reg["t"])
    w = sim_to_world(st @ R_ss.T + t_ss)
    out[run.name.split("_")[-1]] = w
    print(f"{run.name.split('_')[-1]}: leak {len(leak) * res * res:.1f} m^2; world bbox x[{w[:, 0].min():.1f},{w[:, 0].max():.1f}] "
          f"y[{w[:, 1].min():.1f},{w[:, 1].max():.1f}]")

# where do leaks cross the room boundary? sample room boundary (world) and count nearby leak cells
allw = np.vstack(list(out.values()))
b = world["floor"]["bounds"]
print("world floor bounds", b)
for name, sel in (("west x<0.6", allw[:, 0] < 0.6), ("east x>19.8", allw[:, 0] > 19.8),
                  ("south y<-0.5", allw[:, 1] < -0.5), ("north y>11.2", allw[:, 1] > 11.2)):
    s = allw[sel]
    if len(s):
        print(f"  beyond {name}: {len(s) * 0.0025:.1f} m^2, spans x[{s[:, 0].min():.1f},{s[:, 0].max():.1f}] "
              f"y[{s[:, 1].min():.1f},{s[:, 1].max():.1f}]")
np.save(HERE / "leak_cells_world.npy", allw)
# picture: world plan + leak cells
sc = 25
W, Hh = int((b[2] - b[0] + 16) * sc), int((b[3] - b[1] + 16) * sc)
vis = np.full((Hh, W, 3), 255, np.uint8)
P = lambda x, y: (int((x - b[0] + 8) * sc), int(Hh - (y - b[1] + 8) * sc))  # noqa: E731
for g in world["geometry"]:
    lo = np.array(g["center"]) - np.array(g["size"]) / 2
    hi = np.array(g["center"]) + np.array(g["size"]) / 2
    if lo[2] > 0.19 or hi[2] < 0.19:
        continue
    col = (90, 90, 90) if g.get("collision", True) else (200, 200, 200)
    if "glass" in g["name"] or "window" in g["name"]:
        col = (220, 160, 0)
    cv2.rectangle(vis, P(lo[0], hi[1]), P(hi[0], lo[1]), col, -1)
for name, w in out.items():
    for x, y in w[:: max(1, len(w) // 4000)]:
        cv2.circle(vis, P(x, y), 1, (0, 0, 230), -1)
for x in range(int(b[0]) - 6, int(b[2]) + 7, 2):
    cv2.putText(vis, str(x), P(x, b[1] - 7.5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
for y in range(int(b[1]) - 6, int(b[3]) + 7, 2):
    cv2.putText(vis, str(y), P(b[0] - 7.8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
cv2.drawMarker(vis, P(sx, sy), (255, 0, 255), cv2.MARKER_STAR, 20, 2)
cv2.imwrite(str(HERE / "leaks_in_sil_world.png"), vis)
print(HERE / "leaks_in_sil_world.png")
