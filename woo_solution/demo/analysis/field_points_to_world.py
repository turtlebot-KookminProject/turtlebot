#!/usr/bin/env python3
"""Real-run poses/points (run map frames) -> SIL world.json coordinates.

Uses the same chain as leaks_to_sil_world.py. Writes analysis/field_points_world.json:
start pose of every run, where each run got stuck, and the one real marker
sighting (ID 42 in run 3).
"""

import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DEMO = HERE.parent
ROBOT = DEMO.parent
F = ROBOT / "evidence/studio_lap_20261106/final"
sys.path.insert(0, str(DEMO))
from prior_room import PriorRoom, cells_to_points, load_map  # noqa: E402

world = json.loads((DEMO / "sil/world.json").read_text())
sx, sy, syaw = world["start"]
reg_b = json.loads((F / "registration_bottom_anchored.json").read_text())
tx, ty, byaw = reg_b["transform_xy_yaw_deg"]
byaw = math.radians(byaw)


def rot(a):
    return np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])


def chain(reg):
    """Return f(x, y, yaw) run-map -> world."""
    R1, t1 = np.asarray(reg["R"]), np.asarray(reg["t"])
    a1 = math.atan2(R1[1, 0], R1[0, 0])

    def f(x, y, yaw=0.0):
        p = R1 @ [x, y] + t1                      # studio_final
        p = rot(byaw) @ p + [tx, ty]               # simulation map
        p = rot(syaw) @ p + [sx, sy]               # world
        return [round(float(p[0]), 3), round(float(p[1]), 3), round(math.remainder(yaw + a1 + byaw + syaw, 2 * math.pi), 3)]
    return f


room = PriorRoom(DEMO / "prior")
stuck_points = {"run3": [(12.62, 0.46)], "run4": [(2.30, -2.70), (2.64, -2.79)], "run5": [(8.80, -0.64)]}
out = dict(runs={})
for run in sorted((DEMO / "wireless").glob("evidence_20261116_run*")):
    name = run.name.split("_")[-1]
    img, res, org = load_map(run / "map.yaml")
    reg = room.register(cells_to_points(img <= 10, res, org))
    f = chain(reg)
    entry = dict(start=f(0, 0, 0), stuck=[f(x, y) for x, y in stuck_points.get(name, [])],
                 registration=dict(inlier=round(reg["inlier"], 3), median_m=round(reg["median_m"], 3)))
    if name == "run3":
        m = json.loads((run / "mission.json").read_text())["targets"][0]
        entry["marker_42_seen_at"] = f(m["x"], m["y"])
    out["runs"][name] = entry
(HERE / "field_points_world.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
