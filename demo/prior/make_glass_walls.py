#!/usr/bin/env python3
"""Mark the studio walls the LiDAR sees through (glass, mirror) for the development-only guard.

Input: the field runs' SLAM maps (../wireless/evidence_20261116_run*/map.yaml).
Each map is registered to studio_final (prior_room.PriorRoom.register); its free
cells outside the floor-plan room are phantom space. Room-boundary pixels next
to large, deep phantom regions are glass/mirror walls (prior_room.leak_walls).
The walls are split by where they lie in the floor plan (studio -> floor-plan
simulation map -> SIL world, the chain of analysis/leaks_to_sil_world.py):
west x < 1.5 m = mirror, south y < 1.0 m = glass, east x > 17.5 m = raised
lockers (the LiDAR passes under them). At the demo people stand in front of the
mirror and the glass only, so the development guard emulates exactly those.
Output next to this file:
  studio_glass_walls.pgm/.yaml   same grid as studio_room_allowed; 255 = mirror/glass wall
  studio_locker_walls.pgm/.yaml  255 = raised-locker front (scope glass_lockers only)
  glass_walls_check.png          studio map, room outline (green), walls (red), phantom cells (orange)
  prior_meta.json                "glass_walls" section added
"""

import json
import sys
from pathlib import Path

import math

import cv2
import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
DEMO = HERE.parent
sys.path.insert(0, str(DEMO))
from prior_room import PriorRoom, cells_to_points, glass_allowed, leak_walls, load_map, room_boundary  # noqa: E402


def classify(mask, res, org):
    """0 = other, 1 = mirror (west), 2 = glass (south), 3 = raised lockers (east), per pixel."""
    world = json.loads((DEMO / "sil/world.json").read_text())
    sx, sy, syaw = world["start"]
    reg = json.loads((DEMO.parent / "evidence/studio_lap_20261106/final/registration_bottom_anchored.json").read_text())
    tx, ty, yaw = reg["transform_xy_yaw_deg"]
    cb, sb = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    rows, cols = np.nonzero(mask)
    p = cells_to_points(mask, res, org)
    q = p @ np.array([[cb, -sb], [sb, cb]]).T + np.array([tx, ty])          # studio -> floor-plan sim map
    c, s = math.cos(syaw), math.sin(syaw)
    w = q @ np.array([[c, s], [-s, c]]) + np.array([sx, sy])                # sim map -> SIL world
    k = np.zeros(len(w), np.uint8)
    k[w[:, 1] < 1.0] = 2
    k[w[:, 0] < 1.5] = 1
    k[w[:, 0] > 17.5] = 3
    out = np.zeros(mask.shape, np.uint8)
    out[rows, cols] = k
    return out


def main():
    pr = PriorRoom(HERE)
    room = pr.room_img
    res, org = pr.a_res, pr.a_origin
    h, w = room.shape
    leak = np.zeros_like(room)
    runs = []
    for run in sorted((DEMO / "wireless").glob("evidence_20261116_run*")):
        img, r, o = load_map(run / "map.yaml")
        reg = pr.register(cells_to_points(img <= 10, r, o))
        ok = PriorRoom.good(reg)
        runs.append(dict(run=run.name, good=ok, inlier=round(reg.get("inlier", 0), 3),
                         median_m=round(reg.get("median_m", 9), 3)))
        if not ok:
            continue
        free = cells_to_points(img >= 250, r, o) @ np.asarray(reg["R"]).T + np.asarray(reg["t"])
        c = np.floor((free[:, 0] - org[0]) / res).astype(int)
        rr = h - 1 - np.floor((free[:, 1] - org[1]) / res).astype(int)
        k = (c >= 0) & (c < w) & (rr >= 0) & (rr < h)
        leak[rr[k], c[k]] = True
    leak &= ~room
    walls_all = leak_walls(room, leak, res)
    kind = classify(walls_all, res, org)
    walls = walls_all & ((kind == 1) | (kind == 2))
    lockers = walls_all & (kind == 3)
    for name, img in (("studio_glass_walls", walls), ("studio_locker_walls", lockers)):
        cv2.imwrite(str(HERE / f"{name}.pgm"), (img * 255).astype(np.uint8))
        (HERE / f"{name}.yaml").write_text(yaml.safe_dump(dict(
            image=f"{name}.pgm", mode="raw", resolution=res, origin=list(org) + [0.0], negate=0,
            occupied_thresh=0.65, free_thresh=0.196), sort_keys=False))
    allowed = glass_allowed(room, walls, res, 0.45)
    b = room_boundary(room)
    occ, _, _ = load_map(HERE / "studio_final.yaml")
    vis = cv2.cvtColor(np.where(occ <= 10, 60, np.where(occ >= 250, 255, 200)).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    vis[~allowed] = (vis[~allowed] * 0.75 + np.array([40, 40, 160]) * 0.25).astype(np.uint8)
    vis[leak] = (0, 150, 255)
    vis[b] = (0, 170, 0)
    vis[cv2.dilate(walls.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0] = (0, 0, 230)
    vis[cv2.dilate(lockers.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0] = (230, 0, 230)
    cv2.imwrite(str(HERE / "glass_walls_check.png"), cv2.resize(vis, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST))
    meta_p = HERE / "prior_meta.json"
    meta = json.loads(meta_p.read_text())
    meta["glass_walls"] = dict(
        runs=runs, phantom_outside_room_m2=round(float(leak.sum()) * res * res, 1),
        wall_m=round(float(walls.sum()) * res, 1), boundary_m=round(float(b.sum()) * res, 1),
        mirror_m=round(float((walls_all & (kind == 1)).sum()) * res, 1),
        glass_m=round(float((walls_all & (kind == 2)).sum()) * res, 1),
        locker_m=round(float(lockers.sum()) * res, 1),
        unclassified_m=round(float((walls_all & (kind == 0)).sum()) * res, 1),
        forbidden_outside_room_m2=round(float((~allowed & ~room).sum()) * res * res, 1),
        forbidden_inside_room_m2_margin_0_45=round(float((~allowed & room).sum()) * res * res, 1),
        rule="development only (people wall at mirror and glass at the demo); the final demo runs with no prior")
    # studio_room_allowed = floor plan dilated 15 cm (make_prior_room.py) -> + 0.15 m: people stand 15 cm in front
    meta["people_wall_inset_m"] = 0.30
    meta_p.write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta["glass_walls"], indent=1))


if __name__ == "__main__":
    main()
