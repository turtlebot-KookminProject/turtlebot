#!/usr/bin/env python3
"""Practice zone: a band along one studio wall, for confined exploration tests (development only).

  python3 prior/make_zone.py [--side north] [--depth 3.4]

Writes studio_zone.pgm/.yaml (same grid as studio_room_allowed, 255 = inside) and
zone_meta.json into both priors:
  prior/            real prior (11-06 studio map frame): studio pixel -> floor-plan simulation
                    map (registration_bottom_anchored.json) -> world (the simulation started
                    at world (1.55, 1.8) facing +y, so sim = R(-90 deg) (world - start))
  sil/prior_sil/    SIL prior (world frame)
zone = room mask AND band within `depth` m of the chosen wall's inner face (world.json).
2026-11-17 user test: north band (wall with three columns, lockers at its east end),
3.4 m deep, west wall (mirror) to east wall. Used by `--room-scope zone`.
The transform check prints where the real room mask's edges land in world coordinates;
they must sit ~0.15 m outside the plan's inner wall faces.
"""

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
DEMO = HERE.parent
ROBOT = DEMO.parent
F = ROBOT / "evidence/studio_lap_20261106/final"
SIM_START = (1.55, 1.8)          # world pose of the floor-plan simulation's map origin, yaw +90 deg


def load(yaml_path):
    y = yaml.safe_load(Path(yaml_path).read_text())
    img = cv2.imread(str(Path(yaml_path).parent / y["image"]), cv2.IMREAD_UNCHANGED)
    return img, float(y["resolution"]), y["origin"]


def pixel_points(shape, res, origin):
    h, w = shape
    rr, cc = np.mgrid[0:h, 0:w]
    return np.c_[origin[0] + (cc.ravel() + .5) * res, origin[1] + (h - 1 - rr.ravel() + .5) * res]


def faces(world):
    g = {b["name"]: b for b in world["geometry"]}
    inner = lambda n, ax, sgn: g[n]["center"][ax] + sgn * g[n]["size"][ax] / 2  # noqa: E731
    return dict(north=inner("north_wall", 1, -1), west=inner("west_wall", 0, +1), east=inner("east_wall", 0, -1))


def band(world_xy, side, depth, f):
    if side == "north":
        return world_xy[:, 1] >= f["north"] - depth
    if side == "west":
        return world_xy[:, 0] <= f["west"] + depth
    if side == "east":
        return world_xy[:, 0] >= f["east"] - depth
    raise ValueError(side)


def write(out, zone, res, origin, meta):
    cv2.imwrite(str(out / "studio_zone.pgm"), (zone * 255).astype(np.uint8))
    (out / "studio_zone.yaml").write_text(yaml.safe_dump(dict(
        image="studio_zone.pgm", mode="raw", resolution=res, origin=origin, negate=0,
        occupied_thresh=0.65, free_thresh=0.196), sort_keys=False))
    (out / "zone_meta.json").write_text(json.dumps(meta, indent=1))


def preview(path, occ, room, zone):
    """Grey map, room outline blue, zone filled green (cropped to the room)."""
    img = cv2.cvtColor(np.where(occ < 50, 40, np.where(occ > 250, 255, 200)).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    img[zone] = (0.5 * img[zone] + 0.5 * np.array([90, 200, 90])).astype(np.uint8)
    cs, _ = cv2.findContours(room.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(img, cs, -1, (200, 80, 0), 1)
    cz, _ = cv2.findContours(zone.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(img, cz, -1, (0, 140, 0), 2)
    ys, xs = np.nonzero(room)
    cv2.imwrite(str(path), img[max(ys.min() - 20, 0):ys.max() + 20, max(xs.min() - 20, 0):xs.max() + 20])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--side", default="north", choices=["north", "west", "east"])
    ap.add_argument("--depth", type=float, default=3.4)
    ap.add_argument("--world", default=str(DEMO / "sil/world_field.json"))
    a = ap.parse_args()
    world = json.loads(Path(a.world).read_text())
    f = faces(world)

    # --- real prior (11-06 studio frame) ---
    room, res, origin = load(HERE / "studio_room_allowed.yaml")
    reg = json.loads((F / "registration_bottom_anchored.json").read_text())
    tx, ty, yaw = reg["transform_xy_yaw_deg"]                       # studio -> sim
    c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    p = pixel_points(room.shape, res, origin)
    q = np.c_[c * p[:, 0] - s * p[:, 1] + tx, s * p[:, 0] + c * p[:, 1] + ty]   # sim map frame
    wxy = np.c_[SIM_START[0] - q[:, 1], SIM_START[1] + q[:, 0]]      # world = start + R(+90) sim
    inside = room.ravel() > 127
    edges = dict(north=float(np.percentile(wxy[inside, 1], 99.9)), south=float(np.percentile(wxy[inside, 1], 0.1)),
                 west=float(np.percentile(wxy[inside, 0], 0.1)), east=float(np.percentile(wxy[inside, 0], 99.9)))
    zone = (inside & band(wxy, a.side, a.depth, f)).reshape(room.shape)
    meta = dict(side=a.side, depth_m=a.depth, wall_faces_world=f, frame="studio (11-06 map)",
                room_edges_world=edges, zone_m2=round(float(zone.sum()) * res * res, 1),
                room_m2=round(float(inside.sum()) * res * res, 1))
    write(HERE, zone, res, origin, meta)
    preview(HERE / "zone_check.png", load(HERE / "studio_final.yaml")[0], room > 127, zone)
    print("real prior", json.dumps(meta))

    # --- SIL prior (world frame) ---
    sp = DEMO / "sil/prior_sil"
    room_s, res_s, origin_s = load(sp / "studio_room_allowed.yaml")
    ps = pixel_points(room_s.shape, res_s, origin_s)
    ins = room_s.ravel() > 127
    zone_s = (ins & band(ps, a.side, a.depth, f)).reshape(room_s.shape)
    meta_s = dict(side=a.side, depth_m=a.depth, wall_faces_world=f, frame="world",
                  zone_m2=round(float(zone_s.sum()) * res_s * res_s, 1),
                  room_m2=round(float(ins.sum()) * res_s * res_s, 1))
    write(sp, zone_s, res_s, origin_s, meta_s)
    preview(sp / "zone_check.png", load(sp / "studio_final.yaml")[0], room_s > 127, zone_s)
    print("SIL prior ", json.dumps(meta_s))


if __name__ == "__main__":
    main()
