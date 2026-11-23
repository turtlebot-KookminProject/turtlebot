#!/usr/bin/env python3
"""Build the room restriction used by prior_room.py (run once on the laptop).

Inputs (11-06 studio lap): navigation/maps/studio_final.* (real SLAM map) and
the floor-plan simulation map + its registration to studio_final
(evidence/studio_lap_20261106/final). Output next to this file:
  studio_final.pgm/.yaml          copy, used to register the live map
  studio_room_allowed.pgm/.yaml   same grid; 255 = inside the floor-plan room
  prior_meta.json                 provenance and checks
"""

import json
import math
import shutil
from pathlib import Path

import cv2
import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
ROBOT = HERE.parents[1]
F = ROBOT / "evidence/studio_lap_20261106/final"


def main():
    studio_yaml = ROBOT / "navigation/maps/studio_final.yaml"
    ys = yaml.safe_load(studio_yaml.read_text())
    S = cv2.imread(str(studio_yaml.parent / ys["image"]), cv2.IMREAD_UNCHANGED)
    sim_yaml = F / "comparison_inputs/simulation_map_unknown_preserved.yaml"
    ysim = yaml.safe_load(sim_yaml.read_text())
    SIM = cv2.imread(str(sim_yaml.parent / ysim["image"]), cv2.IMREAD_UNCHANGED)
    reg = json.loads((F / "registration_bottom_anchored.json").read_text())
    tx, ty, yaw = reg["transform_xy_yaw_deg"]               # studio -> sim
    c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    Rss, tss = np.array([[c, -s], [s, c]]), np.array([tx, ty])
    res = float(ys["resolution"])
    room = cv2.morphologyEx((SIM >= 250).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    room = cv2.dilate(room, np.ones((7, 7), np.uint8)).astype(bool)        # +15 cm
    h, w = S.shape
    rr, cc = np.mgrid[0:h, 0:w]
    pts = np.c_[ys["origin"][0] + (cc.ravel() + .5) * res, ys["origin"][1] + (h - 1 - rr.ravel() + .5) * res]
    q = pts @ Rss.T + tss
    hs = SIM.shape[0]
    c2 = np.floor((q[:, 0] - ysim["origin"][0]) / ysim["resolution"]).astype(int)
    r2 = hs - 1 - np.floor((q[:, 1] - ysim["origin"][1]) / ysim["resolution"]).astype(int)
    ok = (r2 >= 0) & (r2 < hs) & (c2 >= 0) & (c2 < SIM.shape[1])
    inside = np.zeros(len(pts), bool)
    inside[ok] = room[r2[ok], c2[ok]]
    allowed = (inside.reshape(h, w) * 255).astype(np.uint8)
    cv2.imwrite(str(HERE / "studio_room_allowed.pgm"), allowed)
    (HERE / "studio_room_allowed.yaml").write_text(yaml.safe_dump(dict(
        image="studio_room_allowed.pgm", mode="raw", resolution=res, origin=ys["origin"], negate=0,
        occupied_thresh=0.65, free_thresh=0.196), sort_keys=False))
    shutil.copy(studio_yaml.parent / ys["image"], HERE / "studio_final.pgm")
    shutil.copy(studio_yaml, HERE / "studio_final.yaml")
    traj = np.array([json.loads(l)["map_pose"][:2] for l in (F / "live/trajectory.jsonl").read_text().splitlines()])
    cs = np.floor((traj[:, 0] - ys["origin"][0]) / res).astype(int)
    rs = h - 1 - np.floor((traj[:, 1] - ys["origin"][1]) / res).astype(int)
    traj_in = float(np.mean(allowed[rs, cs] > 127))
    free = S >= 250
    meta = dict(source_map=str(studio_yaml.relative_to(ROBOT)), floor_plan=str(sim_yaml.relative_to(ROBOT)),
                registration=str((F / "registration_bottom_anchored.json").relative_to(ROBOT)),
                room_close_px=15, room_dilate_px=7, allowed_m2=round(float((allowed > 127).sum()) * res * res, 1),
                studio_free_m2=round(float(free.sum()) * res * res, 1),
                studio_free_outside_room_m2=round(float((free & (allowed <= 127)).sum()) * res * res, 1),
                trajectory_1106_inside=round(traj_in, 4))
    (HERE / "prior_meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
