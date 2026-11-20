#!/usr/bin/env python3
"""A field run in world (floor-plan) coordinates: where the robot went and which walls the camera saw.

  python3 analysis/zone_run_world.py RUN_DIR [OUT.png]

live map -> studio (11-06) via the run's locked registration (prior_room.json) -> floor-plan
simulation map (registration_bottom_anchored.json) -> world (sim start (1.55, 1.8), yaw +90 deg).
The picture is drawn like the user's band crop: north wall on the right, west (mirror) wall at
the top, east (locker) wall at the bottom. Prints the closest approach to each wall inside the
band and how much of each wall segment the camera counted as seen (visibility_memory.npz).
"""

import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from prior_room import load_map  # noqa: E402

ROBOT = HERE.parent
SIM_START = (1.55, 1.8)
WORLD = json.loads((HERE / "sil/world_field.json").read_text())
G = {b["name"]: b for b in WORLD["geometry"]}
FACE = dict(north=G["north_wall"]["center"][1] - G["north_wall"]["size"][1] / 2,
            west=G["west_wall"]["center"][0] + G["west_wall"]["size"][0] / 2,
            east=G["east_wall"]["center"][0] - G["east_wall"]["size"][0] / 2)
BAND_Y = FACE["north"] - 3.4


def studio_to_world(p):
    reg = json.loads((ROBOT / "evidence/studio_lap_20261106/final/registration_bottom_anchored.json").read_text())
    tx, ty, yaw = reg["transform_xy_yaw_deg"]
    c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    p = np.atleast_2d(np.asarray(p, float))
    q = np.c_[c * p[:, 0] - s * p[:, 1] + tx, s * p[:, 0] + c * p[:, 1] + ty]
    return np.c_[SIM_START[0] - q[:, 1], SIM_START[1] + q[:, 0]]


def world_to_studio(w):
    reg = json.loads((ROBOT / "evidence/studio_lap_20261106/final/registration_bottom_anchored.json").read_text())
    tx, ty, yaw = reg["transform_xy_yaw_deg"]
    c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    w = np.atleast_2d(np.asarray(w, float))
    q = np.c_[w[:, 1] - SIM_START[1], SIM_START[0] - w[:, 0]] - np.array([tx, ty])
    return np.c_[c * q[:, 0] + s * q[:, 1], -s * q[:, 0] + c * q[:, 1]]


def main():
    run = Path(sys.argv[1])
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else run / "zone_run_world.png"
    reg = json.loads((run / "prior_room.json").read_text())["transform"]
    R, t = np.asarray(reg["R"]), np.asarray(reg["t"])
    live_to_world = lambda p: studio_to_world(np.atleast_2d(np.asarray(p, float)) @ R.T + t)  # noqa: E731
    trail = live_to_world(np.asarray(json.loads((run / "trail.json").read_text()), float)[:, :2])
    start = live_to_world([[0, 0]])[0]
    ahead = live_to_world([[0.5, 0]])[0]
    heading = math.degrees(math.atan2(ahead[1] - start[1], ahead[0] - start[0]))
    vm = np.load(run / "visibility_memory.npz")
    seen = live_to_world((vm["seen_xy"] + 0.5) * float(vm["cell_size"]))
    ev = [json.loads(l) for l in (run / "events.jsonl").read_text().splitlines() if l.strip()]
    goals = [(live_to_world([[e["x"], e["y"]]])[0], e.get("kind")) for e in ev if e["event"] == "navigate"]

    res = 0.05
    x0, x1, y0, y1 = -0.8, 20.8, BAND_Y - 1.6, FACE["north"] + 0.8
    W, H = int((x1 - x0) / res), int((y1 - y0) / res)
    cc, rr = np.meshgrid(np.arange(W), np.arange(H))
    wx, wy = x0 + (cc + .5) * res, y1 - (rr + .5) * res
    occ, sres, sorg = load_map(HERE / "prior/studio_final.yaml")
    sp = world_to_studio(np.c_[wx.ravel(), wy.ravel()])
    sc = np.floor((sp[:, 0] - sorg[0]) / sres).astype(int)
    sr = occ.shape[0] - 1 - np.floor((sp[:, 1] - sorg[1]) / sres).astype(int)
    ok = (sc >= 0) & (sc < occ.shape[1]) & (sr >= 0) & (sr < occ.shape[0])
    val = np.full(len(sp), 205, np.uint8)
    val[ok] = occ[sr[ok], sc[ok]]
    img = cv2.cvtColor(np.where(val < 50, 40, np.where(val > 250, 255, 205)).astype(np.uint8).reshape(H, W),
                       cv2.COLOR_GRAY2BGR)
    px = lambda p: (int((p[0] - x0) / res), int((y1 - p[1]) / res))  # noqa: E731
    band = (wy >= BAND_Y) & (wx >= FACE["west"]) & (wx <= FACE["east"]) & (wy <= FACE["north"])
    img[band] = (0.6 * img[band] + 0.4 * np.array([120, 210, 120])).astype(np.uint8)
    for p in seen:
        if y0 <= p[1] <= y1:
            cv2.circle(img, px(p), 2, (0, 170, 255), -1)
    cv2.polylines(img, [np.array([px(p) for p in trail]).reshape(-1, 1, 2)], False, (200, 60, 0), 3)
    for g, kind in goals:
        cv2.circle(img, px(g), 6, (0, 0, 220) if kind == "explore" else (180, 0, 180), -1)
    cv2.drawMarker(img, px(start), (220, 0, 220), cv2.MARKER_STAR, 28, 3)
    # the west (mirror) wall's segment inside the band = user's "left wall, lower part"?
    cv2.line(img, px((FACE["west"] + 0.05, BAND_Y)), px((FACE["west"] + 0.05, FACE["north"])), (0, 0, 255), 5)
    img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)        # north -> right, west -> top (user's crop)
    cv2.imwrite(str(out), img)

    def wall_stats(name, sel_seen, dist):
        d = dist(trail)
        return dict(closest_trail_m=round(float(d.min()), 2), seen_cells=int(sel_seen(seen).sum()))
    in_band = lambda p: p[:, 1] >= BAND_Y  # noqa: E731
    stats = dict(
        start_world=[round(float(v), 2) for v in start], start_heading_deg=round(heading, 1),
        trail_x_range=[round(float(trail[:, 0].min()), 2), round(float(trail[:, 0].max()), 2)],
        trail_y_range=[round(float(trail[:, 1].min()), 2), round(float(trail[:, 1].max()), 2)],
        west_wall=wall_stats("west", lambda s: in_band(s) & (np.abs(s[:, 0] - FACE["west"]) < 0.3),
                             lambda p: np.abs(p[:, 0] - FACE["west"])),
        east_wall=wall_stats("east", lambda s: in_band(s) & (np.abs(s[:, 0] - FACE["east"]) < 0.3),
                             lambda p: np.abs(p[:, 0] - FACE["east"])),
        north_wall=wall_stats("north", lambda s: np.abs(s[:, 1] - FACE["north"]) < 0.3,
                              lambda p: np.abs(p[:, 1] - FACE["north"])),
        seen_cells_total=int(len(seen)), image=str(out))
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
