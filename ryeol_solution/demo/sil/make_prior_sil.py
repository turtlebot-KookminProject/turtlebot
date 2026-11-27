#!/usr/bin/env python3
"""Room-restriction prior for SIL worlds (same file layout as ../prior/).

The real prior comes from the 11-06 SLAM map + floor plan. In SIL the plan is
the world itself, so the reference map is a raster of the LiDAR-height
geometry (world frame, 0.05 m) and the allowed mask is the room interior:
flood fill from the start inside the walls (mirror and glass count as walls),
dilated 15 cm like the real prior.
studio_glass_walls marks the room-boundary pixels within 0.35 m of the mirror
and glass (lidar_mirrors spans, lidar_transparent boxes); studio_locker_walls
those next to the raised lockers the LiDAR passes under. SIL counterpart of
prior/make_glass_walls.py (which derives them from field-run phantom space).
"""

import argparse
import json
from pathlib import Path

import sys

import cv2
import numpy as np
import yaml
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prior_room import room_boundary  # noqa: E402

HERE = Path(__file__).resolve().parent
RES = 0.05


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--world", default=str(HERE / "world.json"))
    p.add_argument("--out", default=str(HERE / "prior_sil"))
    a = p.parse_args()
    w = json.loads(Path(a.world).read_text())
    out = Path(a.out)
    out.mkdir(exist_ok=True)
    x0, y0, x1, y1 = w["floor"]["bounds"]
    x0, y0, x1, y1 = x0 - 3, y0 - 3, x1 + 3, y1 + 3
    W, H = int((x1 - x0) / RES), int((y1 - y0) / RES)
    occ = np.zeros((H, W), np.uint8)
    see_through = np.zeros((H, W), np.uint8)
    raised = np.zeros((H, W), np.uint8)
    transparent = set(w.get("lidar_transparent", []))
    for m in w.get("lidar_mirrors", []):
        v, (s0, s1) = m["value"], m["span"]
        if m["axis"] == 0:
            c = int((v - x0) / RES)
            see_through[H - int((s1 - y0) / RES):H - int((s0 - y0) / RES), max(c - 1, 0):c + 2] = 1
        else:
            r = H - int((v - y0) / RES)
            see_through[max(r - 1, 0):r + 2, int((s0 - x0) / RES):int((s1 - x0) / RES)] = 1
    for b in w["geometry"]:
        lo = np.array(b["center"]) - np.array(b["size"]) / 2
        hi = np.array(b["center"]) + np.array(b["size"]) / 2
        if not b.get("collision", True):
            continue
        c0, c1 = int((lo[0] - x0) / RES), int(np.ceil((hi[0] - x0) / RES))
        r0, r1 = H - int(np.ceil((hi[1] - y0) / RES)), H - int((lo[1] - y0) / RES)
        if lo[2] <= 0.19 <= hi[2]:
            occ[max(r0, 0):r1, max(c0, 0):c1] = 1
        raised_locker = b["name"].startswith("locker_") and "handle" not in b["name"] and 0.19 < lo[2] < 0.4
        if b["name"] in transparent:
            see_through[max(r0, 0):r1, max(c0, 0):c1] = 1
        if raised_locker:   # the floor plan (Isaac studio) has the lockers as solid boxes
            raised[max(r0, 0):r1, max(c0, 0):c1] = 1
    # Room = free floor reachable from the start inside the LiDAR-height walls (mirror
    # wall and glass sills count as walls), furniture holes filled, dilated 15 cm past
    # the inner wall faces like the real floor-plan prior.
    barrier = cv2.dilate(occ | raised, np.ones((3, 3), np.uint8))
    flood = (barrier * 255).copy()
    mask = np.zeros((H + 2, W + 2), np.uint8)
    sx, sy = w["start"][:2]
    cv2.floodFill(flood, mask, (int((sx - x0) / RES), H - 1 - int((sy - y0) / RES)), 128)
    room = ndimage.binary_fill_holes(flood == 128).astype(np.uint8)
    room = cv2.dilate(room, np.ones((7, 7), np.uint8))
    k = 2 * int(round(0.35 / RES)) + 1
    boundary = room_boundary(room > 0)
    walls = boundary & (cv2.dilate(see_through, np.ones((k, k), np.uint8)) > 0)
    lockers = boundary & (cv2.dilate(raised, np.ones((k, k), np.uint8)) > 0) & ~walls
    for name, img in (("studio_glass_walls", walls), ("studio_locker_walls", lockers)):
        cv2.imwrite(str(out / f"{name}.pgm"), (img * 255).astype(np.uint8))
        (out / f"{name}.yaml").write_text(yaml.safe_dump(dict(
            image=f"{name}.pgm", mode="raw", resolution=RES, origin=[x0, y0, 0.0], negate=0,
            occupied_thresh=0.65, free_thresh=0.196), sort_keys=False))
    img = np.where(occ > 0, 0, 254).astype(np.uint8)
    cv2.imwrite(str(out / "studio_final.pgm"), img)
    cv2.imwrite(str(out / "studio_room_allowed.pgm"), room * 255)
    for name, image in (("studio_final", "studio_final.pgm"), ("studio_room_allowed", "studio_room_allowed.pgm")):
        (out / f"{name}.yaml").write_text(yaml.safe_dump(dict(image=image, mode="trinary", resolution=RES,
                                                               origin=[x0, y0, 0.0], negate=0, occupied_thresh=0.65,
                                                               free_thresh=0.196), sort_keys=False))
    meta = dict(world=str(a.world), allowed_m2=round(float(room.sum()) * RES * RES, 1),
                glass_wall_m=round(float(walls.sum()) * RES, 1), locker_wall_m=round(float(lockers.sum()) * RES, 1),
                # room outline lies ~0.06 m behind the mirror/glass faces (sil/check_wall_face.py);
                # + 0.15 m: the emulated people wall stands 15 cm in front of them
                people_wall_inset_m=0.21,
                occupied_cells=int(occ.sum()), frame="world")
    (out / "prior_meta.json").write_text(json.dumps(meta, indent=1))
    print(out, meta)


if __name__ == "__main__":
    main()
