#!/usr/bin/env python3
"""Offline check of desk-mounted markers: render the robot camera in front of each marker and run
the real detector gates (ArUco ORIGINAL decode, RGB-D vertical square, quiet zone >= 3 sides, edge px).

  python3 check_desk_markers.py WORLD_JSON [--distances 1.0 1.3 1.6 1.9 2.2]
Camera pose = SIL URDF transform (level, 0.2435 m, 0.0596 m behind the base centre).
"""

import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from render import K, Scene, pose_matrix  # noqa: E402

WS = HERE.parents[2] / "outputs/tb4_isaac_exploration/src/osp_tb4"
sys.path.insert(0, str(WS))
from osp_tb4.core import marker_geometry, quiet_zone_sides, square_marker_candidate  # noqa: E402

# base_link -> oakd_rgb_camera_optical_frame (sil_meta.json camera.base_T)
CAM_T = np.array([[0.0, 0.0, 1.0, -0.0596], [-1.0, 0.0, 0.0, 0.0], [0.0, -1.0, 0.0, 0.2435], [0.0, 0.0, 0.0, 1.0]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("world")
    ap.add_argument("--distances", type=float, nargs="*", default=[1.0, 1.3, 1.6, 1.9, 2.2])
    ap.add_argument("--save", default="", help="save the 1.6 m view of each marker to this prefix")
    a = ap.parse_args()
    w = json.loads(Path(a.world).read_text())
    scene = Scene(w)
    from osp_tb4.core import aruco_components
    _, _, det = aruco_components()
    up = np.array([0.0, -1.0, 0.0])          # optical frame "up" for a level camera
    ok_any = True
    for t in w["targets"]:
        n = np.array([math.cos(t["normal_yaw"]), math.sin(t["normal_yaw"])])
        row = []
        for d in a.distances:
            xy = np.array(t["position"][:2]) + d * n
            yaw = math.atan2(-n[1], -n[0])
            rgb, depth = scene.render(pose_matrix(np.array([xy[0], xy[1], yaw])) @ CAM_T)
            depth = depth.astype(np.float32) * 0.001          # as aruco_depth.py (16UC1 mm -> m)
            gray = cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY) if rgb.ndim == 3 else rgb
            if det is not None:
                corners, ids, _ = det.detectMarkers(gray)
            else:
                corners, ids, _ = cv2.aruco.detectMarkers(gray, cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_ARUCO_ORIGINAL))
            state = "none"
            if ids is not None and t["id"] in ids.ravel():
                c = corners[list(ids.ravel()).index(t["id"])]
                geo = marker_geometry(c, depth, K)
                square = geo is not None and square_marker_candidate(c, depth, K, up, geo)
                q = quiet_zone_sides(c, gray)
                edge = geo["minimum_edge_px"] if geo else 0.0
                state = ("QUALITY" if square and q >= 3 and edge >= 21 else
                         f"decoded(sq={int(bool(square))},q={q},e={edge:.0f})")
            row.append(f"{d:.1f}m:{state}")
            if a.save and abs(d - 1.6) < 1e-6:
                cv2.imwrite(f"{a.save}_{t['id']}.png", rgb)
            if d <= 1.9 and state == "QUALITY":
                t.setdefault("_ok", True)
        ok_any &= bool(t.get("_ok"))
        print(f"ID {t['id']:4d} centre {t['position'][2]:.3f} m ({t.get('mount')}): " + "  ".join(row))
    print("PASS every marker gives a quality view within 1.9 m" if ok_any else "FAIL some marker has no quality view within 1.9 m")
    return 0 if ok_any else 1


if __name__ == "__main__":
    sys.exit(main())
