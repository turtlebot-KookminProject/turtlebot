#!/usr/bin/env python3
"""Highest marker centre the robot can confirm, from the real camera and the confirmation rule.

  python3 marker_height_limit.py [--size 0.19] [--heights 0.35 0.65 ...]

Camera (real robot camera_info = SIL, evidence_20261116 candidate JSON): 640x360, fy 509.28,
cy 193.78, level, 0.2435 m above the floor, 0.0596 m behind the base centre.
Detection needs all four black corners >= 3 px inside the image (OpenCV minDistanceToBorder);
the white quiet zone needs only 3 of 4 sides (osp_tb4 quiet_zone_sides >= 3), so the top
margin may be cut. Confirmation (v13) needs >= 5 such views with edge >= 21 px and one taken
<= 1.9 m from the marker (horizontal, base centre).

A marker of centre height c is fully in frame from base distance D >= Dmin(c). It is
confirmable when Dmin(c) <= 1.9 m; `robust` wants a 0.3 m wide window [Dmin, 1.9] so the
inspection standoff (goal tolerance 0.12 m) lands inside it.
"""

import argparse
import math
import json
from pathlib import Path
from render import K

FY, CY, H_IMG = K[1,1], K[1,2], 360  # default SIL calibration
CAM_Z, CAM_BACK = 0.2435, 0.0596
BORDER_PX = 3
CONFIRM_M = 1.9
ROBUST_WINDOW_M = 0.3


def tan_up(margin_px=BORDER_PX):
    return (CY - margin_px) / FY


def tan_down(margin_px=BORDER_PX):
    return (H_IMG - CY - margin_px) / FY


def d_min(c, size=0.19):
    """Smallest base distance with the whole black square inside the image."""
    top = c + size / 2 - CAM_Z
    bottom = CAM_Z - (c - size / 2)
    need = max(top / tan_up() if top > 0 else 0.0, bottom / tan_down() if bottom > 0 else 0.0)
    return max(need - CAM_BACK, 0.0)


def d_max(size=0.19, edge_px=21.0):
    """Largest frontal distance with edge >= 21 px."""
    return FY * size / edge_px - CAM_BACK


def limits(size=0.19):
    c_abs = CAM_Z - size / 2 + tan_up() * (CONFIRM_M + CAM_BACK)
    c_rob = CAM_Z - size / 2 + tan_up() * (CONFIRM_M - ROBUST_WINDOW_M + CAM_BACK)
    return c_abs, c_rob


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--size", type=float, default=0.19)
    ap.add_argument("--heights", type=float, nargs="*", default=[0.35, 0.50, 0.6475, 0.7625, 0.834, 0.9325])
    ap.add_argument("--camera-info", type=Path, help="CameraInfo JSON or sil_meta.json")
    a = ap.parse_args()
    global FY, CY, H_IMG
    if a.camera_info:
        info = json.loads(a.camera_info.read_text())
        info = info.get("camera", info)
        k = info.get("k", info.get("K"))
        FY, CY = (k[4], k[5]) if len(k) == 9 else (k[1][1], k[1][2])
        H_IMG = info["height"]
    c_abs, c_rob = limits(a.size)
    print(f"camera: up {math.degrees(math.atan(tan_up(0))):.1f} deg, down {math.degrees(math.atan(tan_down(0))):.1f} deg, "
          f"z {CAM_Z} m; marker {a.size} m; edge >= 21 px up to {d_max(a.size):.2f} m")
    print(f"confirmable centre height: <= {c_abs:.3f} m (any window), robust (window >= {ROBUST_WINDOW_M} m) <= {c_rob:.3f} m")
    for c in a.heights:
        lo = d_min(c, a.size)
        w = CONFIRM_M - lo
        state = "robust" if c <= c_rob + 1e-9 else ("marginal" if w > 0 else "NOT confirmable")
        print(f"  centre {c:.4f} m: in frame from {lo:.2f} m; window to {CONFIRM_M} m = {w:+.2f} m -> {state}")


if __name__ == "__main__":
    main()
