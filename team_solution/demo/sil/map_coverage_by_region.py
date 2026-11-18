#!/usr/bin/env python3
"""Mapped free area per world region of a SIL run's final map (west / middle / east thirds).

  python3 map_coverage_by_region.py RUN_DIR START_X START_Y START_YAW
"""

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prior_room import cells_to_points, load_map  # noqa: E402


def main():
    run, sx, sy, syaw = sys.argv[1], *map(float, sys.argv[2:5])
    img, res, org = load_map(Path(run) / "map.yaml")
    c, s = math.cos(syaw), math.sin(syaw)
    p = cells_to_points(img >= 250, res, org)
    w = np.c_[sx + c * p[:, 0] - s * p[:, 1], sy + s * p[:, 0] + c * p[:, 1]]
    inside = np.logical_and.reduce([w[:, 0] > 0.3, w[:, 0] < 20.5, w[:, 1] > -0.5, w[:, 1] < 11.0])
    for name, lo, hi in (("west x<7", 0.3, 7), ("middle 7-14", 7, 14), ("east x>14", 14, 20.5)):
        sel = np.logical_and.reduce([inside, w[:, 0] >= lo, w[:, 0] < hi])
        print(f"{name}: free mapped {sel.sum() * res * res:5.1f} m2 of ~{(hi - lo) * 11.5:.0f} m2 box")


if __name__ == "__main__":
    main()
