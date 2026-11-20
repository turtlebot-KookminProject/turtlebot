#!/usr/bin/env python3
"""Where do the dev-guard wall points lie relative to the real mirror / glass faces (SIL world frame)?
Wanted: 0.15 m in front of each face (people standing there), +-0.06 m.

  python3 check_wall_face.py [PRIOR_DIR] [WORLD_JSON]
Mirror face x = 0.23 (west wall); glass sill inner faces y = 0.04 (x < 5.75) and y = -0.22 (5.9 < x < 8).
"""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from prior_room import PriorRoom  # noqa: E402


def main():
    prior = sys.argv[1] if len(sys.argv) > 1 else str(HERE / "prior_sil")
    pr = PriorRoom(prior, scope="glass")
    out = {}
    for inset in (0.0, None):
        p = pr.wall_points(0.05, inset=inset)
        mirror = p[(p[:, 0] < 1.0) & (p[:, 1] > 0.6) & (p[:, 1] < 10.5)]
        glass0 = p[(p[:, 1] < 0.6) & (p[:, 0] > 1.0) & (p[:, 0] < 5.5)]
        glass1 = p[(p[:, 1] < 0.6) & (p[:, 0] > 6.1) & (p[:, 0] < 7.8)]
        out[inset] = (np.median(mirror[:, 0]) if len(mirror) else None, np.median(glass0[:, 1]) if len(glass0) else None,
                      np.median(glass1[:, 1]) if len(glass1) else None, len(p))
        print(f"inset {pr.wall_inset if inset is None else inset:.2f}: mirror x {out[inset][0]}, glass0 y {out[inset][1]}, glass1 y {out[inset][2]}, points {out[inset][3]}")
    m, g0, g1, _ = out[None]
    ok = (m is not None and abs(m - 0.38) < 0.06 and g0 is not None and abs(g0 - 0.19) < 0.06
          and g1 is not None and abs(g1 + 0.07) < 0.06)
    print("PASS wall points 15 cm in front of the faces" if ok else "FAIL wall points not 15 cm in front of the faces")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
