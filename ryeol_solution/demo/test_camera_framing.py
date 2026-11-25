#!/usr/bin/env python3
"""Unit tests for camera_framing (inspection distance for raised markers)."""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from camera_framing import CAM_BACK, CAM_Z, framed_standoff, framing_distance  # noqa: E402

K = [[509.276, 0, 319.799], [0, 509.276, 193.784], [0, 0, 1]]     # robot camera_info
ok = []


def in_frame(height, size, base_d):
    """Black square fully inside the 640x360 image (3 px border) from base distance base_d."""
    d = base_d + CAM_BACK
    v_top = 193.784 - 509.276 * (height + size / 2 - CAM_Z) / d
    v_bot = 193.784 - 509.276 * (height - size / 2 - CAM_Z) / d
    return v_top >= 3 and v_bot <= 357


for h, v13, want_lo, want_hi in ((0.35, 1.3, 1.3, 1.3), (0.50, 1.3, 1.3, 1.3), (0.64, 1.3, 1.35, 1.45), (0.7625, 1.3, 1.65, 1.75)):
    s, high = framed_standoff(v13, h, 0.19, K, 360)
    ok.append((f"centre {h} m: standoff {s:.2f} m in [{want_lo}, {want_hi}], not too high",
               want_lo <= s <= want_hi and not high))
    # at the standoff minus the 0.12 m goal tolerance the marker is still in frame
    ok.append((f"centre {h} m: in frame at standoff - 0.12 m ({s - 0.12:.2f} m)", in_frame(h, 0.19, s - 0.12)))
s, high = framed_standoff(1.3, 0.9325, 0.19, K, 360)
ok.append((f"centre 0.9325 m (on a 0.79 m desk): capped at {s:.2f} m and flagged too high", s == 1.75 and high))
ok.append(("no camera_info -> v13 value", framed_standoff(1.3, 0.8, 0.19, None) == (1.3, False)))
ok.append(("unknown size -> v13 value", framed_standoff(1.3, 0.8, 0.0, K) == (1.3, False)))
low = framing_distance(0.10, 0.19, K, 360)
ok.append((f"marker below the camera uses the lower FOV: {low:.2f} m > 0", low > 0.3))
ok.append(("v13 larger value kept", framed_standoff(1.5, 0.35, 0.19, K, 360)[0] == 1.5))

for name, c in ok:
    print(("PASS " if c else "FAIL ") + name)
print(f"{sum(c for _, c in ok)}/{len(ok)} passed")
sys.exit(0 if all(c for _, c in ok) else 1)
