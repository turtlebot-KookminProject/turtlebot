#!/usr/bin/env python3
"""Offline test of live_raised_check.decode_compressed_depth (compressed_depth_image_transport PNG format)."""

import struct
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from live_raised_check import decode_compressed_depth  # noqa: E402

depth_mm = np.zeros((360, 640), np.uint16)
depth_mm[100:200, 300:400] = 2345
depth_mm[300:, :] = 800
ok_png, png = cv2.imencode(".png", depth_mm)
msg = SimpleNamespace(format="16UC1; compressedDepth png", data=struct.pack("<iff", 0, 0.0, 0.0) + png.tobytes())
d = decode_compressed_depth(msg)
ok = [("shape", d.shape == (360, 640)), ("value 2.345 m", abs(d[150, 350] - 2.345) < 1e-6),
      ("zero stays 0", d[0, 0] == 0.0), ("floor 0.8 m", abs(d[350, 10] - 0.8) < 1e-6)]
try:
    decode_compressed_depth(SimpleNamespace(format="16UC1; compressedDepth rvl", data=b"x" * 40))
    ok.append(("rvl rejected", False))
except ValueError:
    ok.append(("rvl rejected", True))
for n, c in ok:
    print(("PASS " if c else "FAIL ") + n)
print(f"{sum(c for _, c in ok)}/{len(ok)} passed")
sys.exit(0 if all(c for _, c in ok) else 1)
