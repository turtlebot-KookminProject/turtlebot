#!/usr/bin/env python3
"""How far / how blurred can the real OAK-D stream be before ID 42 stops decoding?

Source: a real frame from the robot (wireless JPEG stream, 640x360) with ID 42
standing still (~68 px edge). Degradations, in this order:
  scale s   -> marker edge ~ 68*s px (image shrunk, pasted on a grey 640x360 canvas)
  blur L px -> horizontal box blur (yaw rotation: L = w * fx * exposure)
  JPEG q    -> re-encode
Detectors: OpenCV defaults vs a tuned parameter set. Also counts false
detections on real frames that contain no marker (rejected-candidate frames).
"""

import glob
import itertools
import json
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
DEMO = HERE.parent
SRC = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.home() / ".hermes/profiles/maclocal/cache/scratch/tb4_cam_run3_pre.jpg"
DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_ARUCO_ORIGINAL)


def detector(kind):
    p = cv2.aruco.DetectorParameters()
    if kind == "tuned":
        p.adaptiveThreshWinSizeMin, p.adaptiveThreshWinSizeMax, p.adaptiveThreshWinSizeStep = 3, 33, 4
        p.minMarkerPerimeterRate = 0.01
        p.polygonalApproxAccuracyRate = 0.05
        p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        p.perspectiveRemovePixelPerCell = 8
        p.perspectiveRemoveIgnoredMarginPerCell = 0.2
        p.errorCorrectionRate = 0.3          # no effect for ORIGINAL: int(maxCorrectionBits(0 or 1) * rate) = 0
    return cv2.aruco.ArucoDetector(DICT, p)


def degrade(img, s, L, q):
    h, w = img.shape[:2]
    small = cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
    canvas = np.full_like(img, 128)
    y0, x0 = (h - small.shape[0]) // 2, (w - small.shape[1]) // 2
    canvas[y0:y0 + small.shape[0], x0:x0 + small.shape[1]] = small
    if L >= 1:
        n = int(np.ceil(L)) | 1
        k = np.ones((1, n), np.float32) / n
        canvas = cv2.filter2D(canvas, -1, k, borderType=cv2.BORDER_REPLICATE)
    if q:
        canvas = cv2.imdecode(cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, q])[1], cv2.IMREAD_COLOR)
    return canvas


def ids(det, img):
    c, i, _ = det.detectMarkers(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    if i is None:
        return {}
    return {int(k): float(min(np.linalg.norm(cc[0] - np.roll(cc[0], 1, 0), axis=1))) for cc, k in zip(c, i.ravel())}


def main():
    img = cv2.imread(str(SRC))
    dets = {k: detector(k) for k in ("default", "tuned")}
    base = ids(dets["default"], img)
    edge0 = base.get(42)
    print("source", SRC.name, img.shape, "IDs", base)
    scales = [1.0, 0.6, 0.45, 0.35, 0.29, 0.24, 0.2, 0.17, 0.15]
    blurs = [0, 2, 3, 4, 6, 8, 11, 15]
    quals = [0, 60]
    rows = []
    for kind, det in dets.items():
        for q in quals:
            table = {}
            for s, L in itertools.product(scales, blurs):
                got = ids(det, degrade(img, s, L, q))
                table[(s, L)] = 42 in got
                rows.append(dict(detector=kind, jpeg=q, edge_px=round(edge0 * s, 1), blur_px=L, ok=42 in got,
                                 others=sorted(k for k in got if k != 42)))
            print(f"\n[{kind}, jpeg={'as-is' if not q else q}] rows: edge px; cols: blur px")
            print("edge  " + " ".join(f"{L:>3}" for L in blurs))
            for s in scales:
                print(f"{edge0 * s:5.1f} " + " ".join("  o" if table[(s, L)] else "  ." for L in blurs))
    # false detections on real frames without a confirmed marker
    fp = {k: 0 for k in dets}
    frames = sorted(glob.glob(str(DEMO / "wireless/evidence_20261116_run*/candidate_rejected_*.png")))
    frames = [f for f in frames if not f.endswith("_42.png")]
    for f in frames:
        im = cv2.imread(f)
        for k, det in dets.items():
            fp[k] += len([i for i in ids(det, im) if i != 42])
    print(f"\nfalse IDs on {len(frames)} real no-marker frames:", fp)
    (HERE / "real_frame_aruco_sweep.json").write_text(json.dumps(dict(source=str(SRC), edge0=edge0, rows=rows,
                                                                       false_ids=fp, frames=len(frames)), indent=1))


if __name__ == "__main__":
    main()
