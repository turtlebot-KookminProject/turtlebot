"""Optional offline archives: set TB4_METRIC_EPOCHS and TB4_METRIC_FIELD_RUNS."""

from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace as NS
import unittest

import numpy as np

from metric_geometry import project
from test_metric_geometry import calibration, image_msg


def read_json(path):
    return json.loads(path.read_bytes())


@unittest.skipUnless(os.environ.get("TB4_METRIC_EPOCHS"), "archived epoch inputs not configured")
class MetricReplayTests(unittest.TestCase):
    def setUp(self):
        self.epochs = Path(os.environ["TB4_METRIC_EPOCHS"])

    @unittest.skipUnless(os.environ.get("TB4_METRIC_FIELD_RUNS"), "archived physical captures not configured")
    def test_physical_fixed_tile(self):
        captures = Path(os.environ["TB4_METRIC_FIELD_RUNS"])
        archive = read_json(self.epochs / "epoch4/field_transfer/camera_snapshots.json")
        historical = read_json(self.epochs / "epoch2/physical_replay/inventory.json")
        distortion = historical["historical_camera_info"]["/oakd/rgb/camera_info"]
        region = dict(image_wh=[1280, 720], point_xy=[680, 400], tile_bbox_xyxy=[640, 360, 720, 440])
        mount = np.array([[0, 0, 1, -0.05960], [-1, 0, 0, 0], [0, -1, 0, 0.24353], [0, 0, 0, 1.0]])
        counts = Counter()
        for record in archive:
            prefix = captures / record["run"] / record["name"]
            rgb = prefix.with_suffix(".png").read_bytes()
            depth_path = prefix.with_suffix(".npy")
            meta = prefix.with_suffix(".json").read_bytes()
            for asset, name in (
                (rgb, "rgb_sha"),
                (depth_path.read_bytes(), "depth_sha"),
                (meta, "metadata_sha"),
            ):
                self.assertEqual(hashlib.sha256(asset).hexdigest(), record[name])
            depth = np.load(depth_path, allow_pickle=False)
            info = calibration(k=json.loads(meta)["intrinsics"])
            if (record["rgb_w"], record["rgb_h"]) != (1280, 720):
                with self.assertRaisesRegex(ValueError, "invalid_rgb"):
                    project(region, NS(data=rgb), image_msg(depth), info, mount, np.eye(4))
                counts["other_resolution"] += 1
                continue
            for coeffs in ([], distortion["d"]):
                info.d = coeffs
                info.distortion_model = distortion["model"]
                key = record["run"], record["name"]
                with self.subTest(capture=key, distorted=bool(coeffs)):
                    if key == ("20261120_170655", "candidate_rejected_0"):
                        pose = project(region, NS(data=rgb), image_msg(depth), info, mount, np.eye(4))
                        self.assertAlmostEqual(pose["depth_m"], 0.879, places=5)
                        self.assertEqual(pose["advance_m"], 0.0)
                    else:
                        reason = (
                            "depth_ambiguous_surfaces"
                            if record["run"] == "20261120_155841"
                            else "depth_insufficient_tile_support"
                        )
                        with self.assertRaisesRegex(ValueError, reason):
                            project(region, NS(data=rgb), image_msg(depth), info, mount, np.eye(4))
            counts["tested"] += 1
        self.assertEqual(counts, {"tested": 5, "other_resolution": 24})

    def test_frozen_scored_replay(self):
        root = self.epochs / "epoch4/mac_jepa_external"
        regions = {r["key"]: r["prototype"] for r in read_json(root / "stream.json")}
        capture_yaw = 0.7
        c, s = math.cos(capture_yaw), math.sin(capture_yaw)
        base = np.array([[c, -s, 0, 1], [s, c, 0, 2], [0, 0, 1, 0], [0, 0, 0, 1.0]])
        outcome = Counter()
        for ref in read_json(root / "schedule.json"):
            status = ref["status"]
            if ref["method"] != "prototype" or status not in ("depth", "reserved"):
                continue
            key = ref["key"]
            p = regions[key]
            left, top, right, bottom = p["padded_xy_bounds"]
            box = [5 * left, 5 * (top - 56), 5 * right, 5 * (bottom - 56)]
            region = dict(image_wh=[1280, 720], point_xy=p["camera_xy"], tile_bbox_xyxy=box)
            with (
                self.subTest(key=key),
                np.load(root / "jpeg" / (key + ".npz")) as frames,
                np.load(root / "sensors" / (key + ".npz")) as sensor,
            ):
                self.assertGreaterEqual(ref["score"], ref["threshold"])
                try:
                    pose = project(
                        region,
                        NS(data=frames["7"].tobytes()),
                        image_msg(sensor["depth"]),
                        calibration(sensor["K"]),
                        sensor["mount"],
                        base,
                    )
                except ValueError as exc:
                    self.assertEqual(status, "depth")
                    outcome[status, str(exc)] += 1
                    continue
                outcome[status, "projected"] += 1
                u, v = pose["aim"]
                self.assertTrue(box[0] <= u < box[2] and box[1] <= v < box[3])
                self.assertGreaterEqual(pose["depth_support_px"], 15)
                if status == "depth":
                    self.assertNotEqual(pose["aim"], region["point_xy"])
                if key == "b93cff6fcd9d84553b8b":
                    yaw = ref["turn_rad"] + capture_yaw
                    expected = [
                        1 + ref["advance_m"] * math.cos(yaw),
                        2 + ref["advance_m"] * math.sin(yaw),
                        yaw,
                    ]
                    np.testing.assert_allclose([pose[n] for n in ("x", "y", "yaw")], expected, atol=1e-5)
        self.assertEqual(
            outcome,
            {
                ("reserved", "projected"): 19,
                ("depth", "projected"): 4,
                ("depth", "depth_insufficient_quad_support"): 3,
                ("depth", "depth_insufficient_tile_support"): 9,
                ("depth", "travel_limit"): 2,
            },
        )
