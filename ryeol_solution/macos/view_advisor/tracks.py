"""Causal two-tick odometry association for pricing a stationary inspection."""

import math
import numpy as np


class Tracks:
    def __init__(self):
        self.previous = []
        self.requested = []

    def update(self, t, observations, odom_pose):
        x, y, yaw = odom_pose
        c, s = math.cos(yaw), math.sin(yaw)
        R = np.array([[c, -s], [s, c]])
        current = []
        used = set()
        for ob in sorted(observations, key=lambda r: -r["score"]):
            xy = np.asarray(ob["center_base_m"][:2]) @ R.T + [x, y]
            eligible = [
                (np.linalg.norm(xy - p), i, idx)
                for i, (p, stamp, idx) in enumerate(self.previous)
                if i not in used and 0 < t - stamp <= 1.05
            ]
            best = min(eligible, default=(math.inf, -1, -1))
            ob["prior_index"] = None
            ob["offer"] = False
            if best[0] <= 0.55:
                used.add(best[1])
                ob["prior_index"] = best[2]
                if not any(np.linalg.norm(xy - p) <= 0.65 for p in self.requested):
                    ob["offer"] = True
                    self.requested.append(xy)
            ob["look_s"] = float(3 + 2 * abs(ob["bearing_rad"]) / 0.55)
            ob["odom_xy_m"] = xy.tolist()
            current.append((xy, t, ob["index"]))
        self.previous = current
