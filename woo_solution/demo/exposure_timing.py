"""Estimate signed RGB-D / pose time alignment from relative motion of repeated tags."""
from collections import deque
import math

import numpy as np
from scipy.spatial.transform import Rotation


STEP_MS = 20
OFFSETS_MS = tuple(range(-200, 201, STEP_MS))
ZERO = OFFSETS_MS.index(0)


class RelativeTiming:
    """Two disjoint batches must identify the same interior, causal delay."""
    def __init__(self):
        self.previous = {}
        self.losses = []
        self.proposal = None
        self.lock_ms = None
        self.last_batch = None
        self.state = "collecting"

    def observe(self, marker, stamp, points):
        points = np.asarray(points, dtype=float)
        if points.shape != (len(OFFSETS_MS), 3) or not np.isfinite(points).all():
            return
        self.previous = {k: v for k, v in self.previous.items() if 0 <= stamp-v[0] <= 2.3}
        prior = self.previous.get(marker)
        if prior is not None and stamp-prior[0] < .25:
            return
        self.previous[marker] = (stamp, points)
        if prior is None:
            return
        delta = points - prior[1]
        # Constant velocity and pure unchanging twist may move the camera
        # substantially without identifying exposure time. Require the pair's
        # relative displacement to depend on the candidate offset.
        if np.linalg.norm(delta[-1]-delta[0]) < .035 or np.linalg.norm(delta[ZERO]) > .35:
            return
        self.previous.pop(marker)
        self.losses.append(np.linalg.norm(delta, axis=1))
        if len(self.losses) < 5:
            return
        cost = np.median(self.losses, axis=0)
        self.losses.clear()
        best = int(np.argmin(cost))
        offset = OFFSETS_MS[best]
        rival = min(c for i, c in enumerate(cost) if abs(i-best) >= 2)
        self.last_batch = dict(stamp=stamp, best_ms=offset, error_m=float(cost[best]),
                               zero_m=float(cost[ZERO]), separation_m=float(rival-cost[best]))
        strong = (0 < best < len(cost)-1 and cost[best] <= .035
                  and rival-cost[best] >= .0015)
        supported = (strong and offset < 0 and cost[ZERO]-cost[best] >= .006
                     and cost[best] <= .70*cost[ZERO])
        if not supported:
            self.proposal = None
            # A new informative batch inconsistent with the lock withdraws it.
            if self.lock_ms is not None:
                self.lock_ms = None
            self.state = "ambiguous_or_noncausal"
        elif self.lock_ms is not None and abs(offset-self.lock_ms) <= STEP_MS:
            self.state = "locked"
        elif self.proposal is not None and abs(offset-self.proposal) <= STEP_MS:
            self.lock_ms = offset
            self.proposal = None
            self.state = "locked"
        else:
            self.lock_ms = None
            self.proposal = offset
            self.state = "validating"


def ns(stamp):
    return stamp.sec * 1_000_000_000 + stamp.nanosec


def rigid(translation, quaternion):
    t, q = np.asarray(translation, dtype=float), np.asarray(quaternion, dtype=float)
    if (t.shape != (3,) or q.shape != (4,) or not np.isfinite(t).all()
            or not np.isfinite(q).all() or abs(np.linalg.norm(q)-1) > .001):
        raise ValueError("invalid rigid transform")
    return t, Rotation.from_quat(q)


def exact_pose(msg, parent, child, stamp):
    if (msg.header.frame_id != parent or msg.child_frame_id != child or stamp <= 0
            or ns(msg.header.stamp) != stamp):
        raise ValueError("missing exact stamped transform")
    t, q = msg.transform.translation, msg.transform.rotation
    return rigid([t.x, t.y, t.z], [q.x, q.y, q.z, q.w])


def encode_pose(pose):
    return [pose[0].tolist(), pose[1].as_quat().tolist()]


class ExposureTiming:
    def __init__(self, mode):
        if mode not in ("observe", "correct"):
            raise ValueError("unknown exposure timing mode")
        self.mode = mode
        self.frame = None
        self.clock = None
        self.fit = RelativeTiming()
        self.pending = deque(maxlen=24)
        self.sampled = {}
        self.last_stamp = None
        self.last_evidence = None

    def _reset(self, frame):
        self.frame = frame
        self.pending.clear()
        self.sampled.clear()
        self.fit = RelativeTiming()
        self.last_stamp = self.last_evidence = None

    def _train(self, now, lookup):
        # Mature positive hypotheses before fitting. Never request future TF.
        while self.pending and now-self.pending[0][1] >= 240_000_000:
            marker, stamp, optical = self.pending.popleft()
            if now-stamp > 3_000_000_000:
                continue
            try:
                points = []
                for ms in OFFSETS_MS:
                    t, r = lookup("odom", self.frame, stamp+ms*1_000_000)
                    points.append(t+r.apply(optical))
            except (LookupError, ValueError):
                continue
            batch = self.fit.last_batch
            self.fit.observe(marker, stamp*1e-9, points)
            if self.fit.last_batch is not batch and self.fit.state == "locked":
                self.last_evidence = now

    def observation(self, marker, stamp, now, meta, odom_xyz, nominal_map, map_exact, lookup):
        """Return an optional (map point, map normal) and an auditable decision."""
        rec = dict(id=marker, header_ns=stamp, processing_ns=now, mode=self.mode,
                   nominal_map_exact=map_exact, nominal_odom_xyz=list(odom_xyz))
        source = meta.get("exposure") if isinstance(meta, dict) else None
        if not isinstance(source, dict):
            rec["reason"] = "missing_source"
            return None, rec
        rec["source"] = source
        frame = source.get("frame")
        arrival = source.get("arrival_s")
        if self.clock is not None and now < self.clock:
            self._reset(None)
        self.clock = now
        if (not isinstance(frame, str) or not frame or source.get("rgb_ns") != stamp
                or source.get("depth_ns") != stamp or source.get("camera_tf_ns") != stamp
                or source.get("camera_tf_exact") is not True or not map_exact
                or not 0 <= now-stamp <= 500_000_000
                or not isinstance(arrival, (int, float)) or not math.isfinite(arrival)
                or not stamp-1_000 <= round(arrival*1e9) <= now+1_000):
            rec["reason"] = "stale_or_unverified_tf"
            return None, rec
        if frame != self.frame or (self.last_evidence is not None and now-self.last_evidence > 120_000_000_000):
            self._reset(frame)
        if self.last_stamp is not None and stamp < self.last_stamp:
            rec["reason"] = "out_of_order"
            return None, rec
        self.last_stamp = stamp
        try:
            point = np.asarray(source["xyz"], float)
            normal = np.asarray(source["normal"], float)
            if (point.shape != (3,) or normal.shape != (3,) or not np.isfinite(point).all()
                    or not np.isfinite(normal).all() or not .15 < point[2] < 10.
                    or abs(np.linalg.norm(normal)-1.) > .02):
                raise ValueError("invalid optical sample")
            optical_t, optical_r = rigid(*source["odom_camera"])
            if np.linalg.norm(optical_t+optical_r.apply(point)-odom_xyz) > .003:
                raise ValueError("detector transform mismatch")
            valid = float(meta["minimum_edge_px"]) >= 21 and int(meta["quiet_sides"]) >= 3
        except (KeyError, TypeError, ValueError):
            rec["reason"] = "invalid_observation"
            return None, rec
        rec["nominal_map_odom"] = encode_pose(nominal_map)
        self._train(now, lookup)
        rec.update(state=self.fit.state, lock_ms=self.fit.lock_ms, batch=self.fit.last_batch)
        if not valid:
            rec["reason"] = "provisional"
            return None, rec
        if stamp-self.sampled.get(marker, -10**18) >= 300_000_000:
            self.sampled = {k:v for k,v in self.sampled.items() if stamp-v < 3_000_000_000}
            self.pending.append((marker, stamp, point))
            self.sampled[marker] = stamp
        if self.fit.lock_ms is None:
            rec["reason"] = "unlocked"
            return None, rec
        effective = stamp+self.fit.lock_ms*1_000_000
        try:
            ot, ort = lookup("odom", frame, effective)
            mt, mrt = lookup("map", "odom", effective)
        except (LookupError, ValueError):
            rec["reason"] = "effective_tf_unavailable"
            return None, rec
        corrected_odom = ot + ort.apply(point)
        corrected = mt + mrt.apply(corrected_odom)
        nominal_t, nominal_r = nominal_map
        # Keep the baseline sample across a localization jump. Relative sensor
        # motion alone cannot distinguish an exposure change from a map reset.
        jump = np.linalg.norm(corrected-(nominal_t+nominal_r.apply(corrected_odom)))
        rotation_change = (nominal_r.inv()*mrt).magnitude()
        displacement = np.linalg.norm(corrected_odom-odom_xyz)
        rec.update(effective_ns=effective, effective_odom_camera=encode_pose((ot,ort)),
                   effective_map_odom=encode_pose((mt,mrt)), map_change_m=float(jump),
                   map_change_rad=float(rotation_change), odom_shift_m=float(displacement),
                   effective_odom_xyz=corrected_odom.tolist(),
                   proposed_map_xyz=corrected.tolist())
        if jump > .04 or rotation_change > math.radians(3) or displacement > .25:
            rec["reason"] = "transform_discontinuity"
            return None, rec
        if self.mode == "observe":
            rec["reason"] = "observed"
            return None, rec
        rec["reason"] = "applied"
        return (corrected, mrt.apply(ort.apply(normal))), rec
