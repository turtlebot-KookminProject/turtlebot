"""Wide first, close second. Both memories receive real depth from mission start."""
import math
import numpy as np
from osp_tb4.core import VisibilityPlanner
from view_incidence import ViewIncidence


class Tiers:
    def __init__(self, node, switch_s, clearance=0., all_tiers=False, path_check=False, starve_s=0., max_z=0., soft=False, probe_limit=2):
        if not math.isfinite(clearance) or clearance < 0:
            raise ValueError("tier1_raised_clearance_m must be finite and nonnegative")
        if not math.isfinite(starve_s) or starve_s < 0:
            raise ValueError('raised_clearance_starve_s must be finite and nonnegative')
        self.starve_s = starve_s
        # Traced on 10/10 timed-out T1 runs (P9, P12, P13): the wide phase did not finish, the clearance filter had
        # rejected every remaining wide candidate from where the robot stood, and the code switched tiers for good.
        # soft: in that case take one close-range goal and keep the wide phase alive.
        self.soft, self._blocked = bool(soft), False
        self.probe_limit = max(1, int(probe_limit))
        if not math.isfinite(max_z) or max_z < 0:
            raise ValueError('raised_clearance_max_z must be finite and nonnegative')
        # >0: only depth voxels at robot-body height count (desk tops ~0.75 m starved tier 2 in P10)
        self.max_z = float(max_z)
        self.blocked_since = self.checked_goal = None
        self.next_probe = -math.inf
        self.probe = None
        if clearance and path_check:
            from clearance_path import PlannerProbe
            self.probe = PlannerProbe(node)
        self.clearance = clearance
        self.all_tiers = bool(all_tiers)  # P9: 1 of 3 remaining locker contacts was a tier-2 coverage hop
        self._cell_version, self._centres = None, None
        if not node.seen_size_m > 0 or not math.isfinite(switch_s) or switch_s < 0:
            raise ValueError('tiered_seen requires seen_size_m > 0 and finite nonnegative tiered_switch_s')
        self.switch_s = switch_s
        self.tier, self.switch_at, self.report_at = 1, None, -math.inf
        self.count = [0, 0]  # eligible poses returned on actual planning calls, not unique cells
        self.big = VisibilityPlanner(node.visibility.cell_size, node.visibility.max_range)
        self.inc = ViewIncidence(
            node.seen_edge,
            node.size_min,
            max_incidence_deg=getattr(node, 'seen_max_incidence_deg', 90.0),
            unknown_normal_cos=getattr(node, 'seen_unknown_normal_cos', 0.0),
            hybrid_normal=getattr(node, 'seen_hybrid_normal', False),
        )
        self.inc.require_normal = node.size_agnostic or node.face_views
        surfaces = self.big.surfaces
        observe = self.big.observe_points

        def wide_surfaces(grid, res, origin, robot):
            scene = node.raised.augment(grid, res, origin, key=node.map_version) if node.raised is not None else grid
            angles, pts = surfaces(scene, res, origin, robot)
            if not len(pts) or self.inc.min_edge_px <= 0:
                return angles, pts
            self.inc.update(scene, res, origin, key=(node.map_version, getattr(node.raised, 'version', 0)))
            keep = self.inc.keep(pts, robot) & (np.linalg.norm(pts-robot, axis=1) >= node.seen_min_distance()-.05)
            return angles[keep], pts[keep]

        def wide_observe(pts):
            pts = np.asarray(pts)
            if getattr(node, 'seen_height_gate_enabled', False) and len(pts) and pts.ndim == 2 and pts.shape[1] >= 3:
                z_lo, z_hi = getattr(node, 'seen_heights', (0.15, 0.77))
                pts = pts[(pts[:, 2] >= max(0.05, float(z_lo) - 0.08)) & (pts[:, 2] <= float(z_hi) + 0.03)]
            t1_match = bool(getattr(node, 'tier1_match_camera_range', False))
            if t1_match and len(pts) and getattr(node, '_seen_cam_xy', None) is not None:
                pts = pts[np.linalg.norm(pts[:, :2] - node._seen_cam_xy, axis=1) <= float(self.big.max_range)]
            if len(pts) and self.inc.min_edge_px > 0:
                origin = node._seen_cam_xy
                if origin is None:
                    return
                if getattr(self.inc, 'hybrid_normal', False) and getattr(node, 'map_msg', None) is not None:
                    g_map, res_map, orig_map = node.grid_info()
                    scene_map = node.raised.augment(g_map, res_map, orig_map, key=node.map_version) if node.raised is not None else g_map
                    self.inc.update(scene_map, res_map, orig_map, key=(node.map_version, getattr(node.raised, 'version', 0)))
                pts = pts[self.inc.keep(pts[:, :2], origin) & (np.linalg.norm(pts[:, :2]-origin, axis=1) >= node.seen_min_distance())]
            if (t1_match and getattr(node, 'face_bins', 0) > 0 and len(pts)
                    and callable(getattr(node, '_face_observe', None))
                    and getattr(node, 'seen_face_t1', None) is not None):
                node._face_observe(
                    pts,
                    node._seen_cam_xy if self.inc.min_edge_px > 0 else None,
                    seen_face=node.seen_face_t1,
                    inc=self.inc,
                )
            observe(pts)

        self.big.surfaces, self.big.observe_points = wide_surfaces, wide_observe

    def project(self, node, msg, still, callback):
        # The base projector uses optical z (not XY distance) and throttles by stamp.
        # Reuse it exactly, leaving the close frame's throttle and calibration intact.
        vis, last, far = node.visibility, node.last_depth, self.big.max_range
        try:
            if not still:
                self.big.max_range = node.moving_range
            node.visibility = self.big
            callback(msg)
        finally:
            node.visibility, node.last_depth, self.big.max_range = vis, last, far

    def switch(self, node, elapsed, reason):
        if self.tier == 1:
            self.tier, self.switch_at = 2, elapsed
            node.event('tiered_switch', tier=2, elapsed_s=elapsed, reason=reason)

    def tick(self, node, elapsed):
        if elapsed >= self.switch_s:
            self.switch(node, elapsed, 'time')
        if elapsed-self.report_at >= 30:
            self.report_at = elapsed
            node.event('tiered_stats', tier=self.tier, candidates_t1=self.count[0], candidates_t2=self.count[1],
                       switch_s=self.switch_at, wide_cells=len(self.big.seen), close_cells=len(node.visibility.seen))

    def safe_hops(self, node, robot, poses, key=lambda p: p, *, summary=None):
        # Check the chord, not a Nav2 path. Inflate by half a cell diagonal
        # so even corners of confirmed raised cells are covered.
        if (self.tier != 1 and not self.all_tiers) or not self.clearance or not len(poses) or node.raised is None:
            return poses
        layer = node.raised
        self._centres = self._obstacles(layer)
        if not len(self._centres):
            return poses
        start = np.asarray(robot, float)[:2]
        delta = self._centres - start
        r2 = (self.clearance + layer.cell / math.sqrt(2)) ** 2
        kept = []
        for pose in poses:
            v = np.asarray(key(pose), float)[:2] - start
            if (getattr(node, "flex_hop_bounds", False) and len(poses) == 1 and len(delta) >= 256
                    and len(node.trail.points) >= 5):
                # The hub planner probes one chord at a time. No centre outside its
                # padded bounding box can hit. Keep the full set for path validation.
                pad = math.sqrt(r2) + 1e-6
                x, y = delta.T
                delta = delta[(x >= min(0., v[0]) - pad) & (x <= max(0., v[0]) + pad)
                              & (y >= min(0., v[1]) - pad) & (y <= max(0., v[1]) + pad)]
            vv = v @ v
            t = np.clip((delta[:,0]*v[0]+delta[:,1]*v[1])/vv, 0, 1) if vv else np.zeros(len(delta))
            diff = delta - t[:,None]*v
            if not np.any(np.einsum('ij,ij->i', diff, diff) <= r2):
                kept.append(pose)
        if summary is not None:
            summary["checked"] += len(poses)
            summary["rejected"] += len(poses) - len(kept)
            summary["kept"] += len(kept)
        elif len(kept) < len(poses):
            node.event('tier1_hop_filter', rejected=len(poses)-len(kept), kept=len(kept))
        if not kept and self.tier == 1:
            self._blocked = True
        if not (self.probe or self.starve_s):
            return kept
        if kept:
            self.blocked_since = None
            return kept
        now = node.now()
        if self.blocked_since is None:
            self.blocked_since = now
        if self.probe and now >= self.next_probe:
            from clearance_path import validate
            self.next_probe = now + 3.
            for pose in poses[:self.probe_limit]:  # lists already ranked by their own planners
                goal = tuple(map(float, key(pose)[:2]))
                path = self.probe(start, goal)
                ok, dist, reason = validate(path, start, goal, node.grid_info(), self._centres,
                                            layer.cell, self.clearance)
                node.event('clearance_path_check', checked=1, accepted=int(ok), min_clearance_m=dist,
                           x=goal[0], y=goal[1], reason=reason, tier=self.tier)
                if ok:
                    if summary is not None:
                        summary["probed_accepted"] += 1
                    self.checked_goal, self.blocked_since = goal, None
                    return [pose]
        if self.starve_s and now - self.blocked_since >= self.starve_s:
            node.event('clearance_starve_fallback', elapsed_s=now-self.blocked_since, tier=self.tier,
                       x=float(key(poses[0])[0]), y=float(key(poses[0])[1]))
            self.blocked_since = None
            return poses[:1]
        return kept

    def hop_clear(self, node, robot, xy):
        """Side-effect-free twin of the `safe_hops` chord test for one goal (v11a.13 F1r ranking).

        True iff the filter does not apply or the straight chord robot -> xy keeps the clearance from every
        confirmed raised cell. No events, no `_blocked` / `blocked_since` / probe state, and never the probe
        or starvation fallbacks, so it can only be stricter than `safe_hops`. `_obstacles` may refresh its
        geometry memo, which depends only on the layer version."""
        if (self.tier != 1 and not self.all_tiers) or not self.clearance or node.raised is None:
            return True
        layer = node.raised
        centres = self._obstacles(layer)
        if not len(centres):
            return True
        start = np.asarray(robot, float)[:2]
        delta = centres - start
        r2 = (self.clearance + layer.cell / math.sqrt(2)) ** 2
        v = np.asarray(xy, float)[:2] - start
        vv = v @ v
        t = np.clip((delta[:,0]*v[0]+delta[:,1]*v[1])/vv, 0, 1) if vv else np.zeros(len(delta))
        diff = delta - t[:,None]*v
        return not np.any(np.einsum('ij,ij->i', diff, diff) <= r2)

    def _obstacles(self, layer):
        if self.max_z > 0 and getattr(layer, '_voxels', None) is not None:
            version = ('body', layer.geometry_version)
            if self._cell_version != version:
                xyz, _ = layer.geometry()
                low = xyz[xyz[:, 2] <= self.max_z] if len(xyz) else xyz
                keys = np.unique(np.floor(low[:, :2] / layer.cell).astype(int), axis=0) if len(low) else np.zeros((0, 2))
                self._centres = (keys + .5) * layer.cell if len(keys) else np.zeros((0, 2))
                self._cell_version = version
            return self._centres
        if self._cell_version != layer.version:
            self._centres, self._cell_version = layer.world_cells(), layer.version
        return self._centres

    def consume(self, xy):
        checked = self.checked_goal == xy
        self.checked_goal = self.blocked_since = None
        return checked

    def planner(self, close):
        return self.big if self.tier == 1 else close

    def select(self, node, evaluate):
        self._blocked = False
        poses = evaluate(self.planner(node.visibility))
        self.count[self.tier-1] += len(poses)
        if self.tier == 1 and not poses and self.soft and self._blocked:
            poses = evaluate(node.visibility)  # still tier 1: the clearance filter also guards this goal
            if poses:
                self.count[1] += len(poses)
                node.event('tiered_soft_fallback', candidates=len(poses), elapsed_s=node.now()-node.started)
                return poses
        if self.tier == 1 and not poses:
            self.switch(node, node.now()-node.started, 'no_wide_viewpoint')
            poses = evaluate(node.visibility)
            self.count[1] += len(poses)
        return poses
