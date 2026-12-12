"""Plan a camera heading for an existing sector request or direct coverage endpoint."""
import math

import numpy as np

from camera_framing import CAM_BACK, CAM_Z
from osp_tb4.core import VisibilityPlanner, world_to_cell
from sweep_planner import wrap

FLOOR = .60
MIN_COS = .50
MAX_SHIFT = math.pi / 2
MARGIN_PX = 6.
RECEIPT_LIMIT = 128


class NearSector:
    def __init__(self, enabled, record):
        self.enabled = enabled
        self.record = record
        self.decisions = 0
        self.dispatch = None

    @staticmethod
    def settings():
        return dict(near_sector_floor_m=FLOOR, near_sector_min_normal_cos=MIN_COS,
                    near_sector_max_shift_deg=90., near_sector_margin_px=MARGIN_PX,
                    near_sector_receipt_limit=RECEIPT_LIMIT)

    def choose(self, node, grid, xy, yaw, half, far, incumbent, context):
        """Keep later native sectors and every far ray in the first native footprint."""
        xy = np.asarray(xy, float)
        base = incumbent[0] if incumbent else yaw
        first = None if not incumbent and context == 'sector' else float(base)
        near_angles = distances = np.array([])
        proposed = first
        gain = 0
        calibrated = self._calibrated(node)
        minimum = node.seen_min_distance() if calibrated else math.inf
        cutoff = (node._novel_min_distance() if (calibrated and hasattr(node, '_novel_min_distance')) else (minimum if node.face_views else max(1.71, minimum)))
        reason = 'priority'
        if (node.started is not None and not node.finished and node.rec is None
                and not node.perimeter_scan and not node.force_scan
                and not (node.goal or node.pending)
                and sum(t['confirmed'] for t in node.tracks.values()) < node.target_count
                and not any(not t['confirmed'] and t['stamps'] and node.now()-t['stamps'][-1] < 2
                            for t in node.tracks.values())):
            if node.started + node.limit - node.now() <= 25. + node.scan_dwell:
                reason = 'deadline'
            elif calibrated and math.isfinite(cutoff):
                near_angles, distances = self._rays(node, grid, xy, cutoff)
                proposed, gain = self._rank(node, yaw, half, far, first, near_angles, distances)
                reason = 'gain' if gain else 'no_additional_framed_rays' if len(near_angles) else 'no_eligible_rays'
            else:
                reason = 'calibration'
        chosen = proposed if self.enabled else first
        selected = ([chosen] + incumbent[1:]) if chosen is not None else []
        self.decisions += 1
        seq = None
        if self.record and self.decisions <= RECEIPT_LIMIT:
            seq = self.decisions
            node.event('near_sector_decision', seq=seq, context=context, xy=xy.tolist(),
                       input_yaw=float(yaw), half_rad=float(half), enabled=self.enabled,
                       map_version=int(node.map_version), cutoff_m=cutoff if math.isfinite(cutoff) else None,
                       near_rays=[[round(float(a), 6), round(float(r), 4)] for a,r in zip(near_angles,distances)],
                       native_rays=len(far), native_first=first, proposal_first=proposed, chosen_first=chosen,
                       native_slots=len(incumbent), gain_rays=gain, reason=reason)
        elif self.record and self.decisions == RECEIPT_LIMIT + 1:
            node.event('near_sector_receipts_capped', limit=RECEIPT_LIMIT)
        return selected, seq

    @staticmethod
    def _calibrated(node):
        k = node.camera_k
        if k is None or not node.camera_width_px or not node.camera_height_px:
            return False
        fx, fy, cx, cy = k[0,0], k[1,1], k[0,2], k[1,2]
        return (np.all(np.isfinite(k)) and fx > 0 and fy > 0
                and min(cx, node.camera_width_px-cx, cy, node.camera_height_px-cy) > MARGIN_PX
                and node.incidence.min_edge_px > 0 and node.incidence.size > 0)

    @staticmethod
    def _rays(node, grid, xy, cutoff):
        occupancy, res, origin = grid
        raised = node.raised
        scene = raised.augment(occupancy, res, origin, key=node.map_version) if raised is not None else occupancy
        vis = node.visibility
        # Call the native first-blocker raycast before the all-heights readable wrapper.
        angles, points = VisibilityPlanner.surfaces(vis, scene, res, origin, xy)
        distances = np.linalg.norm(points-xy, axis=1)
        inside = (distances >= FLOOR) & (distances < cutoff)
        angles, points, distances = angles[inside], points[inside], distances[inside]
        if not len(points):
            return angles, distances
        novel = node._face_novel(points, xy) if node.face_bins else vis.novel_mask(points)
        inc = node.incidence
        inc.update(scene, res, origin, key=(node.map_version, getattr(raised, 'version', 0)))
        normals, known = inc.normals(points)
        # Worst incidence and range over the behind-base optical centre during a turn.
        radial = distances + CAM_BACK
        cosine = np.maximum(0., np.abs(np.sum((points-xy)*normals, axis=1))-CAM_BACK) / radial
        edge = node.camera_k[0,0] * inc.size * cosine / radial
        # A dilated raised obstacle can block the native rays. An inflation-only pixel
        # cannot introduce a new visible surface. Test the hit against measured support.
        supported = np.array([occupancy[world_to_cell(p, res, origin)] >= 65 or
                              (raised is not None and tuple(np.floor(p/raised.cell).astype(int)) in raised.cells)
                              for p in points])
        # The native ray starts at 0.20 m. Require the short prefix free as well.
        steps = np.arange(0., .20, res*.5)
        prefix = xy + ((points-xy)/distances[:,None])[:,None,:]*steps[None,:,None]
        delta = prefix-np.asarray(origin[:2])
        c, s = math.cos(origin[2]), math.sin(origin[2])
        cols = np.floor((c*delta[:,:,0]+s*delta[:,:,1])/res).astype(int)
        rows = np.floor((-s*delta[:,:,0]+c*delta[:,:,1])/res).astype(int)
        within = (rows>=0)&(rows<scene.shape[0])&(cols>=0)&(cols<scene.shape[1])
        values = np.full(rows.shape,-1,dtype=np.int16)
        values[within] = scene[rows[within],cols[within]]
        clear = np.all((values >= 0)&(values < 65),axis=1)
        min_cos = max(MIN_COS, float(getattr(inc, 'cos_min', 0.0)))
        keep = supported & clear & novel & known & (cosine >= min_cos) & (edge >= inc.min_edge_px)
        return angles[keep], distances[keep]

    @staticmethod
    def _rank(node, yaw, half, far, first, near, distances):
        if not len(near):
            return first, 0
        base = yaw if first is None else first
        headings = wrap(np.r_[base, yaw, near, near-half+1e-6, near+half-1e-6])
        permitted = np.abs(wrap(headings-base)) <= MAX_SHIFT
        if len(far) and first is not None:
            protected = far[np.abs(wrap(far-first)) <= half]
            permitted &= np.all(np.abs(wrap(headings[:,None]-protected)) <= half+1e-10, axis=1)
        rel = wrap(near-headings[:,None])
        k = node.camera_k
        # A partial-height opportunity. Use a conservative bounding square around the return.
        # Allow the full native framing size vertically and the native readable size horizontally.
        size = node.incidence.size
        radius = .55 * size
        z = distances*np.cos(rel) + CAM_BACK - radius
        lateral = np.abs(distances*np.sin(rel)) + radius
        hx = (min(k[0,2], node.camera_width_px-k[0,2])-MARGIN_PX)/k[0,0]
        top = (k[1,2]-MARGIN_PX)/k[1,1]
        bottom = (node.camera_height_px-k[1,2]-MARGIN_PX)/k[1,1]
        vertical = .55 * (node.size_max if node.size_agnostic else max(.19,size))
        low = np.maximum(node.seen_heights[0], CAM_Z-z*bottom+vertical)
        high = np.minimum(node.seen_heights[1], CAM_Z+z*top-vertical)
        framed = (np.abs(rel) <= half) & (z > 0) & (lateral <= z*hx) & (low <= high)
        scores = framed.sum(axis=1)
        baseline = int(scores[0]) if first is not None else 0
        best = int(scores[permitted].max()) if permitted.any() else 0
        if best <= baseline:
            return first, 0
        idx = np.argmin(np.where(permitted & (scores == best), np.abs(wrap(headings-yaw)), np.inf))
        return float(headings[idx]), best-baseline

    def request(self, node, client, goal):
        if self.dispatch is None:
            return
        if client is node.spin:
            node.event('near_sector_action', seq=self.dispatch, action='spin_request', kind=node.action_kind,
                       delta_rad=float(goal.target_yaw), allowance_s=int(goal.time_allowance.sec))
        elif client is node.nav:
            pose = goal.pose.pose
            q = pose.orientation
            node.event('near_sector_action', seq=self.dispatch, action='nav_request', kind=node.action_kind,
                       xy=[pose.position.x, pose.position.y], yaw=math.atan2(2*(q.w*q.z+q.x*q.y),
                                                                         1-2*(q.y*q.y+q.z*q.z)))
