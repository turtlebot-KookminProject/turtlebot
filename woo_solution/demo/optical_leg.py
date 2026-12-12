"""Expected forward-camera coverage on the first four metres of a candidate route."""
import math
import numpy as np
from osp_tb4.core import cells_to_world

MAX_CREDIT_S = 8.0
LOOKAHEAD_M = 4.0


def optical_options(node, phase, grid, res, origin):
    gain = leg_model(node, phase, grid, res, origin)
    return {} if gain is None else {"optical_gain": gain}


def leg_model(node, phase, grid, res, origin):
    mode = getattr(node, "optical_leg_mode", "off")
    if mode not in ("coverage", "coverage_frontiers") or (phase == "frontier" and mode != "coverage_frontiers"):
        return None
    if node.target_count - sum(bool(t["confirmed"]) for t in node.tracks.values()) != 1:
        return None
    paired = getattr(getattr(node, "corner_route", None), "rgb", {})
    now = node.now()
    if not any(0 <= now - (sec + ns * 1e-9) <= 1. for sec, ns, frame in paired if frame):
        return None
    k = node.camera_k
    if k is None or not node.camera_width_px or not node.camera_height_px or node._seen_cam_xy is None:
        return None
    if not (math.isfinite(k[0, 0]) and k[0, 0] > 0 and 0 < k[0, 2] < node.camera_width_px):
        return None
    half = min(node.scan_half_fov(), math.radians(22))
    far = min(node.readable_range, node.moving_range, 2.30)
    if not (0 < half < math.pi / 2 and .55 < far <= 2.30):
        return None

    def gain(path):
        last = getattr(node, "_face_last", None)
        try:
            return forward_cells(path, node.visibility, grid, res, origin, half, far)
        except (ValueError, IndexError, ArithmeticError):
            # A changing map or malformed observation invalidates this comparison.
            return math.nan
        finally:
            node._face_last = last

    return gain


def path_prefix(predecessor, start_id, end_id, cells, row0, col0, res, origin):
    """Trace a native-resolution, footprint-clear path in map coordinates."""
    reverse = [end_id]
    while reverse[-1] != start_id:
        parent = int(predecessor[reverse[-1]])
        if parent < 0 or len(reverse) >= len(cells):
            return None
        reverse.append(parent)
    ids = reverse[::-1][:math.ceil(LOOKAHEAD_M / res) + 2]
    rows, cols = cells[ids].T
    return cells_to_world(rows + row0, cols + col0, res, origin)


def forward_cells(path, vis, grid, res, origin, half, far):
    """Count each novel map cell once across straight, forward-facing camera samples."""
    if len(path) < 2:
        return 0
    lengths = np.r_[0., np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    found = set()
    for distance in (.65, 1.60, 2.55, 3.50):
        if distance + .25 > lengths[-1]:
            break
        offsets = [distance - .25, distance, distance + .25]
        before, xy, after = np.column_stack([np.interp(offsets, lengths, axis) for axis in path.T])
        first, last = xy - before, after - xy
        norm = np.linalg.norm(first) * np.linalg.norm(last)
        if norm < .01 or np.dot(first, last) < math.cos(math.radians(25)) * norm:
            continue
        heading = math.atan2(after[1] - before[1], after[0] - before[0])
        angles, points = vis.surfaces(grid, res, origin, xy)
        if not len(points):
            continue
        novel = vis.novel_mask(points)  # face-aware wrapper uses this exact array identity
        ranges = np.linalg.norm(points[:, :2] - xy, axis=1)
        inside = (np.cos(angles - heading) >= math.cos(half)) & (ranges >= .55) & (ranges <= far)
        keys = np.floor(points[novel & inside, :2] / vis.cell_size).astype(int)
        found.update(map(tuple, keys))
    return len(found)
