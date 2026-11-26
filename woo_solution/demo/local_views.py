"""Nearby camera viewpoints that should be visited before the next LiDAR frontier.

v13 visits camera-coverage viewpoints only after every LiDAR frontier is gone.
In a large room with glass that never happens inside 600 s, and the walls next
to the start pose stay unchecked once LiDAR has mapped them in the first spin.
This ranks reachable points within `max_path` metres (geodesic, on the same
inflated safe grid the explorer uses) by how much still-unseen floor-reaching
surface the camera would see there, with the same visibility model and
gain/(1 + 0.5 * path) score as osp_tb4.core.VisibilityPlanner.goals.
"""

import numpy as np
from osp_tb4.core import cells_to_world, geodesic_field, safe_grid, sample_reachable_cells, world_to_cell
from scipy import ndimage


def _split_frontier_cells(cells: np.ndarray, resolution: float, split_span: float, depth: int = 0):
    """PCA-bisect overly wide frontier components (FUEL-style) into localized sub-frontiers."""
    if split_span <= 0.0 or depth >= 2 or len(cells) < 6:
        return [cells]
    pts = cells.astype(np.float64) * resolution
    centered = pts - pts.mean(axis=0)
    _, vecs = np.linalg.eigh(centered.T @ centered)
    proj = centered @ vecs[:, 1]
    if float(proj.max() - proj.min()) <= split_span:
        return [cells]
    med = float(np.median(proj))
    left = cells[proj <= med]
    right = cells[proj > med]
    if len(left) < 3 or len(right) < 3:
        return [cells]
    return (_split_frontier_cells(left, resolution, split_span, depth + 1)
            + _split_frontier_cells(right, resolution, split_span, depth + 1))


def frontier_goals_outside(zones, grid, resolution, origin, robot_xy, visited=(), allowed=None, memory=None, split_span=0.0):
    """osp_tb4.core.frontier_goals (v13) with blocked-zone cells made ineligible.

    v13 keeps one best cell per frontier component. Filtering that single
    representative afterwards drops the whole component even when most of it
    lies far from the zone; excluding zone cells before the per-component
    argmax keeps the best remaining cell instead. With no zones the result is
    identical to v13 (checked in smoke_blocked_autopilot.py).
    """
    reachable = safe_grid(grid, resolution, robot_xy, origin)
    path_distance = geodesic_field(reachable, resolution, origin, robot_xy)
    unknown = grid < 0
    near_unknown = ndimage.maximum_filter(unknown.astype(np.uint8), size=5) > 0
    front = reachable & near_unknown
    labels, n = ndimage.label(front, structure=np.ones((3, 3)))
    gain = ndimage.uniform_filter(unknown.astype(float), size=21)
    candidates = []
    for label in range(1, n + 1):
        comp_cells = np.argwhere(labels == label)
        if len(comp_cells) < 3:
            continue
        for cells in _split_frontier_cells(comp_cells, resolution, split_span):
            if len(cells) < 3:
                continue
            points = cells_to_world(cells[:, 0], cells[:, 1], resolution, origin)
            distances = path_distance[cells[:, 0], cells[:, 1]]
            eligible = np.isfinite(distances) & (distances >= .55)
            for v in visited:
                eligible &= np.linalg.norm(points - np.asarray(v), axis=1) >= .55
            for x, y, _, r in zones:
                eligible &= np.hypot(points[:, 0] - x, points[:, 1] - y) >= r
            if allowed is not None and np.any(eligible):
                eligible &= allowed(points)
            if not np.any(eligible):
                continue
            scores = (1 + 5 * gain[cells[:, 0], cells[:, 1]] + min(len(cells), 150) / 100.) / (1 + .45 * distances)
            if memory is not None:
                scores *= memory.weights(points)
            scores[~eligible] = -np.inf
            best = int(np.argmax(scores))
            candidates.append((float(scores[best]), points[best]))
    return [xy for _, xy in sorted(candidates, key=lambda item: item[0], reverse=True)]


def _unique_cell_count(points: np.ndarray, cell_size: float) -> int:
    if not len(points):
        return 0
    keys = np.floor(points / cell_size).astype(np.int64)
    return int(np.unique(keys[:, 0] * 1048576 + keys[:, 1]).size)


def local_camera_views(planner, grid, resolution, origin, robot, attempted=(), max_path=3.0,
                       min_gain=4, min_path=0.8, limit=3, eligible=None, memory=None):
    """Return [(score, xy, path_m, gain)] best first; empty if nothing worth a detour.

    `eligible(points) -> bool mask` (zone, blocked zones, clearance) is applied before ranking.
    """
    reachable = safe_grid(grid, resolution, robot, origin)
    path = geodesic_field(reachable, resolution, origin, robot)
    cells = sample_reachable_cells(reachable, resolution)
    if not len(cells):
        return []
    rows, cols = cells[:, 0], cells[:, 1]
    dist = path[rows, cols]
    ok = np.isfinite(dist) & (dist > min_path) & (dist <= max_path)
    points = cells_to_world(rows, cols, resolution, origin)
    for previous in attempted:
        ok &= np.linalg.norm(points - np.asarray(previous), axis=1) > .65
    if eligible is not None and ok.any():
        ok[ok] = eligible(points[ok])
    out = []
    weights = memory.weights(points[ok]) if memory is not None else np.ones(np.count_nonzero(ok))
    for xy, d, weight in zip(points[ok], dist[ok], weights):
        _, surfaces = planner.surfaces(grid, resolution, origin, xy)
        unseen = surfaces[planner.novel_mask(surfaces)] if len(surfaces) else surfaces
        if not len(unseen):
            continue
        gain = _unique_cell_count(unseen, planner.cell_size)
        if gain >= min_gain:
            out.append((weight * gain / (1. + .5 * d), np.asarray(xy, float), float(d), int(gain)))
    out.sort(key=lambda v: v[0], reverse=True)
    return out[:limit]


def marker_pull_goal(grid, resolution, origin, robot, target, blocked=None, min_gain=1.0, min_clear=0.5):
    """Reachable safe cell closest to a seen-but-unconfirmed marker.

    Returns (xy, distance_to_marker) or None when it would not bring the robot
    at least `min_gain` metres closer. Cells within `min_clear` of the marker
    are skipped (that is the marker's own surface/inflation).
    """
    reachable = safe_grid(grid, resolution, robot, origin)
    path = geodesic_field(reachable, resolution, origin, robot)
    cells = np.argwhere(reachable & np.isfinite(path))
    if not len(cells):
        return None
    points = cells_to_world(cells[:, 0], cells[:, 1], resolution, origin)
    d = np.linalg.norm(points - np.asarray(target), axis=1)
    order = np.argsort(np.where(d < min_clear, np.inf, d))
    now = float(np.linalg.norm(np.asarray(robot) - np.asarray(target)))
    for i in order[:400]:
        if not np.isfinite(d[i]) or d[i] < min_clear:
            continue
        if now - d[i] < min_gain:
            return None
        xy = points[i]
        if blocked is not None and blocked(xy):
            continue
        return np.asarray(xy, float), float(d[i])
    return None


# --- v13 goal lists with eligibility applied before the top-k cut --------------------------
# v13 VisibilityPlanner.goals returns its 5 best viewpoints and coverage_goals the 5 nearest
# points; filtering those lists afterwards (zone, blocked zones, raised objects) can leave
# nothing although eligible candidates exist. Field 2026-11-17 (practice zone): 787 viewpoints,
# 207 inside the zone, the first one ranked 280th -> no goal for the last 272 s of 600.
# With eligible=None both functions return exactly what v13 returns (test_local_views.py).

def camera_view_goals(planner, grid, resolution, origin, robot, attempted=(), eligible=None, limit=5, memory=None):
    """osp_tb4.core.VisibilityPlanner.goals with `eligible(points) -> mask` applied first."""
    reachable = safe_grid(grid, resolution, robot, origin)
    path_distance = geodesic_field(reachable, resolution, origin, robot)
    cells = sample_reachable_cells(reachable, resolution)
    rows, cols = cells[:, 0], cells[:, 1]
    points = cells_to_world(rows, cols, resolution, origin)
    if not len(points):
        return []
    distance = path_distance[rows, cols]
    ok = np.isfinite(distance) & (distance > .8)
    for previous in attempted:
        ok &= np.linalg.norm(points - np.asarray(previous), axis=1) > .65
    if eligible is not None and ok.any():
        ok[ok] = eligible(points[ok])
    candidates = []
    weights = memory.weights(points[ok]) if memory is not None else np.ones(np.count_nonzero(ok))
    for xy, dist, weight in zip(points[ok], distance[ok], weights):
        _, surfaces = planner.surfaces(grid, resolution, origin, xy)
        unseen = surfaces[planner.novel_mask(surfaces)]
        if not len(unseen):
            continue
        gain = _unique_cell_count(unseen, planner.cell_size)
        if gain >= 3:
            candidates.append((weight * gain / (1. + .5 * dist), xy))
    return [xy for _, xy in sorted(candidates, key=lambda item: item[0], reverse=True)[:limit]]


def coverage_view_goals(grid, resolution, origin, robot, observed, attempted=(), eligible=None, limit=5, memory=None):
    """osp_tb4.core.coverage_goals with `eligible(points) -> mask` applied before the nearest-k cut."""
    reachable = safe_grid(grid, resolution, robot, origin)
    cells = sample_reachable_cells(reachable, resolution, spacing=.4)
    rows, cols = cells[:, 0], cells[:, 1]
    if not len(rows):
        return []
    points = cells_to_world(rows, cols, resolution, origin)
    seen = np.array(list(observed) or [robot])
    novelty = np.min(np.linalg.norm(points[:, None, :] - seen[None, :, :], axis=2), axis=1)
    good = novelty > 2.2
    if len(attempted):
        good &= np.min(np.linalg.norm(points[:, None, :] - np.asarray(attempted)[None, :, :], axis=2), axis=1) > .65
    if eligible is not None and good.any():
        good[good] = eligible(points[good])
    points = points[good]
    if not len(points):
        return []
    distances = np.linalg.norm(points - robot, axis=1)
    if memory is not None:
        distances /= memory.weights(points)
    return list(points[np.argsort(distances)[:limit]])

def face_viewpoints(face, normal, robot, band, clear, angles=(0, -25, 25, -45, 45)):
    """Yield reachable-side base poses; clear tests sight lines against live map/depth."""
    from camera_framing import CAM_BACK
    face, normal = np.asarray(face), np.asarray(normal)
    if np.dot(normal, np.asarray(robot)-face) < 0:
        normal = -normal
    heading = np.arctan2(normal[1], normal[0])
    for angle in angles:
        rad = np.deg2rad(angle)
        near, far = band(np.cos(rad))
        if near >= far:
            continue
        dist = np.clip(1.65, near+.25*(far-near), (near+far)/2) - CAM_BACK
        xy = face + dist*np.array([np.cos(heading+rad), np.sin(heading+rad)])
        if clear(xy, face):
            yield xy, float(np.arctan2(*(face-xy)[::-1])), angle


def furniture_end_poses(memory, grid, resolution, origin, k, image_height, eligible):
    """One outward-facing group of poses per unexamined end."""
    for record in memory.current:
        if record.attempted or record.completed:
            continue
        end = record.end
        if end.sensor == "depth_edge" and memory.edge_dispatches >= 2:
            if memory.census: memory.census.note(record, "edge_quota")
            continue
        outside = np.asarray(end.xy) + end.normal
        census = getattr(memory, "census", None)
        def band(c):
            limits = memory.band(end, c, k, image_height)
            if census and limits[0] >= limits[1]: census.note(record, "empty_band")
            return limits
        def clear(xy, _):
            ok = eligible(xy)
            why = "ineligible" if not ok else "pose" if memory.clear(end, xy, grid, resolution, origin) else "occluded"
            if census: census.note(record, why)
            return why == "pose"
        for xy, yaw, angle in face_viewpoints(
                end.xy, end.normal, outside, band, clear,
                angles=(0, -25, 25)):
            yield record, xy, yaw, angle


def furniture_route_costs(grid, resolution, origin, robot, destination, clearance):
    """Cost on the same known-free, inflated component for both legs of a detour."""
    reachable = safe_grid(grid, resolution, robot, origin, clearance=clearance)

    def lookup(field, xy):
        row, col = world_to_cell(xy, resolution, origin)
        if 0 <= row < grid.shape[0] and 0 <= col < grid.shape[1]:
            return float(field[row, col])
        return float("inf")

    robot_field = geodesic_field(reachable, resolution, origin, robot)

    def from_robot(xy):
        return lookup(robot_field, xy)

    if destination is None:
        return from_robot, None, 0.
    direct = from_robot(destination)
    if not np.isfinite(direct):
        return None
    destination_field = geodesic_field(reachable, resolution, origin, destination)
    return from_robot, lambda xy: lookup(destination_field, xy), direct


def perimeter_route_costs(grid, resolution, origin, robot, route_allowed, goal_allowed):
    """Known-free routes with hard limits along the route and soft limits at the goal."""
    field = None

    def costs(points):
        nonlocal field
        out = np.full(len(points), np.inf)
        eligible = goal_allowed(points)
        if not eligible.any():
            return out
        if field is None:
            reachable = safe_grid(grid, resolution, robot, origin)
            rows, cols = np.nonzero(reachable)
            cells = cells_to_world(rows, cols, resolution, origin)
            if len(cells):
                reachable[rows, cols] = route_allowed(cells)
            field = geodesic_field(reachable, resolution, origin, robot)
        for i in np.flatnonzero(eligible):
            row, col = world_to_cell(points[i], resolution, origin)
            if 0 <= row < grid.shape[0] and 0 <= col < grid.shape[1]:
                out[i] = field[row, col]
        return out

    return costs

