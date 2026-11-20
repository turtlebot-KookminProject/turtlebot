"""Sensor geometry, view evidence and bounded scheduling for furniture-end looks."""

import math
from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from scipy.spatial import ConvexHull, cKDTree

from camera_framing import CAM_BACK, CAM_Z, decode_band


MIN_WIDTH, MAX_WIDTH, MAX_LENGTH = .30, 1.40, 4.20
MIN_PANEL_SPAN = .50  # reject narrow detached chair backs with no furniture footprint
HEAD_ON = math.cos(math.radians(27))  # the planned +/-25 degrees plus tolerance
DWELL_MIN = .8


@dataclass(frozen=True)
class End:
    xy: tuple
    normal: tuple
    height: float
    sensor: str

    @property
    def tangent(self):
        nx, ny = self.normal
        return np.array([-ny, nx, 0.])

    @property
    def centre(self):
        return np.array((*self.xy, self.height))


@dataclass(eq=False)
class EndRecord:
    id: int
    end: End
    attempted: bool = False
    completed: str = ""
    first_stamp: float = -math.inf
    last_stamp: float = -math.inf


@dataclass(frozen=True)
class Look:
    record: EndRecord
    xy: tuple
    yaw: float
    angle: int
    phase: str
    path_m: float
    extra_sec: float
    travel_sec: float


def _grid_cells(points, resolution, origin):
    dx, dy = (np.asarray(points) - origin[:2]).T
    sn, cs = math.sin(origin[2]), math.cos(origin[2])
    return np.floor(np.column_stack((-sn*dx + cs*dy, cs*dx + sn*dy)) / resolution).astype(int)


def _inside(cells, shape):
    return ((cells >= 0) & (cells < shape)).all(axis=1)


def _world_cells(cells, resolution, origin):
    y, x = ((cells + .5) * resolution).T
    sn, cs = math.sin(origin[2]), math.cos(origin[2])
    return np.column_stack((cs*x - sn*y, sn*x + cs*y)) + origin[:2]


def _axes(points, cell):
    """Minimum-area rectangular bounds of the measured support, including thin strips."""
    centred = points - points.mean(axis=0)
    _, s, basis = np.linalg.svd(centred, full_matrices=False)
    axes = basis[:1]
    if s[1] > 1e-6:
        hull = points[ConvexHull(points).vertices]
        edges = np.roll(hull, -1, axis=0) - hull
        axes = edges / np.linalg.norm(edges, axis=1)[:, None]
        points = hull
    across = np.column_stack((-axes[:, 1], axes[:, 0]))
    lengths, widths = np.ptp(points @ axes.T, axis=0), np.ptp(points @ across.T, axis=0)
    best = int(np.argmin((lengths + cell) * (widths + cell)))
    long, short = axes[best], across[best]
    return (long, short) if lengths[best] >= widths[best] else (short, long)


def _supported_span(points, width, cell):
    # Reject a diagonal/corner with a few returns at the bounding-box extreme.
    return len(points) >= 3 and np.ptp(points) >= .68 * width and (
        np.max(np.diff(np.sort(points))) <= max(.16, 3 * cell))


def _footprint_ends(points, samples, directions, cell, source):
    if len(points) < 4 or len(samples) < 3:
        return
    long, short = _axes(points, cell)
    along, across = points @ long, points @ short
    length, width = np.ptp(along), np.ptp(across)
    slab = max(.10, 1.5 * cell)
    heights = samples[:, :2]
    if source == "depth" and width <= .16 and MIN_PANEL_SPAN <= length <= MAX_WIDTH:
        # A raised end panel can be observed before any of the adjoining desktop.
        # Require a continuous strip and camera evidence for the outward side.
        side = float(np.mean(directions @ short))
        if abs(side) > .25 and _supported_span(along, length, cell):
            centre = long * (along.min() + along.max()) / 2 + short * np.median(across)
            yield End(tuple(centre), tuple(math.copysign(1., side) * short),
                      float(np.median(samples[:, 2])), source)
        return
    if not (MIN_WIDTH <= width <= MAX_WIDTH and 1.35 * width <= length <= MAX_LENGTH):
        return
    middle = (across.min() + across.max()) / 2
    for level, outward in ((along.min(), -long), (along.max(), long)):
        if not _supported_span(across[np.abs(along - level) <= slab], width, cell):
            continue
        face = ((np.abs(heights @ long - level) <= slab)
                & (np.abs(heights @ short - middle) <= .5 * width + cell))
        if np.count_nonzero(face) >= 3:
            centre = long * level + short * middle
            yield End(tuple(centre), tuple(outward), float(np.median(samples[face, 2])), source)


def _measured_edges(points, samples, directions, cell):
    """Fit an observed boundary strip even when the full furniture outline is incomplete."""
    if len(points) < 6: return
    a, b = _axes(points, cell)
    for normal, tangent in ((a,b),(-a,b),(b,a),(-b,a)):
        depth = samples[:,:2] @ normal
        use = np.flatnonzero(depth >= depth.max() - max(.075, 1.5*cell))
        along = samples[use,:2] @ tangent
        order = np.argsort(along)
        for part in np.split(order, np.flatnonzero(np.diff(along[order]) > max(.13, 2.5*cell)) + 1):
            span = np.ptp(along[part]); idx = use[part]
            if not MIN_PANEL_SPAN <= span <= MAX_LENGTH: continue
            if np.median(directions[idx] @ normal) <= .35: continue
            # Measured continuous support only: never extrapolate a missing corner.
            if len(np.unique(np.rint(along[part]/cell))) < .65*span/cell: continue
            centre = normal*np.median(depth[idx]) + tangent*(along[part].min()+along[part].max())/2
            yield End(tuple(centre),tuple(normal),float(np.median(samples[idx,2])),"depth_edge")


def detect_ends(grid, resolution, origin, xyz, directions, cell, panel_edges=False):
    """Short ends of compact attached footprints, and free-standing raised panels.

    LiDAR alone cannot supply a marker height. Depth alone alongside a LiDAR wall
    supplies no furniture evidence. A depth strip in mapped free space can supply
    an end with only one observed side.
    """
    if len(xyz) < 3:
        return []
    occupied = grid >= 65
    rc = _grid_cells(xyz[:, :2], resolution, origin)
    inside = _inside(rc, grid.shape)
    xyz, directions, rc = xyz[inside], directions[inside], rc[inside]
    if len(xyz) < 3:
        return []
    out = []
    labels, _ = ndimage.label(occupied, structure=np.ones((3, 3)))
    depth_tree = cKDTree(xyz[:, :2])
    for label, box in enumerate(ndimage.find_objects(labels), start=1):
        extent = max(s.stop - s.start for s in box) * resolution
        if not MIN_WIDTH <= extent <= MAX_LENGTH + MAX_WIDTH:
            continue
        mask = labels[box] == label
        boundary = mask & ~ndimage.binary_erosion(mask)
        cells = np.argwhere(boundary) + [s.start for s in box]
        if len(cells) < 4:
            continue
        points = _world_cells(cells, resolution, origin)
        nearby = np.unique([j for hits in depth_tree.query_ball_point(points, max(.13, 1.5 * resolution))
                            for j in hits]).astype(int)
        out.extend(_footprint_ends(points, xyz[nearby], directions[nearby], resolution, "lidar_depth"))

    free = grid[tuple(rc.T)] >= 0
    if occupied.any():
        free &= ndimage.distance_transform_edt(~occupied)[tuple(rc.T)] * resolution > .16
    xyz, directions = xyz[free], directions[free]
    if len(xyz) < 4:
        return out
    keys = np.floor(xyz[:, :2] / cell).astype(int)
    lo = keys.min(axis=0)
    keys -= lo
    raster = np.zeros(tuple(keys.max(axis=0) + 1), bool)
    raster[tuple(keys.T)] = True
    # Bridge one empty depth cell, then fit the actual returns, not the dilation.
    groups = ndimage.label(ndimage.maximum_filter(raster, size=2), structure=np.ones((3, 3)))[0]
    group = groups[tuple(keys.T)]
    for label in np.unique(group):
        use = group == label
        points = np.unique(xyz[use, :2], axis=0)
        out.extend(_footprint_ends(points, xyz[use], directions[use], cell, "depth"))
        if panel_edges:
            out.extend(_measured_edges(points, xyz[use], directions[use], cell))
    return out


class FurnitureEnds:
    """Run-local identities, geometric occlusion and measured view memory."""

    def __init__(self, size_min, size_max):
        self.size_min, self.size_max = size_min, size_max
        self.records = []
        self.census = None
        self.panel_edges = False
        self.edge_dispatches = 0
        self.current = []
        self._geometry_key = None
        self._depth_tree = None

    def refresh(self, grid, resolution, origin, raised, map_version):
        key = (map_version, raised, raised.geometry_version, grid.shape, resolution, tuple(origin))
        if key == self._geometry_key:
            return
        self._geometry_key = key
        xyz, directions = raised.geometry()
        self._depth_tree = cKDTree(xyz) if len(xyz) else None
        self.update(detect_ends(grid, resolution, origin, xyz, directions, raised.cell, self.panel_edges))

    def update(self, ends):
        self.current = []
        for end in ends:
            matches = [r for r in self.records if math.dist(r.end.xy, end.xy) <= .32
                       and np.dot(r.end.normal, end.normal) >= math.cos(math.radians(30))]
            if matches:
                record = min(matches, key=lambda r: math.dist(r.end.xy, end.xy))
                if record in self.current:
                    continue
                if math.dist(record.end.xy, end.xy) > .12 or abs(record.end.height - end.height) > .10:
                    record.first_stamp = math.inf
                record.end = end
            else:
                record = EndRecord(len(self.records) + 1, end)
                self.records.append(record)
                if self.census: self.census.detected(record)
            self.current.append(record)

    def band(self, end, cosine, k, image_height):
        return decode_band(end.height, self.size_min, self.size_max, cosine,
                           float(k[0, 0]), float(k[1, 1]), float(k[1, 2]), image_height)

    def clear(self, end, base, grid, resolution, origin):
        """Trace to three points on the end at marker height through map and depth."""
        direction = np.asarray(base) - end.xy
        distance = np.linalg.norm(direction)
        if distance <= 0:
            return False
        camera = np.array([*(base + CAM_BACK * direction / distance), CAM_Z])
        targets = end.centre + np.array([-.5, 0., .5])[:, None] * self.size_min * end.tangent
        step = min(.035, .5 * resolution)
        fractions = np.arange(0., max(0., distance - .17), step) / distance
        rays = camera + fractions[:, None, None] * (targets - camera)
        rays = rays.reshape(-1, 3)
        rc = _grid_cells(rays[:, :2], resolution, origin)
        if not _inside(rc, grid.shape).all():
            return False
        values = grid[tuple(rc.T)]
        if not ((values >= 0) & (values < 65)).all():
            return False
        return self._depth_tree is None or not np.isfinite(
            self._depth_tree.query(rays, distance_upper_bound=.085)[0]).any()

    def _in_frame(self, end, camera, axes, depth, k, reject=None):
        """Use actual optical pose, whole-square framing and current depth at the end."""
        delta = camera[:2] - end.xy
        distance = np.linalg.norm(delta)
        if distance <= 0 or distance > 5.:
            if reject: reject("distance")
            return False
        cosine = float(delta @ end.normal / distance)
        if cosine < HEAD_ON:
            if reject: reject("incidence")
            return False
        corners = end.centre + .5 * self.size_max * np.array([
            side * end.tangent + [0., 0., height] for side in (-1, 1) for height in (-1, 1)])
        probes = end.centre + .25 * self.size_min * np.array([-1., 0., 1.])[:, None] * end.tangent
        points = (np.vstack((corners, probes)) - camera) @ axes.T
        optical = points[:, 2]
        near, far = self.band(end, cosine, k, depth.shape[0])
        if not near <= optical[5] <= far or np.any(optical <= 0):
            if reject: reject("band")
            return False
        uv = (points @ k.T)[:, :2] / optical[:, None]
        if ((uv < 3) | (uv >= np.array(depth.shape[::-1]) - 3)).any():
            if reject: reject("image_bounds")
            return False
        for (u, v), z in zip(np.rint(uv[4:]).astype(int), optical[4:]):
            patch = depth[v-2:v+3, u-2:u+3]
            measured = patch[np.isfinite(patch) & (patch > 0)]
            if measured.size < 5 or abs(np.median(measured) - z) > .14:
                if reject: reject("depth_missing" if measured.size < 5 else "depth_mismatch")
                return False
        return True

    def observe(self, stamp, camera, axes, depth, k, still, *, last_motion=-math.inf,
                travelling=None, dwelling=None):
        """Return newly completed views after consecutive sharp, unoccluded depth frames."""
        records = list(self.current)
        if dwelling is not None and dwelling not in records:
            records.append(dwelling)
        for record in records:
            if record.completed or record is travelling or stamp <= record.last_stamp:
                continue
            reject = (lambda why: self.census.note(record, "dwell_" + why)) if self.census and record is dwelling else None
            if reject and (not still or stamp <= last_motion): reject("motion")
            if not still or stamp <= last_motion or not self._in_frame(record.end, camera, axes, depth, k, reject):
                record.first_stamp, record.last_stamp = math.inf, stamp
                continue
            if (record.first_stamp <= last_motion or stamp - record.last_stamp > .65
                    or not math.isfinite(record.first_stamp)):
                record.first_stamp = stamp
            record.last_stamp = stamp
            if stamp - record.first_stamp >= .25:
                record.completed = "targeted" if record is dwelling else "natural"
                yield record


def choose_look(poses, path, to_destination, direct_m, *, phase, speed, turn_speed,
                current_yaw, dwell, max_extra, remaining, census=None):
    """Pick one mapped route, charging the return to the nominal goal during detours."""
    by_end = {}
    for record, xy, yaw, angle in poses:
        distance = path(xy)
        turns = abs(math.remainder(yaw - current_yaw, 2 * math.pi)) / turn_speed
        travel = distance / speed + turns
        onward = 0. if to_destination is None else to_destination(xy)
        extra = (max(0., distance + onward - direct_m) / speed + turns + dwell
                 if math.isfinite(onward) else math.inf)
        total = travel + onward / speed + dwell
        if record.end.sensor == "depth_edge" and (travel > 12. or remaining < 150.):
            if census: census.note(record, "edge_travel_cap" if travel > 12. else "edge_too_late")
            continue
        if census:
            why = ("unreachable" if not math.isfinite(total) else "remaining" if total > remaining else
                   "detour_cap" if phase == "detour" and extra > max_extra else "admissible")
            census.note(record, why)
        if not math.isfinite(total) or total > remaining or (phase == "detour" and extra > max_extra):
            continue
        cost = extra if phase == "detour" else total
        rank = (abs(angle), cost)
        if record not in by_end or rank < by_end[record][0]:
            look = Look(record, tuple(map(float, xy)), yaw, angle, phase, distance, extra, travel)
            by_end[record] = (rank, look)
    best = min(by_end.values(), key=lambda entry: (entry[0][1], entry[1].record.id), default=None)
    if census and best:
        for _, candidate in by_end.values():
            census.note(candidate.record, "chosen" if candidate is best[1] else "lost_order")
    return None if best is None else best[1]
