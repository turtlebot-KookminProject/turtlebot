"""Translated looks from a learned center in local odometry. No ROS or simulator imports."""

import heapq
import math

import cv2
import numpy as np

from sensor_geometry import rot, wrap

CLEARANCE = 0.275
RES = 0.05
HALF = 112
V = 0.22
W = 0.55
DWELL = 3.0
VISIT_CAP = 105.0
MISSION_CAP = 145.0
RESERVE = 15.0
MAX_VISITS = 3


def heading(v):
    return math.atan2(v[1], v[0])


def local(pose, points):
    return (np.asarray(points) - pose[:2]) @ rot(pose[2])


def fixed(pose, points):
    return np.asarray(points) @ rot(pose[2]).T + pose[:2]


def axis_angle(scan, center):
    """Estimate the yaw of a box axis from coherent adjacent laser tangents."""
    a, b = scan.xy[:-3], scan.xy[3:]
    delta = b - a
    length = np.linalg.norm(delta, axis=1)
    good = (
        (np.linalg.norm((a + b) * 0.5 - center, axis=1) < 0.72)
        & (length > 0.018)
        & (length < 0.18)
    )
    angles = np.arctan2(delta[good, 1], delta[good, 0])
    vote = np.exp(4j * angles).sum()
    if len(angles) >= 4 and abs(vote) > 0.55 * len(angles):
        return float(np.angle(vote) / 4)
    return heading(-center)


class FreeGrid:
    """Finite adjacent beam evidence and raised depth obstacles. Positions in current base."""

    def __init__(self, scan, cloud):
        self.free = np.zeros((2 * HALF + 1, 2 * HALF + 1), bool)
        self.measured = self.free.copy()
        self.blocked = self.free.copy()
        if scan is None or cloud is None or len(cloud) < 16:
            return
        y, x = np.mgrid[-HALF : HALF + 1, -HALF : HALF + 1] * RES
        x = x - scan.origin[0]
        y = y - scan.origin[1]
        count = len(scan.ranges)
        angles = (np.arctan2(y, x) - scan.first) % (2 * np.pi)
        i = np.floor(angles / scan.inc).astype(int).clip(0, count - 1)
        j = (i + 1) % count
        reach = np.minimum(scan.ranges[i], scan.ranges[j])
        free = np.hypot(x, y) < reach - 0.018
        # A cell can be observed by a finite beam even if its center lies in a
        # missing angular bin. Rasterize measured segments, then restore all hits.
        traversed = free.astype(np.uint8)
        start = tuple((np.rint(scan.origin / RES).astype(int) + HALF).tolist())
        ends = scan.xy[np.isfinite(scan.ranges)]
        pixels = np.rint(ends / RES).astype(int) + HALF
        for px in pixels.tolist():
            cv2.line(traversed, start, tuple(px), 1, 1, cv2.LINE_8)
        free = traversed.astype(bool)
        hits = pixels[((pixels >= 0) & (pixels < 2 * HALF + 1)).all(axis=1)]
        self.blocked[hits[:, 1], hits[:, 0]] = True
        obstacles = cloud[(cloud[:, 2] > 0.04) & (cloud[:, 2] < 0.39), :2]
        ix = np.rint(obstacles / RES).astype(int) + HALF
        ix = ix[((ix >= 0) & (ix < 2 * HALF + 1)).all(axis=1)]
        self.blocked[ix[:, 1], ix[:, 0]] = True
        self.measured = free
        self.erode()

    def erode(self):
        free = self.measured & ~self.blocked
        dist = cv2.distanceTransform(
            np.pad(free.astype(np.uint8), 1), cv2.DIST_L2, cv2.DIST_MASK_PRECISE
        )[1:-1, 1:-1]
        self.free = dist * RES >= CLEARANCE + 0.025 + RES * np.sqrt(2)

    def segment(self, a, b):
        n = math.ceil(np.linalg.norm(np.subtract(b, a)) / (RES * 0.40)) + 1
        ij = np.rint(np.linspace(a, b, max(2, n)) / RES).astype(int) + HALF
        return bool(
            (ij >= 0).all()
            and (ij < 2 * HALF + 1).all()
            and self.free[ij[:, 1], ij[:, 0]].all()
        )

    def route(self, goal):
        origin = np.zeros(2)
        if self.segment(origin, goal):
            return [goal]
        start = (HALF, HALF)
        dest = tuple(np.rint(goal / RES).astype(int) + HALF)
        size = 2 * HALF + 1
        if (
            not all(0 <= v < size for v in dest)
            or not self.free[start]
            or not self.free[dest[1], dest[0]]
        ):
            return []
        # Eight-connected A*, without cutting diagonal corners.
        queue = [(0.0, 0.0, start)]
        parents = {start: None}
        costs = {start: 0.0}
        while queue:
            _, g, cell = heapq.heappop(queue)
            if g != costs[cell]:
                continue
            if cell == dest:
                break
            x, y = cell
            for dx, dy in (
                (1, 0),
                (-1, 0),
                (0, 1),
                (0, -1),
                (1, 1),
                (1, -1),
                (-1, 1),
                (-1, -1),
            ):
                nx, ny = x + dx, y + dy
                if not (0 <= nx < size and 0 <= ny < size and self.free[ny, nx]):
                    continue
                if dx and dy and not (self.free[y, nx] and self.free[ny, x]):
                    continue
                step = g + math.hypot(dx, dy)
                if step >= costs.get((nx, ny), math.inf):
                    continue
                costs[nx, ny] = step
                parents[nx, ny] = cell
                heapq.heappush(
                    queue,
                    (step + math.hypot(nx - dest[0], ny - dest[1]), step, (nx, ny)),
                )
        if dest not in parents:
            return []
        cells = []
        p = dest
        while p is not None:
            cells.append((np.array(p) - HALF) * RES)
            p = parents[p]
        points = list(reversed(cells)) + [goal]
        route = []
        i = 0
        while i < len(points) - 1:
            j = len(points) - 1
            while j > i and not self.segment(points[i], points[j]):
                j -= 1
            if j == i:
                return []
            route.append(points[j])
            i = j
        return route


class RecentGrid:
    """Fuse measured cells for 8 seconds in odometry, keeping every recent obstacle veto."""

    def __init__(self):
        self.entries = []

    def update(self, stamp, pose, scan, cloud):
        current = FreeGrid(scan, cloud)
        if scan is None or cloud is None or len(cloud) < 16:
            return current
        self.entries = [item for item in self.entries if 0 <= stamp - item[0] <= 8.0]
        if self.entries and self.entries[-1][0] == stamp:
            self.entries.pop()
        self.entries.append(
            (stamp, pose.copy(), current.measured.copy(), current.blocked.copy())
        )
        n = 2 * HALF + 1
        center = np.array([HALF, HALF])
        for _, old, seen, blocked in self.entries[:-1]:
            R = rot(old[2] - pose[2])
            offset = center - R @ center + local(pose, old[:2]) / RES
            mat = np.column_stack((R, offset))
            for src, dest in ((seen, current.measured), (blocked, current.blocked)):
                transformed = cv2.warpAffine(
                    src.astype(np.uint8), mat, (n, n), flags=cv2.INTER_NEAREST
                )
                dest |= transformed.astype(bool)
        current.erode()
        return current


def path_price(pose, points, end_yaw):
    xy = pose[:2]
    yaw = pose[2]
    cost = 0.0
    for point in points:
        delta = point - xy
        length = np.linalg.norm(delta)
        if length < 0.012:
            continue
        a = heading(delta)
        cost += 1.2 + length / V + abs(wrap(a - yaw)) / W
        xy = point
        yaw = a
    return float(cost + abs(wrap(end_yaw - yaw)) / W)


def choose(center, axis, exposures, pose, grid, trail, remaining, allow_stage):
    """Return an affordable connected path and center-facing terminal yaw in entry axes."""
    offers = []
    for sector in range(8):
        normal = axis + sector * np.pi / 4
        novelty = min(abs(wrap(normal - e)) for e in exposures)
        stage = novelty < np.deg2rad(52)
        if stage and (not allow_stage or novelty < np.deg2rad(28)):
            continue
        stop = center + np.array([np.cos(normal), np.sin(normal)])
        if np.linalg.norm(stop - pose[:2]) < 0.35:
            continue
        legs = grid.route(local(pose, stop))
        if not legs:
            continue
        path = [fixed(pose, p) for p in legs]
        yaw = heading(center - stop)
        retreat = list(reversed(trail + path[:-1]))
        price = (
            path_price(pose, path, yaw)
            + DWELL
            + path_price(np.r_[stop, yaw], retreat, 0.0)
        )
        if price + (18.0 if stage else 1.0) > remaining:
            continue
        tier = 2 if novelty >= np.deg2rad(145) else int(novelty >= np.deg2rad(70))
        key = (stage, -tier, int(sector % 2), price, -novelty, sector)
        offers.append(
            (
                key,
                dict(
                    path=path,
                    stage=bool(stage),
                    yaw=yaw,
                    normal=normal,
                    novelty=novelty,
                    roundtrip_reserve=price,
                    sector=sector,
                ),
            )
        )
    return min(offers, key=lambda item: item[0])[1] if offers else None


def inspect(port, center_base, prior_bearings, budget):
    """One visit. Port supplies relative odometry, paired scan/cloud and guarded motion.

    turn(rad) and advance(m) return success after measured motion; False stops a leg.
    mark_dwell() records acquisition start for the offline port; live ports must actually
    stop and acquire during the dwell. Port must enforce its own live safety/time guards.
    """
    center = np.asarray(center_base, float)[:2]
    pose = port.pose()
    if np.linalg.norm(pose) > 0.001:
        raise ValueError("start a new port frame at the acquisition base pose")
    scan, cloud = port.sample()
    if scan is None:
        return dict(selected=False, spent=0.0, rejoined=True, views=[], events=[])
    history = RecentGrid()
    for stamp, oldpose, oldscan, oldcloud in port.recent():
        history.update(stamp, oldpose, oldscan, oldcloud)
    axis = axis_angle(scan, center)
    exposures = [heading(-center), *prior_bearings]
    trail = [np.zeros(2)]
    spent = 0.0
    events = []
    views = []
    selected = False

    def turn(yaw):
        nonlocal spent
        delta = wrap(yaw - port.pose()[2])
        if abs(delta) < 0.002:
            return True
        if spent + abs(delta) / W > budget:
            return False
        spent += abs(delta) / W
        return port.turn(delta)

    def drive(dest):
        nonlocal spent
        pose = port.pose()
        delta = dest - pose[:2]
        dist = np.linalg.norm(delta)
        if dist < 0.012:
            return "arrived"
        if spent + 1.2 > budget:
            return "budget"
        spent += 1.2
        if not turn(heading(delta)):
            return "turn_veto"
        for _ in range(math.ceil(dist / 0.22) + 3):
            pose = port.pose()
            distance = np.linalg.norm(dest - pose[:2])
            if distance <= 0.012:
                return "arrived"
            if not turn(heading(dest - pose[:2])):
                return "turn_veto"
            step = min(distance, 0.22)
            if spent + step / V > budget:
                return "budget"
            s, c = port.sample()
            if not history.update(spent, port.pose(), s, c).segment(
                [0.0, 0.0], [step, 0.0]
            ):
                return "live_clearance"
            spent += step / V
            if not port.advance(step):
                return "motion_veto"
        return "odom_tolerance"

    staged = False
    for _ in range(3):
        if len(views) >= 2:
            break
        pose = port.pose()
        scan, cloud = port.sample()
        action = choose(
            center,
            axis,
            exposures,
            pose,
            history.update(spent, pose, scan, cloud),
            trail,
            budget - spent,
            not staged and not views,
        )
        if action is None:
            events.append(
                dict(kind="select", result="no_affordable_connected_unseen_view")
            )
            break
        selected = True
        events.append(dict(kind="selection", **action))
        for dest in action["path"]:
            reason = drive(dest)
            if np.linalg.norm(port.pose()[:2] - trail[-1]) > 0.012:
                trail.append(port.pose()[:2].copy())
            events.append(dict(kind="out", result=reason, elapsed=spent))
            if reason != "arrived":
                break
        if reason != "arrived" or not turn(action["yaw"]):
            break
        if action["stage"]:
            staged = True
            continue
        if spent + DWELL > budget:
            break
        _, cloud = port.sample()
        relative = local(port.pose(), center)
        in_box = (
            (np.linalg.norm(cloud[:, :2] - relative, axis=1) < 0.78)
            & (cloud[:, 2] > 0.075)
            & (cloud[:, 2] < 0.95)
        )
        view = dict(
            elapsed=spent,
            pose_odom=port.pose().copy(),
            sector=action["sector"],
            novelty_deg=float(np.rad2deg(action["novelty"])),
            depth_support=int(in_box.sum()),
        )
        port.mark_dwell()
        views.append(view)
        spent += DWELL
        exposures.append(heading(port.pose()[:2] - center))
        if in_box.sum() < 12:
            break
    returned = True
    for dest in reversed(trail[:-1]):
        reason = drive(dest)
        events.append(dict(kind="return", result=reason, elapsed=spent))
        if reason != "arrived":
            returned = False
            break
    if returned:
        returned = turn(0.0)
    rejoined = bool(
        returned
        and np.linalg.norm(port.pose()[:2]) <= 0.12
        and abs(wrap(port.pose()[2])) <= 0.12
    )
    return dict(
        selected=selected,
        spent=float(spent),
        rejoined=rejoined,
        views=views,
        events=events,
    )
