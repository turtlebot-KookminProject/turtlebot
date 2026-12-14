"""Opt-in passive camera headings and one guarded frontier insertion. No ROS actions."""
import math
from contextlib import contextmanager
from typing import NamedTuple

import numpy as np
from exposure_timing import ExposureTiming, exact_pose, rigid
from osp_tb4.core import cells_to_world, transform_point, world_to_cell
from scipy import ndimage
from scipy.sparse.csgraph import dijkstra
from tsp_planner import build_safe_graph


def _number(x):
    return type(x) in (int, float) and math.isfinite(x)


def _stamp_ns(stamp):
    return stamp.sec * 1_000_000_000 + stamp.nanosec


def _angle(delta):
    return math.remainder(delta, math.tau)


def _placement(msg):
    """Frame, origin pose, cell size and extent of one grid message."""
    info = msg.info
    p, q = info.origin.position, info.origin.orientation
    return (msg.header.frame_id, p.x, p.y, q.x, q.y, q.z, q.w, info.resolution, info.width, info.height)


class Ray(NamedTuple):
    stamp: float
    origin: tuple
    bearing: float


class PassiveBearings:
    """Keep only map-frame rays from newly accepted, exposure-stamped detections."""

    ttl = 12.
    conflict = math.radians(8) + 1e-12

    def __init__(self):
        self.rays = {}
        self.history = []
        self.quarantine = []
        self.exposure_record = None

    def discard(self, mid):
        self.rays.pop(mid, None)

    def _expire(self, now):
        self.rays = {i: r for i, r in self.rays.items() if 0 <= now - r.stamp < self.ttl}
        self.history = [(i, a, t) for i, a, t in self.history if 0 <= now - t < self.ttl]
        self.quarantine = [(a, t) for a, t in self.quarantine if 0 <= now - t < self.ttl]

    @staticmethod
    def _retired(node, mid):
        active = getattr(getattr(node, "pulls", None), "active", None)
        track = node.tracks.get(mid)
        return (not track or track.get("confirmed") or mid == getattr(node, "_inspection_id", None)
                or (active is not None and mid == active[0]))

    def accepted(self, node, batch, previous):
        now = node.now()
        self._expire(now)
        for m, meta, tf, raw, record in batch:
            track = node.tracks.get(m.id)
            if self._retired(node, m.id):
                self.discard(m.id)
                continue
            stamp = m.header.stamp
            ts = stamp.sec + stamp.nanosec * 1e-9
            p = m.pose.position
            if (not track["stamps"] or track["stamps"][-1] != ts or ts <= previous.get(m.id, -1)
                    or not np.array_equal(track["points"][-1], [p.x, p.y, p.z])):
                continue  # parent rejected the frame or it was already consumed
            try:
                if (not isinstance(meta, dict) or m.ns != "raw_aruco" or m.type != 2 or m.action != 0
                        or m.header.frame_id != "odom" or meta.get("rejected") or meta.get("reject_reason")
                        or type(m.id) is not int or not 0 < m.id < 1023 or m.id in (341, 682)
                        or not 0 <= now - ts <= .5 or not _number(meta["depth_z_m"])):
                    continue
                depth = meta["depth_z_m"]
                if 0 < depth < 3.:
                    self.discard(m.id)
                if (not 3. <= depth <= 7. or meta["quiet_zone_passed"] is not True
                        or type(meta["quiet_sides"]) is not int or not 3 <= meta["quiet_sides"] <= 4):
                    continue
                exposure = meta["exposure"]
                ns = _stamp_ns(stamp)
                nominal = exact_pose(tf, "map", "odom", ns)
                if record is None:
                    # Timing correction can be off. Run the same source checks without
                    # accumulating samples or training the node's timing model.
                    _, record = ExposureTiming("observe").observation(
                        m.id, ns, round(now * 1e9), meta, raw, nominal, True, None)
                if (record["reason"] not in ("provisional", "unlocked", "observed", "applied")
                        or record["id"] != m.id or record["header_ns"] != ns
                        or not _number(exposure["arrival_s"])
                        or not all(_number(v) for v in (*exposure["xyz"], *raw, p.x, p.y, p.z,
                                                       *exposure["odom_camera"][0], *exposure["odom_camera"][1]))
                        or abs(exposure["xyz"][2] - depth) > .003):
                    continue
                # Corrected points and camera origins must use the same exposure.
                camera_pose = exposure["odom_camera"]
                t, rot = nominal
                if record["reason"] == "applied":
                    camera_pose = record["effective_odom_camera"]
                    t, rot = rigid(*record["effective_map_odom"])
                cam, _ = rigid(*camera_pose)
                x, y, _ = t + rot.apply(cam)
                if not 2.8 <= math.hypot(p.x - x, p.y - y) <= 8.:
                    continue
            except (AttributeError, KeyError, IndexError, TypeError, ValueError, OverflowError):
                continue
            angle = math.atan2(p.y - y, p.x - x)
            if any(abs(_angle(a - angle)) <= self.conflict for a, _ in self.quarantine):
                continue
            # Consuming a yaw adjustment does not erase recent conflicting evidence.
            conflicts = [(i, a) for i, a, _ in self.history
                         if i != m.id and abs(_angle(a - angle)) <= self.conflict]
            if conflicts:
                for i, a in conflicts:
                    self.quarantine.append((a, now))
                    self.discard(i)
                self.quarantine.append((angle, now))
                self.discard(m.id)
                node.event("far_bearing_conflict_dropped", id=m.id,
                           conflicting_ids=sorted({i for i, _ in conflicts}))
            else:
                self.history.append((m.id, angle, ts))
                self.rays[m.id] = Ray(ts, (float(x), float(y)), angle)
                node.event("far_bearing_registered", id=m.id, bearing_rad=angle, stamp=ts)

    def yaw(self, node, xy, yaw):
        now = node.now()
        self._expire(now)
        for mid, ray in reversed(list(self.rays.items())):
            if self._retired(node, mid):
                self.discard(mid)
                continue
            dx, dy = xy[0] - ray.origin[0], xy[1] - ray.origin[1]
            a = ray.bearing
            delta = _angle(a - yaw)
            if (math.hypot(dx, dy) <= 2. and abs(dx * math.sin(a) - dy * math.cos(a)) <= .5
                    and 1e-6 < abs(delta) <= math.radians(25)):
                offset = max(-math.radians(5), min(math.radians(5), delta))
                self.discard(mid)
                # The one adjustment is spent. The heading it turned towards stays
                # comparable with other IDs for a full ttl from this use, not from
                # the older exposure, so a look-alike cannot turn the robot again.
                self.history = [h for h in self.history if h[:2] != (mid, a)]
                self.history.append((mid, a, now))
                node.event("far_bearing_bias_applied", id=mid, delta_rad=offset, age_s=now - ray.stamp)
                return _angle(yaw + offset)
        return yaw


class Failure(NamedTuple):
    xy: tuple
    stamp: float
    radius: float
    expiry: float


def _clearance(free, res):
    return ndimage.distance_transform_edt(np.pad(free, 1))[1:-1, 1:-1] * res - res / math.sqrt(2)


def _cost_clear(msg, path, node, local, cache):
    """Costmap in its acquisition frame. Only the global grid covers the entire route."""
    info = msg.info
    res = info.resolution
    q, p = info.origin.orientation, info.origin.position
    if (not .01 <= res <= .2 or min(info.width, info.height) <= 0
            or not abs(math.hypot(q.z, q.w) - 1) < .001 or not abs(q.x) + abs(q.y) < .001):
        return False
    if local and msg.header.frame_id == "odom":
        from rclpy.time import Time
        tf = node.tf.lookup_transform("odom", "map", Time.from_msg(msg.header.stamp))
        t, rot = tf.transform.translation, tf.transform.rotation
        path = transform_point(np.c_[path, np.zeros(len(path))], [t.x, t.y, t.z],
                               [rot.x, rot.y, rot.z, rot.w])[:, :2]
    elif msg.header.frame_id != "map":
        return False
    grid = np.asarray(msg.data).reshape(info.height, info.width)
    origin = (p.x, p.y, 2 * math.atan2(q.z, q.w))
    rows, cols = np.array([world_to_cell(pt, res, origin) for pt in path]).T
    inside = (rows >= 0) & (rows < info.height) & (cols >= 0) & (cols < info.width)
    if not inside[0] or (not local and not inside.all()):
        return False
    r, c = rows[inside], cols[inside]
    if not ((grid[r, c] >= 0) & (grid[r, c] < 65)).all():
        return False
    # A partial local window cannot certify distant cells. Do not treat its edge as a wall.
    if local not in cache:
        free = (grid >= 0) & (grid < 100)
        cache[local] = ndimage.distance_transform_edt(free) * res if local else _clearance(free, res)
    clear = cache[local]
    pad = res / math.sqrt(2) if local else 0.
    return bool(np.all(clear[r, c] >= .30 + pad) and
                (not inside[-1] or clear[r[-1], c[-1]] >= .41 + pad))


class Routes:
    """Dijkstra from the actual free start, without nearest-cell snapping or corner cuts."""

    def __init__(self, grid, res, origin, robot, clearance):
        self.grid, self.res, self.origin = grid, res, origin
        self.robot = np.asarray(robot[:2], float)
        self.start = world_to_cell(self.robot, res, origin)
        self.clear = _clearance(grid == 0, res)
        self.min_clear = max(.41, clearance)
        self.cost_clearance = {}
        self.dist = np.full(grid.shape, np.inf)
        walk = self.clear >= .30
        if self.inside(self.start) and walk[self.start]:
            self.dist, self.prev = dijkstra(
                build_safe_graph(walk, res), directed=False, indices=np.ravel_multi_index(self.start, grid.shape),
                limit=4., return_predecessors=True)
            self.dist = self.dist.reshape(grid.shape)

    def inside(self, rc):
        return 0 <= rc[0] < self.grid.shape[0] and 0 <= rc[1] < self.grid.shape[1]

    def path(self, xy):
        cell = world_to_cell(xy, self.res, self.origin)
        if not self.inside(cell) or not .55 <= self.dist[cell] <= 4.:
            return None
        centre = cells_to_world(*cell, self.res, self.origin)[0]
        if self.clear[cell] < self.min_clear + math.dist(xy, centre):
            return None
        chain = []
        at = np.ravel_multi_index(cell, self.grid.shape)
        while at >= 0:
            chain.append(at)
            at = self.prev[at]
        rows, cols = np.unravel_index(chain[::-1], self.grid.shape)
        route = cells_to_world(rows, cols, self.res, self.origin)
        route[0], route[-1] = self.robot, xy
        if np.linalg.norm(np.diff(route, axis=0), axis=1).sum() > 4.:
            return None
        return route

    def observations(self, visited, weights=None):
        """Stand back from an actual frontier, never put the goal on its unknown rim."""
        unknown = self.grid < 0
        components, _ = ndimage.label(unknown)
        large = unknown & (np.bincount(components.ravel())[components] >= 12)
        edge = (self.grid == 0) & ndimage.binary_dilation(large)
        labels, _ = ndimage.label(edge, structure=np.ones((3, 3)))
        sizes = np.bincount(labels.ravel())
        rim = edge & (sizes[labels] >= 12)
        if not rim.any():
            return
        gap, nearest = ndimage.distance_transform_edt(~rim, return_indices=True)
        ok = (self.dist >= .55) & (self.dist <= 4.) & (self.clear >= self.min_clear) & (gap * self.res <= 1.30)
        r, c = np.nonzero(ok)
        if not len(r):
            return
        pts = cells_to_world(r, c, self.res, self.origin)
        keep = np.ones(len(pts), dtype=bool)
        for pt in visited:
            keep &= np.linalg.norm(pts - np.asarray(pt)[:2], axis=1) >= .55
        # Rank by approach distance plus remaining stand-off, then check a free sight line.
        rank = self.dist[r, c] + 1.5 * gap[r, c] * self.res
        if weights is not None:
            rank /= np.maximum(weights(pts), .01)
        order = np.argsort(rank, kind="stable")
        for k in order[keep[order]][:64]:
            rc = r[k], c[k]
            goal = nearest[:, rc[0], rc[1]]
            line = np.linspace(rc, goal, int(2 * gap[rc]) + 2)
            rr, cc = np.rint(line).astype(int).T
            if np.all(self.grid[rr, cc] == 0):
                yield pts[k], int(sizes[labels[tuple(goal)]])


class _Withdrawn(Exception):
    """A proposed frontier lost its safety evidence before the request."""


class RegionGuard:
    """Only append to the ordinary frontier tour. Never clear a native block or send a goal."""

    def __init__(self):
        self.pending = []
        self.spent = []
        self.dispatching = False
        self.before_visit = None
        self.proposed = None

    def failed(self, xy, now, radius):
        failure = Failure(tuple(map(float, xy)), float(now), max(.75, float(radius)), float(now))
        if self._contains(self.spent, xy):
            return
        for i, old in enumerate(self.pending):
            if math.dist(old.xy, xy) <= max(old.radius, failure.radius):
                self.pending[i] = old._replace(stamp=now, radius=max(old.radius, failure.radius))
                return
        self.pending.append(failure)

    @staticmethod
    def _contains(areas, xy):
        return any(math.dist(a.xy, xy) <= a.radius for a in areas)

    def remember_block(self, xy, expiry, radius):
        # The native list may be relaxed by the idle watchdog. A later, shorter
        # rejection in the same area must never shorten the original deadline.
        for i, area in enumerate(self.pending):
            if math.dist(area.xy, xy) <= max(area.radius, radius):
                self.pending[i] = area._replace(expiry=max(area.expiry, expiry))

    def reserved(self, xy):
        return self._contains(self.pending, xy) or self._contains(self.spent, xy)

    def ordinary(self, points, *, mask=False):
        # A native candidate at the same location must not bypass the one-shot gate.
        if mask:
            return np.fromiter((not self.reserved(xy) for xy in points), bool, count=len(points))
        return [xy for xy in points if not self.reserved(xy)]

    def ordinary_mask(self, eligible):
        def allowed(points):
            keep = self.ordinary(points, mask=True)
            return keep if eligible is None else keep & eligible(points)
        return allowed

    def before_limit(self, plan):
        # Both coverage and camera planners restrict eligible cells before ranking.
        return lambda eligible: plan(self.ordinary_mask(eligible))

    @staticmethod
    def _fresh(node, after=0.):
        now = node.now()
        for msg, ttl in ((node.map_msg, 3.), (node.sweep_cost, 2.), (node.local_costmap, 1.5)):
            if msg is None:
                return False
            t = _stamp_ns(msg.header.stamp) / 1e9
            if not (t > after and 0 <= now - t <= ttl):
                return False
        return node.map_msg.header.frame_id == "map"

    @staticmethod
    def _safe(node, routes, xy):
        path = routes.path(xy)
        if path is None or node.blocked.blocks(xy) or node._temp_blocked(xy, node.now()):
            return False
        grid = routes.grid, routes.res, routes.origin
        if (not node._allowed([xy])[0] or not node._off_raised([xy])
                or not node._goal_mask(path, *grid, max(.32, node.scan_clearance),
                                       max(.32, node.virtual_clearance), soft=True).all()):
            return False
        return (_cost_clear(node.sweep_cost, path, node, False, routes.cost_clearance)
                and _cost_clear(node.local_costmap, path, node, True, routes.cost_clearance))

    def compare(self, node, grid, res, origin, robot, top):
        if self.dispatching:
            return
        self.proposed = self.before_visit = None
        guard = node._gv_consecutive_guard_active(bool(top))
        if node.started is None or not self._fresh(node):
            return
        retry = [a for a in self.pending
                 if node.now() >= max(a.stamp + 30., a.expiry) and self._fresh(node, a.stamp)]
        if not guard and not retry:
            return
        weights = node._end_filter_weights_fn(grid, res, origin)
        routes = Routes(grid, res, origin, robot, node.scan_clearance)

        def choices():
            for area in retry:
                yield np.asarray(area.xy), 0, area
            if guard:
                for xy, cells in routes.observations(node.visited, weights):
                    if not self._contains(self.pending, xy):
                        yield xy, cells, None

        ef = node._active_end_filter() if node.frontier_tsp_interior_first else None
        for xy, cells, area in choices():
            if (self._contains(self.spent, xy) or any(math.dist(xy, pt) < 1. for pt in top)
                    or not node._filter_cleared_frontiers([xy], grid, res, origin, robot)):
                continue
            if ef is not None and weights is None and not ef.allowed([xy], grid, res, origin, node.map_version)[0]:
                continue
            if not self._safe(node, routes, xy):
                continue
            if area:
                self.pending.remove(area)
                self.spent.append(area)
            self.proposed = tuple(map(float, xy))
            self.before_visit = (node.visited, tuple(node.visited))
            node.event("unblocked_goal_retry_once" if area else "unexplored_region_probe",
                       x=self.proposed[0], y=self.proposed[1], frontier_cells=cells,
                       path_m=float(routes.dist[world_to_cell(xy, res, origin)]),
                       wait_s=node.now() - area.stamp if area else None, peers=len(top))
            top.append(xy)
            return

    @staticmethod
    def _versions(node):
        # ROS normally replaces each message. A driver may also refill a buffer
        # under the same stamp, so include its contents in the comparison, and
        # the placement that decides which cell a map coordinate reads.
        return (node.map_version, *((id(msg), _stamp_ns(msg.header.stamp), _placement(msg),
                                     np.asarray(msg.data).tobytes())
                                    for msg in (node.map_msg, node.sweep_cost, node.local_costmap)))

    def valid(self, node, xy):
        from tf2_ros import TransformException
        try:
            if not self._fresh(node):
                return False
            versions = self._versions(node)
            grid = node.grid_info()
            robot = node._pose()[:2]
            return (bool(node._filter_cleared_frontiers([xy], *grid, robot))
                    and self._safe(node, Routes(*grid, robot, node.scan_clearance), xy)
                    and versions == self._versions(node) and self._fresh(node))
        except (TransformException, AttributeError, IndexError, TypeError, ValueError, OverflowError):
            return False

    def require_current(self, node, goal):
        # The parent has computed its timeout and populated pending. Certify
        # the actual outgoing pose against *current* grids, including updates
        # during planning. valid() also fences changes during its own search.
        p = goal.pose.pose.position
        if (node.action_kind != "explore" or goal.pose.header.frame_id != "map"
                or (p.x, p.y) != self.proposed or not self.valid(node, self.proposed)):
            raise _Withdrawn

    @contextmanager
    def dispatch(self, node, xy):
        """Keep the proposal through the client call. Undo only unsent bookkeeping."""
        fields = (
            "goal_xy", "goal_start_xy", "last_nav", "prog_best", "prog_t", "prog_cancelled", "_prog_hist",
            "_frontier_cleared_preempt_handle", "_weave_continuation", "_arrival_scan_kind", "face_goal",
            "frontier_streak", "local_streak", "_gv_consecutive", "_frontier_streak_req", "_gv_active", "_last_global_t",
            "_idle_zero_scan_at", "_goal_seq", "_active_goal_handle", "_active_res_future", "pending", "action_kind",
            "action_start", "action_timeout", "cancel_requested", "_approach_hypothesis", "_approach_goal_xy",
            "_approach_confirm_cancelled_handle", "_approach_confirm_cancelled_pending",
            "_approach_confirm_cancelled_req", "_approach_confirm_cancelled_seq", "_approach_confirm_cancelled_id",
        )
        missing = object()
        saved = {k: getattr(node, k, missing) for k in fields}
        queues = [(q, tuple(q)) for q in (getattr(node, "_idle_pairs", None),
                                         getattr(node, "sweep_queue", None)) if q is not None]
        plan = getattr(node, "plan", {}).copy()
        visits = node.visited
        transit = getattr(node, "transit", None)
        plain_leg = getattr(transit, "plain_leg", None)
        self.dispatching, self.sent, self.deferred_event = True, False, None
        try:
            yield self.valid(node, xy)
        except _Withdrawn:
            pass
        finally:
            before, self.before_visit = self.before_visit, None
            self.dispatching, self.proposed = False, None
            if self.sent:
                if self.deferred_event is not None:
                    node.event("navigate", **self.deferred_event)
            else:
                # v13 appends the selected point before calling the demo. A
                # full deque can lose its oldest element during that append.
                if visits is node.visited and visits and tuple(visits[-1]) == tuple(xy):
                    if before and visits is before[0]:
                        old = before[1]
                        prefix = old[1:] if len(old) == getattr(visits, "maxlen", None) else old
                        if len(visits) == len(prefix) + 1 and all(a is b for a, b in zip(prefix, visits)):
                            visits.clear()
                            visits.extend(old)
                    elif visits[-1] is xy:
                        visits.pop()
                for k, value in saved.items():
                    if value is missing:
                        vars(node).pop(k, None)
                    else:
                        setattr(node, k, value)
                for q, values in queues:
                    q.clear()
                    q.extend(values)
                if transit is not None and transit is node.transit:
                    transit.plain_leg = plain_leg
                if hasattr(node, "plan"):
                    node.plan.clear()
                    node.plan.update(plan)
                node.event("unexplored_region_skipped", reason="dispatch_recheck")
