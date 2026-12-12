"""Gate-rejected ArUco decodes as low-priority 'go look there' hints (v3.2, default off).

aruco_depth publishes every decode that the strict RGB-D / vertical-surface / white quiet-zone gate (or the
depth lift) rejects on /aruco/marker_hints, never on /aruco/observations. A hint therefore can never create,
feed or confirm a track: confirmation still needs the normal quality observations within range.

Field runs 2026-12-12: real IDs were decoded 13-33 px and rejected 40-330 s before the robot came back by
chance (144441: 993 at 113 s, 817 at 285 s, 723 at 445 s were never pursued; the run timed out at 2/3).

Rules (all configurable, all on the hint path only):
  * size: longest quad edge >= min_px; ID not in deny_ids (default: the four row-uniform ARUCO_ORIGINAL codes
    0, 341, 682, 1023 - pure horizontal stripe patterns that blinds/shelves/text produce; all four decoded as
    false IDs today). A denied ID is still found the normal way.
  * >= min_sightings distinct frames within window_s whose rays agree (bearing within bearing_tol_deg from
    camera positions within 0.75 m, or depth points within point_tol_m).
  * act: ONE reachable viewpoint ~standoff_m in front of the estimated point (depth point, else the first
    occupied map cell along the ray, else default_range_m), facing it; dispatched as 'coverage' so a real
    marker inspection/priority still preempts it. Once per ID, at most max_goals per run, cooldown_s apart.
    Preempts only explore/coverage (frontier, coverage, NFLB legs) or idle; never an approach, a marker pull,
    a recovery or the start (no goal before the mission has run start_grace_s).
"""
import json
import math
from collections import deque

import numpy as np

TOPIC = '/aruco/marker_hints'
ROW_UNIFORM_IDS = (0, 341, 682, 1023)


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def parse_hint(text):
    """Detector metadata -> dict, or None if malformed."""
    try:
        d = json.loads(text)
        ray = [float(v) for v in d['ray_odom']]
        cam = [float(v) for v in d['camera_odom']]
        px = float(d['size_px'])
    except (ValueError, TypeError, KeyError):
        return None
    if len(ray) != 3 or len(cam) != 3 or not all(map(math.isfinite, ray + cam + [px])):
        return None
    if math.hypot(ray[0], ray[1]) < .35:      # nearly vertical ray: no usable bearing
        return None
    point = d.get('point_odom')
    if point is not None:
        try:
            point = [float(v) for v in point]
        except (ValueError, TypeError):
            point = None
        if point is not None and (len(point) != 3 or not all(map(math.isfinite, point))):
            point = None
    return dict(ray=ray, cam=cam, px=px, point=point, reason=d.get('reason', ''))


def consistent(sightings, now, *, min_sightings=2, window_s=30., bearing_tol_deg=6., point_tol_m=1.0):
    """Indices of the newest group of mutually consistent sightings, or None.

    sightings: list of dict(stamp, cam=(x,y), bearing, point=(x,y)|None), any order."""
    recent = sorted((s for s in sightings if 0 <= now - s['stamp'] <= window_s), key=lambda s: s['stamp'])
    if len(recent) < min_sightings:
        return None
    tol = math.radians(bearing_tol_deg)
    newest = recent[-1]
    group = [newest]
    for s in reversed(recent[:-1]):
        if abs(s['stamp'] - newest['stamp']) < 1e-3:
            continue                           # same frame (e.g. motion retry): not a second sighting
        same_ray = (math.dist(s['cam'], newest['cam']) <= .75
                    and abs(wrap(s['bearing'] - newest['bearing'])) <= tol)
        same_point = (s['point'] is not None and newest['point'] is not None
                      and math.dist(s['point'], newest['point']) <= point_tol_m)
        if (same_ray or same_point) and all(abs(s['stamp'] - g['stamp']) >= 1e-3 for g in group):
            group.append(s)
    return group if len(group) >= min_sightings else None


def ray_hit(grid, res, origin, cam, bearing, max_range):
    """First occupied (>=65) map cell along the ray (unknown cells are passed), or None."""
    c, s = math.cos(origin[2]), math.sin(origin[2])
    dx, dy = cam[0] - origin[0], cam[1] - origin[1]
    h, w = grid.shape
    for d in np.arange(res / 2, max_range, res / 2):
        x = c * dx + s * dy + math.cos(bearing - origin[2]) * d
        y = -s * dx + c * dy + math.sin(bearing - origin[2]) * d
        col, row = int(math.floor(x / res)), int(math.floor(y / res))
        if not (0 <= row < h and 0 <= col < w):
            return None
        if grid[row, col] >= 65:
            return float(d)
    return None


def estimate_target(group, grid, res, origin, *, max_range=8., default_range=4.):
    """Map-frame (x, y) of the hinted marker and the unit vector from it toward the camera."""
    newest = max(group, key=lambda s: s['stamp'])
    points = [s['point'] for s in group if s['point'] is not None]
    cam = np.asarray(newest['cam'], float)
    source = 'depth'
    if points:
        target = np.median(np.asarray(points, float), axis=0)
    else:
        d = ray_hit(grid, res, origin, cam, newest['bearing'], max_range) if grid is not None else None
        source = 'map_ray' if d is not None else 'default_range'
        d = d if d is not None else default_range
        target = cam + d * np.array([math.cos(newest['bearing']), math.sin(newest['bearing'])])
    toward = cam - target
    norm = float(np.linalg.norm(toward))
    if norm < 1e-6:
        return None
    return target, toward / norm, source


class MarkerHintHolder:
    def __init__(self, node, *, min_px=12., deny_ids=ROW_UNIFORM_IDS, min_sightings=2, window_s=30.,
                 bearing_tol_deg=6., point_tol_m=1.0, ttl_s=20., standoff_m=1.8, max_range_m=8.,
                 default_range_m=4., goal_cap_s=45., max_goals=4, cooldown_s=15., min_remaining_s=40.,
                 start_grace_s=10., subscribe=True):
        self.node = node
        self.min_px, self.deny = float(min_px), {int(i) for i in deny_ids}
        self.min_sightings, self.window_s = max(1, int(min_sightings)), float(window_s)
        self.bearing_tol_deg, self.point_tol_m, self.ttl_s = float(bearing_tol_deg), float(point_tol_m), float(ttl_s)
        self.standoff_m, self.max_range_m, self.default_range_m = float(standoff_m), float(max_range_m), float(default_range_m)
        self.goal_cap_s, self.max_goals, self.cooldown_s = float(goal_cap_s), int(max_goals), float(cooldown_s)
        self.min_remaining_s, self.start_grace_s = float(min_remaining_s), float(start_grace_s)
        self.sightings = {}            # id -> deque of map-frame sightings
        self.logged = set()            # (id, kind) already logged
        self.tried = {}                # id -> outcome
        self.active = None             # dict(id, xy, start, phase)
        self.goals = 0
        self.last_end = -math.inf
        if subscribe:
            from visualization_msgs.msg import MarkerArray
            node.create_subscription(MarkerArray, TOPIC, self.receive, 10)

    # ---------- input ----------
    def _odom_to_map(self):
        from rclpy.time import Time
        from osp_tb4.core import transform_point
        tr = self.node.tf.lookup_transform('map', 'odom', Time()).transform
        t, q = tr.translation, tr.rotation
        return lambda p: transform_point(p, [t.x, t.y, t.z], [q.x, q.y, q.z, q.w])

    def receive(self, msg):
        n = self.node
        if n.started is None or n.finished:
            return
        try:
            to_map = self._odom_to_map()
        except Exception:
            return
        for m in msg.markers:
            mid = int(m.id)
            hint = parse_hint(m.text)
            if hint is None:
                continue
            stamp = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
            self.add(mid, stamp, hint, to_map)

    def add(self, mid, stamp, hint, to_map):
        """Filter and store one detector hint; returns True when it was kept."""
        n = self.node
        if mid in self.deny or hint['px'] < self.min_px:
            return False
        track = n.tracks.get(mid)
        if track is not None and (track.get('confirmed') or track.get('quality_points')):
            return False               # the normal pipeline owns it
        cam = np.asarray(to_map(hint['cam']), float)
        tip = np.asarray(to_map([hint['cam'][i] + hint['ray'][i] for i in range(3)]), float)
        bearing = math.atan2(tip[1] - cam[1], tip[0] - cam[0])
        point = to_map(hint['point'])[:2] if hint['point'] is not None else None
        s = dict(stamp=float(stamp), cam=(float(cam[0]), float(cam[1])), bearing=float(bearing),
                 point=None if point is None else (float(point[0]), float(point[1])), px=hint['px'])
        q = self.sightings.setdefault(mid, deque(maxlen=12))
        q.append(s)
        t = n.now() - n.started
        if (mid, 'seen') not in self.logged:
            self.logged.add((mid, 'seen'))
            n.event('hint_seen', id=mid, t=round(t, 1), px=round(hint['px'], 1), bearing=round(bearing, 3),
                    depth=s['point'] is not None, reason=hint['reason'], consistent=False)
        if (mid, 'ready') not in self.logged and self._group(mid, n.now()) is not None:
            self.logged.add((mid, 'ready'))
            n.event('hint_seen', id=mid, t=round(t, 1), px=round(hint['px'], 1), bearing=round(bearing, 3),
                    depth=s['point'] is not None, reason=hint['reason'], consistent=True, sightings=len(q))
        return True

    def _group(self, mid, now):
        q = self.sightings.get(mid)
        if not q or now - q[-1]['stamp'] > self.ttl_s:
            return None
        return consistent(list(q), now, min_sightings=self.min_sightings, window_s=self.window_s,
                          bearing_tol_deg=self.bearing_tol_deg, point_tol_m=self.point_tol_m)

    # ---------- decision ----------
    def _busy_ok(self, n):
        """True when the current activity may be preempted by a hint goal."""
        busy = n.goal is not None or n.pending
        if not busy:
            return n.now() >= n.observe_until and not getattr(n, 'sweep_queue', None)
        return (not n.cancel_requested and n.action_kind in ('explore', 'coverage')
                and getattr(getattr(n, 'pulls', None), 'active', None) is None)

    def _blocked(self, n, now):
        if (n.started is None or n.finished or n.rec is not None
                or now - n.started < self.start_grace_s
                or now + self.min_remaining_s >= n.started + n.limit
                or getattr(n, 'perimeter_guard_hold', False)
                or getattr(n, '_priority_marker', None) is not None
                or getattr(getattr(n, 'pulls', None), 'active', None) is not None
                or n.action_kind == 'approach' and (n.goal is not None or n.pending)
                or sum(t['confirmed'] for t in n.tracks.values()) >= n.target_count):
            return True
        # A fresh real (unconfirmed) detection has precedence: the normal inspection path owns the robot.
        return any(not t['confirmed'] and t['stamps'] and now - t['stamps'][-1] < 3. for t in n.tracks.values())

    def tick(self, now):
        """Returns True when it owns this tick (cancel in progress / dispatch)."""
        n = self.node
        a = self.active
        if a is not None:
            if a['phase'] == 'cancel':
                # Something else (a real marker priority, a recovery) took the robot: give way.
                if (self._blocked(n, now) or now - a['start'] > 3.
                        or ((n.goal is not None or n.pending) and not n.cancel_requested)):
                    return self._end(now, 'preempted_before_dispatch')
                if n.goal is None and not n.pending:
                    return self._dispatch(now)
                return True
            # phase 'goal': the normal tick owns the leg (real markers, timeouts, recovery preempt it)
            track = n.tracks.get(a['id'])
            if track is not None and track.get('confirmed') and (n.goal or n.pending) and not n.cancel_requested \
                    and n.action_kind == 'coverage' and n.goal_xy == a['xy']:
                n.cancel()
            elif now - a['start'] > self.goal_cap_s and (n.goal or n.pending) and not n.cancel_requested \
                    and n.action_kind == 'coverage' and n.goal_xy == a['xy']:
                n.event('hint_goal_cap', id=a['id'], seconds=round(now - a['start'], 1))
                n.cancel()
            return False
        if (not self.sightings or self.goals >= self.max_goals or now - self.last_end < self.cooldown_s
                or self._blocked(n, now) or not self._busy_ok(n) or n.map_msg is None):
            return False
        ready = []
        for mid in self.sightings:
            if mid in self.tried:
                continue
            track = n.tracks.get(mid)
            if track is not None and (track.get('confirmed') or track.get('quality_points')):
                continue
            group = self._group(mid, now)
            if group is not None:
                ready.append((-max(s['stamp'] for s in group), mid, group))
        if not ready:
            return False
        _, mid, group = min(ready)
        from tf2_ros import TransformException
        try:
            grid, res, origin = n.grid_info()
            robot = n.robot()
            est = estimate_target(group, grid, res, origin, max_range=self.max_range_m,
                                  default_range=self.default_range_m)
            if est is None:
                self.tried[mid] = 'no_estimate'
                return False
            target, normal, source = est
            xy = n.approach(grid, res, origin, robot, target, normal, self.standoff_m, 0.)
        except (TransformException, ValueError, IndexError):
            return False
        self.tried[mid] = 'no_viewpoint' if xy is None else 'goal'
        if xy is None:
            n.event('hint_goal', id=mid, dispatched=False, reason='no_viewpoint', source=source,
                    target=[round(float(v), 2) for v in target[:2]])
            return False
        xy = (float(xy[0]), float(xy[1]))
        yaw = math.atan2(target[1] - xy[1], target[0] - xy[0])
        interrupted = n.action_kind if (n.goal is not None or n.pending) else None
        self.goals += 1
        self.active = dict(id=mid, xy=xy, yaw=yaw, start=now, phase='cancel', target=target, source=source,
                           interrupted=interrupted, sightings=len(group))
        if interrupted is not None:
            n.cancel()
            return True
        return self._dispatch(now)

    def _dispatch(self, now):
        n, a = self.node, self.active
        if a.get('interrupted') in ('explore', 'coverage') and callable(getattr(n, '_undo_visited', None)):
            n._undo_visited()
        if getattr(n, 'sweep_queue', None):
            n.sweep_queue.clear()
        n.need_scan = False
        n.navigate(a['xy'], a['yaw'], 'coverage')
        if not (n.goal is not None or n.pending) or n.goal_xy != a['xy']:
            return self._end(now, 'dispatch_skipped')
        a['phase'], a['start'] = 'goal', now
        n.event('hint_goal', id=a['id'], dispatched=True, x=round(a['xy'][0], 2), y=round(a['xy'][1], 2),
                target=[round(float(v), 2) for v in a['target'][:2]], source=a['source'],
                interrupted=a['interrupted'], sightings=a['sightings'], goal_n=self.goals,
                t=round(now - n.started, 1))
        return True

    def _end(self, now, reason, status=None):
        n, a = self.node, self.active
        if a is not None:
            track = n.tracks.get(a['id'])
            n.event('hint_result', id=a['id'], reason=reason, status=status, seconds=round(now - a['start'], 1),
                    tracked=track is not None, quality=len(track['quality_points']) if track else 0,
                    confirmed=bool(track and track['confirmed']))
            self.tried[a['id']] = reason
        self.active = None
        self.last_end = now
        return False

    def result(self, kind, status, cancelled):
        a = self.active
        if a is None or a['phase'] != 'goal' or kind != 'coverage' or self.node.goal_xy != a['xy']:
            return
        n = self.node
        if status == 4 and not cancelled and not n.finished:
            n.observe_until = max(n.observe_until, n.now() + 2.)   # look, then the base scan at arrival
        self._end(n.now(), 'cancelled' if cancelled else ('arrived' if status == 4 else 'failed'), status)

    def finish(self, now, reason):
        if self.active is not None:
            self._end(now, reason)
