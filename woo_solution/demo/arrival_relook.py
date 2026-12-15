"""Aim the first arrival sector, or turn once if empty. A retry needs a new quality frame."""

import math
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, field
from itertools import combinations

import numpy as np
from autopilot_package.autopilot import _approach_cache_valid
from exposure_timing import exact_pose, ns, rigid
from mac_view_goal import turn_space
from osp_tb4.core import MIN_CONFIRM_EDGE_PX, corners_in_frame_mask, line_of_sight
from rclpy.time import Time
from tf2_ros import TransformException

_INVALID = (TransformException, LookupError, AttributeError, ValueError, TypeError, ArithmeticError)


class _Withdraw(Exception):
    """Stop an unsent priority request, before any transport callback exists."""


def _wrap(angle):
    return math.remainder(angle, math.tau)


def _generation(track):
    return track.get("hypothesis_gen", 0), track.get("approach_hyp_gen", 0)


class _GridTF:
    """Validate the very transform used by turn_space, with no second lookup."""

    def __init__(self, node, stamp):
        self.tf, self.stamp = node.tf, stamp

    def lookup_transform(self, parent, child, at):
        msg = self.tf.lookup_transform(parent, child, at)
        exact_pose(msg, parent, child, self.stamp)
        return msg


def _turn_clear(node, pose):
    """No speculative Spin without a fresh local disk at the measured base position."""
    try:
        grid = node.local_costmap
        stamp = ns(grid.header.stamp)
        radius = node.reposition_turn_radius
        origin = grid.info.origin
        if not (
            0 < radius <= 1
            and 0 <= node.now() - stamp * 1e-9 <= 1
            and all(map(math.isfinite, (origin.position.x, origin.position.y, *pose)))
        ):
            return False
        q = origin.orientation
        rigid((0, 0, 0), (q.x, q.y, q.z, q.w))
        exact = _GridTF(node, stamp)
        base = exact.lookup_transform("map", "base_link", Time.from_msg(grid.header.stamp))
        t = base.transform.translation
        if math.dist((t.x, t.y), pose[:2]) > 0.05:
            return False
        # Keep the 22 cm review envelope even for a narrower navigation profile.
        # We are already at this pose, so there is no future arrival error.
        checks = turn_space(grid, [pose[:2]], max(0.22, radius), exact, arrival_tolerance=0)
        return next(checks) is None and node.local_costmap is grid and 0 <= node.now() - stamp * 1e-9 <= 1
    except (*_INVALID, RuntimeError):
        return False


def _calibrated(node, margin=4.0):
    # The legacy framing helper treats unusable intrinsics as "unconstrained".
    k = node.camera_k
    return (
        np.shape(k) == (3, 3)
        and np.isfinite(k).all()
        and k[0, 0] > 0
        and k[1, 1] > 0
        and margin < k[0, 2] < node.camera_width_px - margin < math.inf
        and margin < k[1, 2] < node.camera_height_px - margin < math.inf
    )


@dataclass(frozen=True)
class _Frame:
    stamp: float
    generation: tuple
    point: tuple
    odom: tuple
    bearing: float
    frame: str
    map_rotation: object


@dataclass
class _Inspection:
    mid: int
    track: dict
    started: float
    attempt: float
    seq: int
    request: object
    samples: deque = field(default_factory=lambda: deque(maxlen=3))
    proposed: list = field(default_factory=list)
    last: _Frame | None = None
    fresh: _Frame | None = None
    arrived: float | None = None
    reseeded: bool = False
    scan_start: float | None = None
    scan_done: float | None = None

    def just_arrived(self, node):
        return 0 <= node.now() - self.arrived <= 4

    def expired(self, node):
        """A retry belongs to the 2 s after its scan, or the 4 s after a reseeded arrival."""
        return node.now() > (self.scan_done + 2.0 if self.scan_done is not None else self.arrived + 4.0)

    def quality(self):
        # Recheck the same admissions before planning and before dispatch.
        frames = list(self.samples)
        q = self.track["quality_stamps"]
        points = self.track["quality_points"]
        if not frames or len(q) != len(points) or len(q) < len(frames):
            return False
        return all(
            abs(f.stamp - q[i]) <= 5e-7
            and f.generation == _generation(self.track)
            and f.frame == (self.last or frames[0]).frame
            and math.dist(f.point, points[i]) < 1e-6
            for i, f in enumerate(frames, -len(frames))
        )

    def eligible(self, node):
        if (
            node.tracks.get(self.mid) is not self.track
            or self.track["confirmed"]
            or self.mid == node.excluded_marker_id
            or self.mid in node.too_high_skip
            or self.mid in (0, 341, 682, 1023)
            or node._is_confirmed_alias(self.mid)
        ):
            return False
        # An unresolved, collocated second ID (including a single conflicting decode)
        # cannot authorize a new direction or a priority retry.
        return self.uncontested(node, self.last.point)

    def uncontested(self, node, point):
        for mid, other in node.tracks.items():
            if mid != self.mid and other.get("points") and math.dist(other["points"][-1], point) <= 0.35:
                return False
        return True

    def live(self, node, *, outgoing=False, spin=False):
        scanning = spin or (self.scan_start is not None and not outgoing)
        return (
            self.last is not None
            and self.last.generation == _generation(self.track)
            and node.started == self.started
            and not node.finished
            and node.rec is None
            and node.started <= node.now() < node.started + node.limit
            and node._goal_seq == self.seq + int(outgoing)
            and node.attempts.get(self.mid) == self.attempt
            and getattr(node, "_inspection_id", None) in (None, self.mid)
            and getattr(node, "targeting", None) in (None, self.mid)
            and node.action_kind == ("scan" if scanning else "approach")
            and node.pending == outgoing
            and node.goal is None
            and node._req_future is None
            and getattr(node, "_priority_marker", None) is None
            and node.pulls.active is None
            and node._active_goal_handle is None
            and node._active_res_future is None
            and not node.cancel_requested
            and not node.perimeter_guard_hold
            and not getattr(node, "_bumper_cancel_hold", False)
            and getattr(node, "_unlocated_bump", None) is None
            and not node._bumper_pressed(node.now())
            and getattr(node, "_nflb_direct_turn", None) is None
            and getattr(node, "_nflb_arrival_pending", None) is None
            and node.map_msg is not None
            and not node.marker_reacquire
            and sum(t["confirmed"] for t in node.tracks.values()) < node.target_count
            and self.eligible(node)
        )

    def projected(self, node, pose):
        # DemoAutopilot.tf_point treats odom as map. Use the actual stamped
        # transform, paired with the base pose at that same instant.
        base = node.tf.lookup_transform("map", "base_link", Time())
        stamp = ns(base.header.stamp)
        pos, rot = exact_pose(base, "map", "base_link", stamp)
        forward = rot.apply([1.0, 0.0, 0.0])
        if (
            not 0 <= node.now() - stamp * 1e-9 <= 0.5
            or math.dist(pos[:2], pose[:2]) > 0.05
            or abs(_wrap(math.atan2(forward[1], forward[0]) - pose[2])) > 0.05
        ):
            raise ValueError("stale pose")
        tf = node.tf.lookup_transform("map", "odom", Time.from_msg(base.header.stamp))
        t, r = exact_pose(tf, "map", "odom", stamp)
        if not 0 <= node.now() - stamp * 1e-9 <= 0.5:
            raise ValueError("expired base transform")
        # Preserve the arrival anchor, but aim a retry using the newly admitted sample.
        anchors = (self.last,) if self.fresh is None else (self.last, self.fresh)
        for frame in anchors:
            target = r.apply(frame.odom) + t
            if not math.dist(target, frame.point) <= 0.10 or (
                frame.map_rotation.inv() * r
            ).magnitude() > math.radians(3):
                raise ValueError("marker reference changed")
        return target

    def aim(self, node, pose):
        target = self.projected(node, pose)[:2]
        yaw = math.atan2(target[1] - pose[1], target[0] - pose[0])
        delta = _wrap(yaw - pose[2])
        fx, cx = node.camera_k[0, 0], node.camera_k[0, 2]
        width = node.camera_width_px
        if not _calibrated(node):
            return None
        half = math.atan((cx if delta > 0 else width - cx) / fx)
        bearings = [frame.bearing for frame in self.samples]
        outward = [math.copysign(1.0, delta) * v for v in bearings]
        exiting = len(outward) == 3 and 0.6 * half < outward[0] < outward[1] < outward[2] <= half
        if abs(delta) < 0.07 or (abs(delta) <= half and not exiting):
            return None
        return yaw, delta, target


class _ScanPlan:
    """An in-place refill can even install the same headings for a different scan."""

    def __init__(self, node):
        self.generation = node._arrival_relook.scan_generation
        self.queue = node.sweep_queue
        self.headings = tuple(self.queue)
        self.plan = node.plan
        self.sectors = self.plan.get("scan_sectors")
        self.bounds = tuple(map(tuple, self.sectors or ()))
        self.skipped = self.plan.get("scan_skipped")

    def matches(self, node):
        return (
            node._arrival_relook.scan_generation == self.generation
            and node.sweep_queue is self.queue
            and tuple(self.queue) == self.headings
            and node.plan is self.plan
            and self.plan.get("scan_sectors") is self.sectors
            and tuple(map(tuple, self.sectors or ())) == self.bounds
            and self.plan.get("scan_skipped") == self.skipped
        )


@dataclass
class _Turn:
    inspection: _Inspection
    pose: tuple
    version: int
    delta: float
    duration: float
    scan: _ScanPlan
    cancelled: bool = False
    entered: bool = False
    sent: bool = False

    def valid(self, node, goal):
        s = self.inspection
        try:
            grid = node.local_costmap
            pose = node._pose()
            if not _turn_clear(node, pose):
                return False
            # The last TF query can itself consume the remaining allowance.
            aim = s.aim(node, pose)
            return (
                aim is not None
                and math.dist(pose[:2], self.pose[:2]) <= 0.05
                and abs(_wrap(aim[1] - self.delta)) <= 0.05
                and abs(goal.target_yaw - self.delta) < 1e-6
                and node.local_costmap is grid
                and 0 <= node.now() - ns(grid.header.stamp) * 1e-9 <= 1
                and node.map_version == self.version
                and node.need_scan
                and 0 < node.scan_w <= 0.4
                and 0 <= node.scan_dwell
                and goal.time_allowance.sec + node.scan_dwell <= self.duration
                and s.quality()
                and s.live(node, outgoing=True, spin=True)
                and s.just_arrived(node)
                and node.now() + self.duration < s.started + node.limit
                and not self.cancelled
                and self.scan.matches(node)
            )
        except (*_INVALID, RuntimeError):
            return False


def _show(node):
    """The dashboard copy is telemetry. Its failure must not interrupt an unwind."""
    try:
        node._publish_plan()
    except (*_INVALID, OSError, RuntimeError):
        pass


def _owned(node):
    """A real request: its Future, or the goal handle and result that it became."""
    return any(
        getattr(node, k, None) is not None
        for k in ("_req_future", "goal", "_active_goal_handle", "_active_res_future")
    )


def _skip_turn(node, scan):
    """A sequence change alone leaves our wait to clear. A new scan owns its own wait."""
    if scan.matches(node) and not node.pending and not _owned(node):
        node.need_scan = False
        node.sweep_queue.clear()
        node.plan.update(scan_sectors=[], scan_skipped=True)
        node._arrival_relook.scan_generation += 1
        _show(node)


def _refused(node, mid, exc):
    """Record a transport that raised before any request existed. Logging is best effort."""
    try:
        node.event("arrival_marker_relook_unsent", id=mid, error=f"{type(exc).__name__}: {exc}")
    except (*_INVALID, OSError, RuntimeError):
        pass


class ArrivalRelook:
    def __init__(self):
        self.current = self.dispatch = self.turn = None
        self.scan_generation = 0
        self.reseeds = {}
        self.looked = set()
        self.retried = set()

    def new_scan(self, node):
        self.scan_generation += 1
        return _ScanPlan(node)

    def before_navigation(self, node, kind):
        """The pose lookup in navigate() can re-enter before the native queue clear."""
        if self.dispatch and kind == "approach" and not self.dispatch[1].scan.matches(node):
            raise _Withdraw

    def navigation_plan(self, node, kind):
        """Capture navigate's own cleared queue and sectors before its first publication."""
        self.scan_generation += 1
        if self.dispatch and kind == "approach":
            self.dispatch[1].scan = _ScanPlan(node)

    def reseed(self, node, mid, track):
        self.reseeds[mid] = (_generation(track), node.now())

    def discard(self):
        self.current = None
        self.cancel_dispatch()

    def cancel_dispatch(self):
        """Latch cancellation across the parent's reset of cancel_requested."""
        if self.turn:
            self.turn.cancelled = True
        if self.dispatch:
            self.dispatch[1].cancelled = True

    def protect_scan(self, node, eligible):
        # A new detection should not preempt its own spin. Other IDs, safety
        # cancellation and confirmation remain with the native controllers.
        s = self.current
        if (
            node.relook_reapproach_once
            and s
            and s.scan_start is not None
            and s.scan_done is None
            and node.action_kind == "scan"
            and node._goal_seq == s.seq
            and node.started == s.started
            and eligible.get(s.mid) is s.track
            and _generation(s.track) == s.last.generation
            and (
                (node.pending and node._req_future is s.request and s.request is not None)
                or (node.goal is not None and self.owned_result(node, node._active_res_future))
            )
        ):
            eligible.pop(s.mid)

    def sent(self, node, request):
        self.current = None
        if node.action_kind == "approach":
            if self.dispatch is not None:
                s, plan = self.dispatch
                self.dispatch = None
                plan.commit(node, s)
                return
            mid = getattr(node, "_inspection_id", None)
            if (
                mid in node.tracks
                and mid in node.attempts
                and not node.marker_reacquire
                and mid not in self.retried
                and mid not in self.looked
            ):
                self.current = _Inspection(
                    mid, node.tracks[mid], node.started, node.attempts[mid], node._goal_seq, request
                )
        elif node.action_kind == "scan" and self.turn:
            self.turn.sent = True
            s, self.turn = self.turn.inspection, None
            s.seq, s.request = node._goal_seq, request
            s.scan_start = node.action_start
            s.samples.clear()
            self.current = s

    def sample(self, node, marker, meta, transform, fallback, xyz, odom, *, corrected=False):
        s = self.current
        if not s or marker.id != s.mid or node.tracks.get(s.mid) is not s.track:
            return
        try:
            stamp = ns(marker.header.stamp)
            source = meta["exposure"]
            if (
                fallback
                or meta["quiet_zone_passed"] is not True
                or not meta["minimum_edge_px"] >= MIN_CONFIRM_EDGE_PX
                or not isinstance(source["frame"], str)
                or not source["frame"]
                or source["camera_tf_exact"] is not True
                or not all(source[k] == stamp for k in ("camera_tf_ns", "rgb_ns", "depth_ns"))
            ):
                return
            t, r = exact_pose(transform, "map", "odom", stamp)
            x, _, z = source["xyz"]
            ct, cr = rigid(*source["odom_camera"])
            p = marker.pose.position
            if not math.dist(cr.apply(source["xyz"]) + ct, (p.x, p.y, p.z)) <= 0.003:
                return
            # The timing corrector already validates both effective transforms
            # and bounds the map change against this nominal transform at 4 cm.
            tolerance = 0.04 if corrected else 1e-5
            if not (math.isfinite(x) and 0.15 < z < 10 and math.dist(r.apply(odom) + t, xyz) <= tolerance):
                return
            ts = marker.header.stamp.sec + marker.header.stamp.nanosec * 1e-9
            if ts <= s.attempt or (s.samples and ts <= s.samples[-1].stamp) or not 0 <= node.now() - ts <= 0.5:
                return
            s.proposed.append(
                _Frame(ts, _generation(s.track), tuple(xyz), tuple(odom), math.atan2(-x, z), source["frame"], r)
            )
        except _INVALID:
            return

    def admitted(self):
        # Only the parent's quality gate can admit a frame (including the
        # close-range fusion filter). Discards do not evict earlier evidence.
        s = self.current
        if not s or not s.proposed:
            return
        proposed, s.proposed = s.proposed, []
        for frame in proposed:
            if s.samples and frame.stamp <= s.samples[-1].stamp:
                continue
            accepted = zip(reversed(s.track["quality_stamps"]), reversed(s.track["quality_points"]))
            if any(abs(frame.stamp - t) <= 5e-7 and math.dist(frame.point, p) < 1e-6 for t, p in accepted):
                s.samples.append(frame)

    def owned_result(self, node, future):
        s = self.current
        if not s:
            return None
        try:
            if (
                node._goal_seq == s.seq
                and node.goal is not None
                and node.goal is node._active_goal_handle
                and future is not None
                and future is node._active_res_future
                and node.goal is s.request.result()
                and node.goal.accepted
                and node.started == s.started
                and node.tracks.get(s.mid) is s.track
                and (
                    (node.action_kind == "approach" and s.arrived is None and node._inspection_id == s.mid)
                    or (node.action_kind == "scan" and s.scan_start is not None and s.scan_done is None)
                )
            ):
                return s, node.now()
        except (*_INVALID, RuntimeError):
            pass
        return None

    def completed(self, node, owned, status, cancelled):
        s, self.current = self.current, None
        if (
            not s
            or not owned
            or owned[0] is not s
            or status != 4
            or cancelled
            or s.track["confirmed"]
            or node.rec is not None
            or node.finished
            or node.perimeter_guard_hold
        ):
            return
        now = owned[1]
        if s.scan_start is not None:
            s.scan_done = now
            self.current = s
            return
        if node.visits is None or len(s.samples) != 3 or not s.quality():
            return
        a, _, c = s.samples
        if (
            not 0 < c.stamp - a.stamp <= 0.5
            or not 0 <= now - c.stamp <= 10
            or any(not math.dist(p.point, q.point) <= 0.10 for p, q in combinations(s.samples, 2))
        ):
            return
        s.arrived, s.last = now, c
        gen, when = self.reseeds.get(s.mid, (None, None))
        s.reseeded = gen == c.generation and s.attempt - 2 <= when <= now
        self.current = s

    def try_empty(self, node, half, seq):
        """Called only for an empty native plan, before visit filtering or skip bookkeeping."""
        if not node.arrival_marker_relook_once or node.sweep_queue:
            return False
        original = _ScanPlan(node)
        busy = node.pending or _owned(node)
        delta = self.first_sector(node, None, half)
        if delta is None:
            # Native skip bookkeeping would clear a replacement scan's wait.
            return not original.matches(node) or (not busy and (node.pending or _owned(node)))
        node.scan_is_full = False
        if seq is not None:
            node.near_sector.dispatch = seq
        try:
            # Same preflight, allowance, request and result handling as any other sector.
            node._sector_turn(delta)
        finally:
            self.turn = None
            if seq is not None:
                node.near_sector.dispatch = None
        return True

    def first_sector(self, node, native_delta, empty_half=None):
        """Commit either angle only while the same idle dispatch still owns the scan."""
        previous = self.turn
        if previous is None and native_delta is not None:
            # The native sector queue is complete, before any relook preflight.
            self.scan_generation += 1
        seq = node._goal_seq
        request, handle = node._req_future, node._active_goal_handle
        planned = previous.scan if previous else _ScanPlan(node)
        choice = self._choose_sector(node, native_delta, empty_half, planned)
        # Even a failed pose/TF lookup can have dispatched another request.
        # A successful replacement owns the sector it just published.
        scan = choice.scan if isinstance(choice, _Turn) else planned
        if self.turn is not previous:
            return None
        self.turn = None
        # A lone, unchanged reference from before entry is not a new dispatch.
        # A pending request, accepted goal or result always owns the transport.
        if (
            not scan.matches(node)
            or node.pending
            or node.goal is not None
            or node._active_res_future is not None
            or node._req_future is not request
            or node._active_goal_handle is not handle
        ):
            return None
        if node._goal_seq != seq:
            _skip_turn(node, scan)
            return None
        if isinstance(choice, _Turn):
            self.turn = choice
            return choice.delta
        return choice

    def _choose_sector(self, node, native_delta, empty_half, planned):
        """Propose a checked relook, the native angle, or no spin."""
        if self.turn:
            # try_empty has passed through the native preflight a second time.
            turn = self.turn
            if (
                not turn.cancelled
                and turn.inspection.live(node)
                and node.need_scan
                and native_delta == turn.delta
                and turn.scan.matches(node)
            ):
                return turn
            _skip_turn(node, turn.scan)
            return None
        s = self.current
        if not s or s.arrived is None or s.scan_start is not None:
            return native_delta
        self.current = None  # only this first sector decision, even on empty/dwell
        try:
            if (
                (native_delta is not None and not 0.07 <= abs(native_delta) <= math.pi)
                or not node.need_scan
                or node.scan_policy != "sector"
                or not node.arrival_marker_relook_once
                or not 0 < node.scan_w <= 0.4
                or s.mid in self.looked
                or not s.live(node)
                or not s.quality()
                or s.samples[-1] is not s.last
                or not s.just_arrived(node)
            ):
                return native_delta
            pose = node._pose()
            native = None
            if native_delta is None:
                if node._blocked_scan_at_current_pose():
                    return None
                half = math.degrees(empty_half)
            else:
                sectors = node.plan["scan_sectors"]
                low, high = sectors[0]
                half = (high - low) / 2
                native = math.radians((low + high) / 2)
                if len(sectors) != len(node.sweep_queue) + 1 or abs(_wrap(native - pose[2] - native_delta)) > 0.05:
                    return native_delta
            aim = s.aim(node, pose)
            if aim is None:
                return native_delta
            # This is a stationary spin. The 2-D ray to the marker is a
            # travel constraint, checked in _plan and again before navigation.
            yaw, delta, _ = aim
            version = node.map_version
            duration = max(8.0, math.ceil(1.6 * abs(delta) / min(0.4, node.scan_w) + 6.0)) + node.scan_dwell
            if not node.now() + duration < s.started + node.limit:
                return native_delta
        except _INVALID:
            return native_delta
        if (
            not _turn_clear(node, pose)
            or not s.live(node)
            or node.now() + duration >= s.started + node.limit
            or not planned.matches(node)
        ):
            if native is not None:
                _skip_turn(node, planned)
            return None
        self.looked.add(s.mid)  # before logging, transport or any inline callback
        try:
            node.event(
                "arrival_marker_relook",
                id=s.mid,
                target_yaw_rad=float(yaw),
                delta_yaw_deg=math.degrees(delta),
                native_yaw_rad=native,
                reason="unconfirmed_arrival_empty" if native is None else "unconfirmed_arrival",
            )
            if not planned.matches(node):
                return None
            sector = [math.degrees(yaw) - half, math.degrees(yaw) + half]
            if native is None:
                node.plan.update(scan_sectors=[sector], scan_skipped=False)
            else:
                sectors[0] = sector
            planned = self.new_scan(node)
            node._publish_plan()
            if (
                node._blocked_scan_at_current_pose()
                or not node.need_scan
                or not s.live(node)
                or not s.quality()
                or node.map_version != version
                or not s.just_arrived(node)  # the log write above can outlast the window
                or node.now() + duration >= s.started + node.limit
                or not planned.matches(node)
            ):
                _skip_turn(node, planned)
                return None
            return _Turn(s, pose, version, delta, duration, planned)
        except (*_INVALID, OSError):
            _skip_turn(node, planned)
            return None

    @contextmanager
    def turn_state(self, node):
        """Unwind only the unsent Spin prepared by _sector_turn and the parent."""
        turn = self.turn
        s = turn.inspection
        seq = s.seq + 1
        marked = node._spin_cancel_has("_cancelled_spin_seqs", seq, by_identity=False)
        saved = {k: getattr(node, k, None) for k in ("action_kind", "action_start", "action_timeout", "pending")}
        cancelled = node.cancel_requested
        turn.cancelled |= cancelled
        refused = None
        try:
            yield
        except _Withdraw:
            pass
        except (OSError, RuntimeError) as exc:
            # Absorb only the transport refusing this checked goal before a
            # Future exists, never an earlier error or a live request's callback.
            if turn.sent or not turn.entered or node._req_future is not None:
                raise
            refused = exc
        finally:
            if not turn.sent and not _owned(node):
                # No request exists, ours or another's, so the parent's wait is
                # this turn's alone. Rewind the sequence only from our own number.
                if not marked:
                    node._spin_cancel_discard("_cancelled_spin_seqs", seq, by_identity=False)
                if node._goal_seq == seq:
                    node._goal_seq = s.seq
                vars(node).update(saved)
                node.cancel_requested |= cancelled
                _skip_turn(node, turn.scan)
            self.turn = None
        if refused is not None:
            _refused(node, s.mid, refused)

    def retry(self, node):
        s = self.current
        if not s or s.arrived is None or not node.relook_reapproach_once or s.mid in self.retried:
            return False
        if s.scan_start is not None and s.scan_done is None:
            return False
        if s.scan_done is None and not s.reseeded:
            return False
        if s.expired(node):
            self.discard()
            return False
        if node.now() < node.observe_until:
            return False
        try:
            if not s.live(node):
                self.discard()
                return False
            if not s.quality():
                return False
            f = s.samples[-1]
            if not (
                max(s.scan_start or s.arrived, s.last.stamp) < f.stamp <= node.now()
                and node.now() - f.stamp <= 2.0
                and math.dist(f.point, s.last.point) <= 0.1
            ):
                return False
            self.current = None
            self.retried.add(s.mid)
            s.fresh = f
            plan = _plan(node, s)
        except _INVALID:
            return False
        if plan is None:
            return False
        return self._issue(node, s, plan)

    def _issue(self, node, s, plan):
        if self.dispatch:
            return False
        saved = {
            k: getattr(node, k, None)
            for k in (
                "_inspection_id",
                "goal_xy",
                "goal_start_xy",
                "last_nav",
                "_approach_hypothesis",
                "_approach_goal_xy",
                "action_kind",
                "action_start",
                "action_timeout",
                "pending",
                "_goal_seq",
            )
        }
        queue = list(node.sweep_queue)
        shown = dict(node.plan)
        stale = node._stale if getattr(node, "stale_far_retrace", False) else None
        count = stale.get(s.mid) if stale is not None else None
        k3 = getattr(node, "_k3", None)
        if k3:
            approach, decision = k3.approach, k3.decision
        self.dispatch = s, plan
        try:
            node.event(
                "inspection",
                id=s.mid,
                attempt=s.track["attempt_count"] + 1,
                view_bearing=plan.bearing,
                quality_observations=len(s.track["quality_points"]),
            )
            if node._inspection_id != s.mid or not plan.valid(node, s):
                return False
            node.navigate(plan.xy, plan.yaw, "approach")
            return plan.sent
        except _Withdraw:
            return False
        except (OSError, RuntimeError):
            # A transport exception before returning a future is not a retry
            # opportunity. Do not hide errors in an already live request.
            if plan.sent or not plan.entered:
                raise
            return False
        finally:
            self.dispatch = None
            if not plan.sent and not _owned(node):
                # Native navigate prepares state before invoking the transport.
                # No request exists, ours or another's, so that wait and history
                # are this dispatch's alone, even if the sequence has moved on.
                if node._goal_seq != saved["_goal_seq"] + int(plan.entered):
                    saved.pop("_goal_seq")  # rewind only from our own number
                if getattr(node, "_inspection_id", None) != s.mid:
                    saved.pop("_inspection_id")
                owns_scan = plan.scan.matches(node)
                if node.rec is None and owns_scan:
                    node.sweep_queue[:] = queue
                    self.scan_generation += 1
                elif node.rec is not None:
                    # Recovery owns its own waypoint and queue.
                    for key in ("goal_xy", "goal_start_xy", "last_nav"):
                        saved.pop(key)
                vars(node).update(saved)
                # inspection is logged before navigate. Undo just its own P3
                # increment and K3 release, never overwrite another dispatch.
                if stale is not None and node._stale is stale and stale.get(s.mid) == (count or 0) + 1:
                    if count is None:
                        stale.pop(s.mid)
                    else:
                        stale[s.mid] = count
                if k3 and node._k3 is k3:
                    if k3.approach is None or (
                        getattr(k3.approach, "failed", False) and k3.approach.future is None
                    ):
                        k3.approach = approach
                    if k3.decision is None:
                        k3.decision = decision
                if owns_scan and node.plan != shown:
                    # Native navigate has already shown the goal that never left.
                    node.plan.clear()
                    node.plan.update(shown)
                    _show(node)

    def after_navigate_log(self, node, kind):
        """Runs before send() writes the sequence, the handles, the wait and the kind.

        Our inspection and navigate logs can run another dispatch. A request that became the
        owner there, still pending or already accepted, keeps every one of those fields.
        """
        if self.dispatch and kind == "approach" and (_owned(node) or not self.dispatch[1].scan.matches(node)):
            raise _Withdraw

    def check_send(self, node, client, goal):
        if self.turn and client is node.spin:
            turn = self.turn
            if not turn.valid(node, goal) or self.turn is not turn:
                raise _Withdraw
            turn.entered = True
            return
        # Native navigate has already computed the path and logged the goal.
        # Neither a slow log write nor a new owner should spend a stale plan.
        if not self.dispatch or node.action_kind != "approach" or client is not node.nav:
            return
        s, plan = self.dispatch
        p, q = goal.pose.pose.position, goal.pose.pose.orientation
        plan.entered = True
        if plan.cancelled:
            node.cancel_requested = True
            raise _Withdraw
        if (
            plan.sent
            or node._inspection_id != s.mid
            or (p.x, p.y) != tuple(plan.xy)
            # valid() frames the goal along plan.yaw. The request must carry it. NaN compares false.
            or not all(math.isfinite(v) for v in (q.x, q.y, q.z, q.w))
            or abs(_wrap(2 * math.atan2(q.z, q.w) - plan.yaw)) > 1e-6
            or not plan.valid(node, s, outgoing=True)
            or node._inspection_id != s.mid
            or plan.cancelled
        ):
            raise _Withdraw


@dataclass
class _Plan:
    xy: np.ndarray
    yaw: float
    bearing: float
    pose: tuple
    aim: np.ndarray
    normal: np.ndarray
    version: int
    eta: float
    stamp: float
    scan: _ScanPlan
    entered: bool = False
    sent: bool = False
    cancelled: bool = False

    def valid(self, node, s, *, outgoing=False):
        try:
            if (
                self.cancelled
                or not s.live(node, outgoing=outgoing)
                or node.map_version != self.version
                or not s.quality()
                or not _calibrated(node)
                or not 0 < node.confirm_max_range_m <= 1.65
                or abs(self.stamp - s.track["quality_stamps"][-1]) > 5e-7
                or node._blocked_scan_at_current_pose()
                or not node._allowed(self.xy)[0]
                or node._temp_blocked(self.xy, node.now())
                or not node._goal_mask(
                    [self.xy], *node.grid_info(), node.approach_goal_clearance, node.virtual_clearance, soft=True
                )[0]
            ):
                return False
            pose = node._pose()
            if math.dist(pose[:2], self.pose[:2]) > 0.05 or abs(_wrap(pose[2] - self.pose[2])) > 0.05:
                return False
            fresh = s.projected(node, pose)
            fused = node.tf_point(node.point_estimate(s.track))
            if (
                not math.dist(fused, self.aim) <= 1e-6
                or not math.dist(fresh, fused) <= 0.10
                or not s.uncontested(node, s.fresh.point)
            ):
                return False
            robot = np.asarray(pose[:2])
            grid = node.grid_info()
            size = node._approach_track_size(s.track)
            limit = min(node.confirm_max_range_m, node._approach_max_distance(1.8))
            for target in (fresh, fused):
                xy = target[:2]
                spec = node._approach_framing_spec(target[2], size)
                if (
                    not spec
                    or not _calibrated(node, spec[-1])
                    or not 0 < size < math.inf
                    or not s.uncontested(node, target)
                    or not 0.65 < math.dist(self.xy, xy) < limit
                    or not line_of_sight(*grid, robot, xy)
                    or not line_of_sight(*grid, self.xy, xy)
                    or not _approach_cache_valid(*grid, robot, xy, self.xy, 0.65, limit, True, self.normal, spec)
                ):
                    return False
                # The camera looks along the measured heading here and along the
                # commanded heading at the goal, not at two independently centred
                # targets. Hold both to the goal's band, and re-read both focal lengths.
                z, side, k, w, h, tol, yaw_tol, margin = spec
                for at, heading in ((robot, pose[2]), (self.xy, self.yaw)):
                    if not corners_in_frame_mask(
                        [at],
                        xy,
                        z,
                        side,
                        self.normal,
                        k,
                        w,
                        h,
                        aim_xy=at + (math.cos(heading), math.sin(heading)),
                        xy_tol=tol,
                        yaw_tol=yaw_tol,
                        margin_px=margin,
                    )[0]:
                        return False
            return (
                node.map_version == self.version
                and s.live(node, outgoing=outgoing)
                and s.quality()
                and not s.expired(node)
                and 0 <= node.now() - self.stamp <= 2
                and node.now() + self.eta < s.started + node.limit
                and self.scan.matches(node)
            )
        except _INVALID:
            return False

    def commit(self, node, s):
        # Only a real transport request changes the native attempt history.
        self.sent = True
        node.attempts[s.mid] = node.action_start
        s.track["attempt_count"] += 1
        if node.approach_bearing_cycle:
            views = s.track.setdefault("approach_views", [])
            views.append(self.xy.copy())
            del views[:-8]
        node._record_hyp_approach_view(s.track, self.xy)


def _plan(node, s):
    scan = _ScanPlan(node)
    if (
        not node.adaptive
        or not node.approach_confirm_range_cap
        or not 0 < node.max_w <= 0.4
        or not 0 < node.confirm_max_range_m <= 1.65
        or node._blocked_scan_at_current_pose()
    ):
        return None
    tr = s.track
    # This predicate uses 'now' only for needs_inspection's 25 s cooldown.
    # Preserve the true attempt, alias, retirement and different-view checks.
    eligible, different = node._approach_candidate_state(
        s.mid, tr, max(node.now(), s.attempt + 25.001), mutate=False
    )
    if not eligible:
        return None
    pose, version = node._pose(), node.map_version
    target = s.projected(node, pose)
    robot = np.asarray(pose[:2])
    grid = node.grid_info()
    if not line_of_sight(*grid, robot, target[:2]):
        return None
    p, normal, standoff, bearing = node.target_view(tr)
    if (
        normal is None
        or np.shape(normal) != (2,)
        or not np.isfinite(normal).all()
        or not np.isfinite(p).all()
        or math.dist(p, target) > 0.10
        or not line_of_sight(*grid, robot, p[:2])
    ):
        return None
    size = node._approach_track_size(tr)
    spec = node._approach_framing_spec(p[2], size)
    if spec is None or not _calibrated(node, spec[-1]) or not 0 < size < math.inf:
        return None
    opts = {"target_z": float(p[2]), "target_size": size}
    prior = tr.get("approach_views") or []
    if prior and node.approach_bearing_cycle:
        opts["avoid_points"] = prior
    if different:
        opts.update(
            strict_view_angle_rad=math.radians(node.approach_retry_min_angle_deg),
            view_angle_points=tr.get("hyp_approach_views") or prior,
        )
    # Never reuse a cached endpoint for an expedited inspection.
    cache, old_version = node.approach_cache, node._approach_cache_version
    node.approach_cache = {}
    try:
        xy = node.approach(*grid, robot, p[:2], normal, standoff, bearing, **opts)
    finally:
        node.approach_cache, node._approach_cache_version = cache, old_version
    if (
        xy is None
        or not np.isfinite(xy).all()
        or math.dist(xy, robot) < 0.12
        or any(math.dist(xy, previous) < 0.12 for previous in prior)
        or not node._allowed(xy)[0]
        or not node._goal_mask([xy], *grid, node.approach_goal_clearance, node.virtual_clearance, soft=True)[0]
    ):
        return None
    yaw = math.atan2(p[1] - xy[1], p[0] - xy[0])
    heading = math.atan2(xy[1] - robot[1], xy[0] - robot[0])
    turn = abs(_wrap(heading - pose[2])) + abs(_wrap(yaw - heading))
    eta = node._l1_pull_eta(*grid, robot, xy) + turn / min(0.4, node.max_w) + 2.0
    if not 0 < eta < node.started + node.limit - node.now():
        return None
    plan = _Plan(np.asarray(xy), yaw, bearing, pose, p.copy(), normal.copy(), version, eta, s.fresh.stamp, scan)
    return plan if plan.valid(node, s) else None
