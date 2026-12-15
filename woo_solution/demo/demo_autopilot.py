#!/usr/bin/env python3
"""v13 Isaac autopilot with the real-robot adaptations needed for the demo.

Unchanged from the Isaac run: frontier/visibility exploration, ArUco track
confirmation (>=5 quality views over >=0.8 s, <=1.9 m approach), result files.
Adapted here only:
  * marker tracks are kept in the SLAM map frame using map<-odom at each
    observation's image timestamp so wheel-odometry yaw drift during spins
    neither splits tracks nor biases final marker coordinates;
  * Spin and NavigateToPose timeouts scale with the configured speed limits
    instead of Isaac's fixed 0.20 m/s / 25 s assumptions;
  * at mission start the map->odom and map->base_link transforms are recorded
    to origin_check.json to verify the start-pose map-origin rule;
  * exploration goals that Nav2 aborts or that time out become run-local
    blocked zones (blocked_zones.py): later frontier/coverage candidates near
    them are skipped, so mirrors and glass that SLAM sees as open space stop
    absorbing the time limit. No prior map is used. Nav2-aborted frontiers
    block 3.5 m, time-outs and failed camera viewpoints 1.5 m;
  * camera viewpoints within 3 m of path that still see unseen floor-reaching
    surface are visited before the next LiDAR frontier (local_views.py; at
    most 3 in a row while frontiers remain). v13 only did this after every
    frontier was gone, which never happens in a large room with glass;
  * depth frames taken while turning faster than `blur_angular` do not mark
    surfaces as seen (they are too smeared for ArUco decoding at 6 fps), and
    the Spin (scan) behaviour runs at `scan_angular` instead of max_angular;
  * dead ends (retrace.py): breadcrumbs of the driven path are kept; after 2
    failed goals without 0.3 m of progress, or 40 s of an active goal without
    progress, the robot reverses along the breadcrumbs (<= 0.6 m, 0.06 m/s,
    /demo/recovery_cmd -> guard), then Nav2 drives it ~1.5 m further back
    along the same breadcrumbs and exploration resumes with the dead end
    blocked (1.5 m);
  * marker pull: when a marker was seen (track exists, not confirmed) but the
    map does not yet offer a viewpoint for v13's inspection, the next goal is
    the reachable cell closest to it (at most 2 pulls per marker, only if it
    gets >= 1 m closer). Run 3 saw ID 42 at 6.6 m and then explored away;
  * development-only glass guard (prior_room_node.py, glass_scan_wall.py,
    `demo.sh start --dev-glass-guard`; the final demo runs without it): at the
    demo people stand in front of the mirror and the glass, so practice treats
    them as walls. Once the live map is registered to the 11-06 studio map, the
    mirror/glass wall (found from the field runs' phantom space) is inserted into
    the LiDAR scan used by SLAM, costmaps and the guard, exploration goals
    (frontier, camera viewpoint, coverage, marker pull) behind it and within
    `room_inner_margin` (0.45 m) of it are skipped, and it goes into the
    virtual-obstacle layer. Raised lockers only with `room_scope: glass_lockers`
    (nobody stands there at the demo); `room` = old whole-room restriction;
    `zone` = practice band along one wall (prior/make_zone.py); with `zone`,
    until the registration locks only goals within `zone_prelock_radius` (1.0 m)
    of the start are allowed (start inside the band). A full hold deadlocked in
    SIL (no motion -> map too small to register); real run 5 moved ~1 m and
    locked at 41 s. Otherwise unregistered = no limit;
  * stop-and-look scans (`scan_mode: stepped`): a scan is split into
    `scan_step` rad turns at full speed with `scan_dwell` s still in between.
    Real frames decode only while blur < one marker module (edge/7 px), so a
    continuous spin limits range; still frames decode up to ~7 m (0.19 m tag);
  * recovery reverses straight back when there is no room to turn, up to
    `retrace_reverse_max` (1.2 m), and finishes once there is room to turn;
  * virtual obstacles (/demo/virtual_obstacles, PointCloud2 in map, own costmap
    layer that LiDAR rays cannot clear): every Create3 bump while LiDAR showed
    free space ahead becomes a 1.2 m wall segment across the heading, and the
    locked room boundary is added as a wall. A bump also blocks the current goal
    (2.5 m) and starts the retrace recovery at once. SIL field replica: the robot
    hit the mirror wall 123-182 times per run without this;
  * bump walls (bump_walls.py): two such bumps 0.3-3 m apart on one line become
    one wall extended to the next mapped obstacle; goals behind it are skipped
    (SIL start A: 6-7 bumps on the same mirror without this);
  * no-progress give-up (m-explore-ros2 `progress_timeout`): a navigation goal
    whose straight-line distance has not shrunk by `progress_min_gain` (0.25 m)
    for `progress_timeout` (30 s) is cancelled and its spot blocked (1.0 m);
    field run 1 lost 295 s on six explore goals that ran out of time;
  * camera seen-range (`camera_seen_range`, 3.0 m): v13 marks walls as seen by
    the camera only within 2.0 m and picks viewpoints with the same 2 m model,
    so it drives within 2 m of every wall (SIL start A: ~300 s and 14 goals in
    the west third, the east marker never reached). Real frames: a still 0.19 m
    tag decodes to ~7 m and meets the 21 px confirm edge to ~4 m head-on. Depth
    frames taken while turning slower than `still_angular` (0.15 rad/s) mark
    surfaces up to 3.0 m; faster frames keep 2.0 m; the viewpoint planner uses
    3.0 m (stop-and-look scans make its views still frames);
  * global camera views between frontiers (OFF by default, `global_view_every` 0;
    tried with 2 after 90 s, `global_view_min_gain` 15 cells): v13 visits camera
    viewpoints only when no LiDAR frontier is left, and mirror/glass phantom
    frontiers never run out. SIL start A: the east third was 85% LiDAR-mapped but
    its walls were never in camera view, so ID 42 was missed in every version.
    After 90 s, every 2 consecutive frontier goals are followed by the
    whole-map best camera viewpoint (same gain/(1+0.5*path) score as v13's
    coverage planner, no 3 m radius), if it would show >= 15 unseen cells.
    SIL: the best view was the south-east corner, not ID 42 (north-east); no gain;
  * bump back-off: a bump recovery ends right after reversing when the robot
    has room to turn (guard radial >= 0.30 m); only dead ends (stuck, idle,
    blocked start) also retrace 1.5 m with Nav2. SIL start A: the retrace part
    of 5-7 bump recoveries took 58-84 s while radial after reversing was
    0.44-2.1 m;
  * idle escape: `idle_escape_sec` (30 s) without any navigation goal (v13
    found nothing to explore) -> 1st: drop failure zones except bumps/dead
    ends and rescan, 2nd: retrace the driven path, later: drop all but bump
    zones and rescan (at most `idle_escape_max` times). After the first rescan, three
    stationary zero-ray scans followed by exhausted ordinary plans can advance stage 2
    from 30 s to as early as 8 s. SIL: an enclosed start
    looped on scan_skipped 233 times.
"""

import copy
import faulthandler
import json
from collections import deque
import math
import os
import sys
import time

import autopilot_package.autopilot as v13
import cv2
import numpy as np
import rclpy
from autopilot_package.autopilot import Autopilot
from osp_tb4.core import (cells_to_world, geodesic_field, line_of_sight, safe_grid,
                          snap_target_to_surface, transform_point, world_to_cell)
from geometry_msgs.msg import TwistStamped
from sensor_msgs.msg import LaserScan, PointCloud2
from sensor_msgs_py import point_cloud2
from builtin_interfaces.msg import Time as Stamp
from std_msgs.msg import Header
from nav_msgs.msg import OccupancyGrid, Odometry, Path as NavPath
from nav2_msgs.action import Spin
from rclpy.clock import Clock, ClockType
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from std_msgs.msg import String
from tf2_ros import TransformException
from visualization_msgs.msg import Marker, MarkerArray

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bumper_escape import BumperEscape, contact_bearing
from blocked_zones import BlockedZones  # noqa: E402
from optical_leg import optical_options
from camera_framing import CAM_Z, MAX_STANDOFF, framed_standoff, framing_distance  # noqa: E402
from camera_framing import decode_band
from furniture_ends import DWELL_MIN, FurnitureEnds, choose_look
from local_views import face_viewpoints, furniture_end_poses, furniture_route_costs
from local_views import perimeter_route_costs
from visit_memory import VisitMemory
from marker_pulls import PullLedger, different_viewpoint
from make_params import EXPLORATION_DEFAULTS, exploration_params
import perimeter as boundary_search
from raised_surfaces import RaisedLayer  # noqa: E402
from view_incidence import ViewIncidence  # noqa: E402
from bump_walls import BumpWalls  # noqa: E402
from local_views import (camera_view_goals, count_unknown_within_radius, coverage_view_goals,  # noqa: E402
                         dedup_scored_views, doorway_passage_mask, frontier_goals_outside,
                         local_camera_views, marker_pull_goal)
from retrace import StuckMonitor, Trail, open_sector_escape_yaw, reverse_command  # noqa: E402
import sweep_planner as sweep
from tsp_planner import deduplicate_candidates, plan_tsp_order
from prior_room import PriorRoom  # noqa: E402
from room_end_filter import RoomEndFilter  # noqa: E402

if os.environ.get("TB4_CPP_VIS") == "1":
    import cpp_visibility
    cpp_visibility.install()

NAV_KINDS = ("explore", "coverage", "structure_view")
ROBOT_OFFLINE_S = 2.0   # no /odom for this long: the robot is not reporting, so goals and failures mean nothing
EXEC_STALL_S = 0.5      # heartbeat gap that means this node's executor was busy, not that /odom stopped
EXEC_STALL_EVENT_S = 1.0  # stalls at least this long are written to events.jsonl
TRACK_GATE_M = 0.6      # Autopilot.observations drops a marker view this far from the track's median
RESEED_VIEWS = 5        # consecutive dropped views that restart an unconfirmed track ...
RESEED_SPREAD_M = 0.30  # ... when each lies within this distance of their median ...
RESEED_WINDOW_S = 10.0  # ... and the oldest is no older than this


def first_occupied_along(grid, res, origin, cam, u, start, end):
    """First known obstacle on the ray. Unknown space invalidates the sightline."""
    if grid is None or origin is None or res is None or res <= 0 or not np.isfinite(res) or start < 0:
        return None
    if not (math.isfinite(end) and end > start and np.isfinite(cam).all() and np.isfinite(u).all()):
        return None
    # As in core.line_of_sight, sample at half-cell spacing in the rotated map frame.
    cs, sn = math.cos(origin[2]), math.sin(origin[2])
    rotation = np.array([[cs, sn], [-sn, cs]])
    base = rotation @ (np.asarray(cam) - origin[:2])
    direction = rotation @ u
    h, w = grid.shape
    for xy in (base, base + direction * end):
        if not (0 <= xy[0] < w * res and 0 <= xy[1] < h * res):
            return None
    if np.linalg.norm(direction) < 1e-9:
        return None
    distances = np.arange(start, end, res * .5)
    cols, rows = np.floor((base + distances[:, None] * direction) / res).astype(int).T
    if np.any((cols < 0) | (cols >= w) | (rows < 0) | (rows >= h)):
        return None
    cells = grid[rows, cols]
    blocked = np.flatnonzero((cells < 0) | (cells >= 65))
    if len(blocked) and cells[blocked[0]] >= 65:
        return float(distances[blocked[0]])
    return None


def reseed_views(points, alt, xyz, stamp, views=RESEED_VIEWS, spread=RESEED_SPREAD_M, window=RESEED_WINDOW_S,
                 gate=TRACK_GATE_M, *, far=None):
    """True when the dropped views in `alt` (this one is appended) should replace a track's `points`.

    A track started from far away or during a turn can sit more than the gate from the marker. The parent
    then drops every later view for good: SIL W3d M720 rw_E_v2_s25 kept 5 views taken from 8 m at 35 s,
    dropped the 549 sharp frames that followed (robot as close as 0.53 m) and never confirmed the marker.
    Dropped views that keep agreeing with each other are the marker; the track is the outlier.
    A view inside the gate empties `alt`, so the dropped views have to be consecutive.
    """
    xyz = np.asarray(xyz, dtype=float)
    if not len(points) or np.linalg.norm(xyz - np.median(np.asarray(points), axis=0)) <= gate:
        alt.clear()
        if far is not None:
            far[0].clear()
        return False
    if alt and stamp <= alt[-1][0]:
        return False
    alt.append((stamp, xyz))
    if far is not None:
        # Same maxlen, append point and reset points as alt, even before the dead-time threshold.
        cams, sample, far_m, k = far
        cams.append(sample())
    if len(alt) < views or stamp - alt[0][0] > window:
        return False
    cluster = np.asarray([p for _, p in alt])
    if far is not None and far_m is not None and len(cams) == len(alt):
        # point_ranges uses optical depth when available. Use that same range
        # for the spread allowance. Map XY determines direction only.
        if all(cam is not None and np.shape(cam) == (2,) and all(math.isfinite(v) for v in cam)
               and math.isfinite(depth) and depth > 0. for cam, depth in cams):
            r = float(np.median([depth for _, depth in cams]))
            med = np.median(cluster, axis=0)
            ray = med[:2] - np.mean([cam for cam, _ in cams], axis=0)
            length = np.linalg.norm(ray)
            if math.isfinite(r) and r >= far_m and math.isfinite(length) and length > 1e-9:
                delta = cluster - med
                along = np.abs(delta[:, :2] @ (ray / length))
                cross = np.sqrt(np.maximum(0., (delta ** 2).sum(axis=1) - along ** 2))
                return bool(cross.max() <= spread and along.max() <= spread + k * r * r)
    return bool(np.linalg.norm(cluster - np.median(cluster, axis=0), axis=1).max() <= spread)


def odom_stale(now, odom_wall, exec_beat, exec_resume, after=ROBOT_OFFLINE_S, stall=EXEC_STALL_S):
    """(offline, exec_resume): /odom missing for `after` s of *responsive* executor time.

    /odom is timestamped when its callback runs, so while one callback blocks the single-threaded
    executor (field run 20261120_201857: viewpoint planning, 3.4 s) the age grows although the
    messages keep arriving in the queue. When the heartbeat is older than `stall`, the executor has
    just come back, so the clock restarts at `now` and queued /odom gets the chance to run first.
    """
    if exec_beat > 0 and now - exec_beat > stall:
        exec_resume = now
    return odom_wall > 0 and now - max(odom_wall, exec_resume) > after, exec_resume


def _measured_with_heartbeat(node, name, fn):
    """Run `node.measured(name, fn)` bracketed by `_exec_heartbeat()` when available."""
    hb = getattr(node, "_exec_heartbeat", None)
    if callable(hb):
        hb()
    try:
        return node.measured(name, fn)
    finally:
        hb = getattr(node, "_exec_heartbeat", None)
        if callable(hb):
            hb()


def _reacquire_can_act(node, mid, track, grid, res, origin, robot, now):
    """Return True if Autopilot._reacquire_tick would hold or dispatch a view for `mid`."""
    qstamps = track.get("quality_stamps") or ()
    stamp = track.get("near_quality_stamp", -math.inf)
    if (qstamps and stamp == qstamps[-1] and 0 <= now - stamp <= .75
            and now - track.get("last_reacquire_hold", -math.inf) >= 6.):
        return True
    started = getattr(node, "started", None)
    limit = getattr(node, "limit", None)
    if started is None or limit is None:
        return False
    remaining = started + limit - now
    speed = getattr(node, "travel_speed", .20)
    camera_k = getattr(node, "camera_k", None)
    height_px = getattr(node, "reacquire_height_px", None)
    previous = track.get("reacquire_views") or ()
    stale_glimpse = len(qstamps) < 5 and bool(qstamps) and now - qstamps[-1] > 12.
    if (speed <= 0 or remaining <= 1.7 or camera_k is None or not height_px
            or len(previous) >= (1 if stale_glimpse else 3)
            or now < track.get("reacquire_after", -math.inf)
            or not track.get("quality_points")
            or not track.get("normals") or not track.get("sizes")
            or not callable(getattr(node, "target_view", None))
            or not callable(getattr(node, "tf_point", None))):
        return False
    try:
        _, normal, standoff, _ = node.target_view(track)
        target = node.tf_point(np.median(track["quality_points"], axis=0))
    except TransformException:
        return False
    scene = grid
    raised = getattr(node, "raised", None)
    if raised is not None and hasattr(raised, "augment"):
        scene = raised.augment(scene, res, origin, key=getattr(node, "map_version", 0))
    size_fn = getattr(node, "_size_estimate", None)
    size = size_fn(track) if callable(size_fn) else float(np.median(track["sizes"]))

    def eligible(pts):
        mask_fn = getattr(node, "_goal_mask", None)
        if callable(mask_fn):
            return mask_fn(
                pts, grid, res, origin,
                getattr(node, "scan_clearance", 0.0),
                getattr(node, "virtual_clearance", 0.0),
                soft=True,
            )
        return np.ones(len(pts), dtype=bool)

    reacq_kw = {}
    if bool(getattr(node, "approach_confirm_range_cap", False)):
        max_fn = getattr(node, "_approach_max_distance", None)
        if callable(max_fn):
            reacq_kw["max_distance"] = max_fn(1.75)
        else:
            confirm_max = float(getattr(node, "confirm_max_range_m", 1.9))
            margin = float(getattr(node, "approach_confirm_margin_m", 0.14))
            reacq_kw["max_distance"] = max(0.75, min(1.75, confirm_max - CAM_BACK - margin))
        near_fn = getattr(node, "_reacquire_near_margin", None)
        reacq_kw["near_margin"] = (
            near_fn() if callable(near_fn)
            else max(0.12, float(getattr(node, "approach_confirm_margin_m", 0.14)))
        )
    return v13.reacquire_view(
        scene, res, origin, robot, target, normal, standoff, size,
        camera_k, height_px, previous, eligible, min(remaining - 1.7, 45.) * speed,
        **reacq_kw,
    ) is not None


def _direct_inspection_ready(node, mid, grid, res, origin, robot, now):
    """Return True when super().tick() can directly inspect or reacquire `mid` right now."""
    if (now < getattr(node, "observe_until", 0.0)
            or getattr(node, "goal", None) is not None
            or getattr(node, "pending", False)):
        return False
    track = node.tracks.get(mid)
    if track is None or track.get("attempt_count", 0) != 0:
        return False
    reacquire_fn = getattr(node, "_reacquire_tracks", None)
    if getattr(node, "marker_reacquire", False) and callable(reacquire_fn):
        try:
            in_reacquire = mid in reacquire_fn()
        except TransformException:
            in_reacquire = False
        if in_reacquire:
            if _reacquire_can_act(node, mid, track, grid, res, origin, robot, now):
                return True
            if (getattr(node, "camera_k", None) is not None
                    and track.get("normals") and track.get("sizes")):
                return False
    if not (callable(getattr(node, "target_view", None))
            and callable(getattr(node, "approach", None))):
        return False
    stamps = track.get("stamps") or ()
    if not stamps:
        return False
    attempts = getattr(node, "attempts", None)
    last_attempt = attempts.get(mid, -100.0) if hasattr(attempts, "get") else -100.0
    last_seen = stamps[-1]
    if not v13.needs_inspection(
            len(track.get("points") or ()),
            len(track.get("quality_points") or ()),
            last_seen, last_attempt, now):
        return False
    try:
        p, normal, standoff, bearing = node.target_view(track)
        dist = math.hypot(float(robot[0]) - float(p[0]), float(robot[1]) - float(p[1]))
        if not (track.get("quality_points") or dist <= 3.0):
            return False
        need = None
        cap_on = bool(getattr(node, "approach_confirm_range_cap", False))
        ap_kw = {}
        if (np.asarray(p).size >= 3 and (getattr(node, "real_framing", False) or getattr(node, "size_agnostic", False) or cap_on)
                and getattr(node, "camera_k", None) is not None
                and (getattr(node, "camera_height_px", None) or getattr(node, "reacquire_height_px", None))):
            sizes = track.get("sizes") or ()
            size = (float(np.median(sizes)) if sizes
                    else (getattr(node, "size_max", 0.0) if getattr(node, "size_agnostic", False) else 0.0))
            if cap_on and size > 0.0:
                ap_kw["target_z"] = float(p[2])
                ap_kw["target_size"] = size
            elif getattr(node, "real_framing", False) or getattr(node, "size_agnostic", False):
                need = framing_distance(float(p[2]), size, node.camera_k, node.camera_height_px)
                if need is not None and standoff + 0.05 < need:
                    return False
        xy = node.approach(grid, res, origin, robot, p[:2], normal, standoff, bearing, **ap_kw)
        if xy is None:
            return False
        if need is not None and math.hypot(float(xy[0]) - float(p[0]), float(xy[1]) - float(p[1])) + 0.05 < need:
            return False
        return True
    except TransformException:
        return False

ISAAC_PLANNING_SPEED = 0.20  # speed assumed by v13's timeout formula


def _yaw_from_quat(q) -> float:
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def _cells(xy, res, origin):
    """world_to_cell for many points: (rows, cols)."""
    xy = np.atleast_2d(np.asarray(xy, float))
    dx, dy = xy[:, 0] - origin[0], xy[:, 1] - origin[1]
    a = float(origin[2])
    rows = np.floor((-math.sin(a) * dx + math.cos(a) * dy) / res).astype(int)
    cols = np.floor((math.cos(a) * dx + math.sin(a) * dy) / res).astype(int)
    return rows, cols


class FollowPathHandoff:
    """Cancel a controller goal that outlives a failed NavigateToPose action."""

    MAX_WAIT_S = 1.5

    def __init__(self, node):
        from action_msgs.msg import GoalStatusArray
        from action_msgs.srv import CancelGoal

        self.node = node
        self.request_type = CancelGoal.Request
        self.client = node.create_client(CancelGoal, '/follow_path/_action/cancel_goal')
        qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE,
                         durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.subscription = node.create_subscription(
            GoalStatusArray, '/follow_path/_action/status', self.on_status, qos)
        self.active = False
        self.pending = False
        self.future = None
        self.started_at = 0.0
        self.sent_at = 0.0
        self.acknowledged = False

    def on_status(self, msg):
        self.active = any(item.status in (1, 2, 3) for item in msg.status_list)

    def start(self):
        self.started_at = time.monotonic()
        if not self.active:
            self.pending = False
            self.future = None
            self.acknowledged = False
            return
        self.pending = True
        self.future = None
        self.acknowledged = False
        self.sent_at = 0.0
        self.node.event('follow_path_handoff_started', active=self.active)
        if self.client.service_is_ready():
            self.future = self.client.call_async(self.request_type())
            self.sent_at = self.started_at

    def wait(self):
        if not self.pending:
            return False
        now = time.monotonic()
        if self.future is not None and self.future.done():
            try:
                response = self.future.result()
                self.acknowledged = response is not None and response.return_code == 0
            except Exception:
                self.acknowledged = False
            self.future = None
        if not self.active:
            self.pending = False
            self.node.event('follow_path_handoff_complete')
            return False
        if now - self.started_at >= self.MAX_WAIT_S:
            self.pending = False
            self.node.event('follow_path_handoff_timeout', active=self.active, acknowledged=self.acknowledged)
            return False
        if self.future is not None and now - self.sent_at >= 1.0:
            self.future = None
        if self.future is None and now - self.sent_at >= 0.5:
            if self.client.service_is_ready():
                self.future = self.client.call_async(self.request_type())
                self.sent_at = now
                self.acknowledged = False
        return True


class DemoAutopilot(Autopilot):
    def create_subscription(self, msg_type, topic, callback, qos_profile, **kwargs):
        if os.environ.get("TB4_WIRED") == "1" and topic in (
                "/oakd/stereo/image_raw", "/oakd/rgb/camera_info"):
            qos_profile = QoSProfile(depth=5, reliability=ReliabilityPolicy.RELIABLE,
                                     durability=DurabilityPolicy.VOLATILE)
        return super().create_subscription(msg_type, topic, callback, qos_profile, **kwargs)

    def __init__(self):
        super().__init__()
        mode = self.declare_parameter('frontier_arrival_component', 'off').value
        self.arrival_component = None
        if mode != 'off':
            from arrival_component_runtime import Component
            self.arrival_component = Component(self, mode)
        self.optical_leg_mode = self.declare_parameter("optical_leg_mode", "off").value
        if self.optical_leg_mode not in ("off", "coverage", "coverage_frontiers"):
            raise ValueError("invalid optical_leg_mode")
        self.observed_novel_mask = self.visibility.novel_mask
        self.travel_speed = float(self.declare_parameter("travel_speed", 0.15).value)
        self.max_w = float(self.declare_parameter("max_angular", 0.5).value)
        self.origin_checked = False
        self.scan_w = float(self.declare_parameter("scan_angular", 0.0).value) or self.max_w
        blur_param = float(self.declare_parameter("blur_angular", -1.0).value)
        self.blur_w = min(0.45, max(0.35, self.max_w + 0.07)) if blur_param < 0 else blur_param
        self.seen_range = float(self.declare_parameter("camera_seen_range", 3.0).value)
        # Inspection distance from the real camera_info (camera_framing.py); False = v13's 30 deg framing.
        self.real_framing = bool(self.declare_parameter("real_camera_framing", True).value)
        self.camera_height_px = None
        self._too_high_logged = set()
        self.still_w = float(self.declare_parameter("still_angular", 0.15).value)
        self.moving_range = self.visibility.max_range          # v13: 2.0 m
        # Raised objects seen only by the depth camera (desk ends, chair backs) as camera-view
        # targets for the viewpoint planner only (raised_surfaces.py). 0 = off (v13 behaviour).
        self.raised_range = float(self.declare_parameter("raised_view_range", 5.0).value)
        self.furniture_end_looks = bool(self.declare_parameter("furniture_end_looks", False).value)
        from end_batch import Batch
        self.batch = Batch() if self.declare_parameter("end_batch", False).value else None
        self.end_batch_budget = float(self.declare_parameter("end_batch_budget_s", 60.).value)  # seconds per batch (60 = original)
        self.furniture_end_looks |= self.batch is not None
        self.transit = None
        if self.declare_parameter('transit_surface_glance', False).value:
            from transit_glance import TransitGlance
            self.transit = TransitGlance()
            self._transit_stamp = None
            self._transit_still = False
        self.weak_holder = None
        if self.declare_parameter('weak_visual_cue', False).value:
            from transit_glance import WeakCueHolder
            self.weak_holder = WeakCueHolder(self)
            self._transit_stamp = None
            self._transit_still = False
        self.far_bearing_passive_bias = bool(self.declare_parameter("far_bearing_passive_bias", False).value)
        self.unexplored_region_unblock_retry_once = bool(
            self.declare_parameter("unexplored_region_unblock_retry_once", False).value)
        if self.far_bearing_passive_bias:
            from far_unexplored_guard import PassiveBearings
            self._far_bearings = PassiveBearings()
        # v3.2 (default off): gate-rejected decodes as one 'go look there' goal per ID; never a confirmation.
        self.marker_hints = None
        if self.declare_parameter('marker_hints', False).value:
            from marker_hints import MarkerHintHolder, ROW_UNIFORM_IDS
            p = lambda name, default: self.declare_parameter(name, default).value
            self.marker_hints = MarkerHintHolder(
                self, min_px=float(p('marker_hint_min_px', 12.0)),
                deny_ids=[int(i) for i in p('marker_hint_deny_ids', list(ROW_UNIFORM_IDS))],
                min_sightings=int(p('marker_hint_min_sightings', 2)),
                window_s=float(p('marker_hint_window_s', 30.0)),
                bearing_tol_deg=float(p('marker_hint_bearing_tol_deg', 6.0)),
                ttl_s=float(p('marker_hint_ttl_s', 20.0)),
                standoff_m=float(p('marker_hint_standoff_m', 1.8)),
                max_range_m=float(p('marker_hint_max_range_m', 8.0)),
                goal_cap_s=float(p('marker_hint_goal_cap_s', 45.0)),
                max_goals=int(p('marker_hint_max_goals', 4)),
                cooldown_s=float(p('marker_hint_cooldown_s', 15.0)),
                min_remaining_s=float(p('marker_hint_min_remaining_s', 40.0)))
        self.abeam_glance = bool(self.declare_parameter('abeam_glance', False).value)
        self.face_coverage = bool(self.declare_parameter('face_coverage', False).value)
        self.surface_route = None
        self._route_depth_still = False
        interleaved = self.declare_parameter('surface_route_interleaved', False).value
        survey = self.declare_parameter('structure_survey', False).value
        surface_route = self.declare_parameter('surface_route', False).value
        self.corner_route = None
        legacy_corner = self.declare_parameter('box_corner_probe', False).value
        outline = self.declare_parameter('outline_inspection', False).value
        self.outline_route = None
        self.outline_frontier_cooldown_s = max(0.0, float(self.declare_parameter('outline_frontier_cooldown_s', 0.0).value))
        self.outline_frontier_max_path_m = max(0.0, float(self.declare_parameter('outline_frontier_max_path_m', 0.0).value))
        self.outline_frontier_max_goals = max(0, int(self.declare_parameter('outline_frontier_max_goals', 0).value))
        self.outline_defer_while_frontiers = bool(self.declare_parameter('outline_defer_while_frontiers', False).value)
        self.outline_dwell_cap_s = max(0.0, float(self.declare_parameter('outline_dwell_cap_s', 2.4).value))
        self.outline_phase2_cooldown_s = max(0.0, float(self.declare_parameter('outline_phase2_cooldown_s', 0.0).value))
        self.outline_tail_interleave = bool(self.declare_parameter('outline_tail_interleave', False).value)
        self.outline_skip_seen_visibility = bool(self.declare_parameter('outline_skip_seen_visibility', False).value)
        if legacy_corner or outline:
            radius = self.declare_parameter('corner_footprint_radius', 0.).value
            if outline:
                from outline_inspection import OutlineInspection
                self.outline_route = self.corner_route = OutlineInspection(
                    radius, max_goals=16, cooldown_s=6.0, max_path=7.5, sense_radius=9.0,
                    frontier_cooldown_s=self.outline_frontier_cooldown_s,
                    frontier_max_path=self.outline_frontier_max_path_m,
                    frontier_max_goals=self.outline_frontier_max_goals,
                    defer_while_frontiers=self.outline_defer_while_frontiers,
                    dwell_cap_s=self.outline_dwell_cap_s,
                    phase2_cooldown_s=self.outline_phase2_cooldown_s,
                    tail_interleave=self.outline_tail_interleave,
                )
            else:
                from corner_route import CornerRoute
                self.corner_route = CornerRoute(radius)
            self.surface_route = self.corner_route
            self.create_subscription(Header, '/demo/corner_rgbd_pair',
                                     lambda h: self.corner_route.paired(self,h), qos_profile_sensor_data)
        elif survey:
            from structure_survey import StructureSurvey
            self.surface_route = StructureSurvey()
        elif surface_route or interleaved:
            from surface_route import InterleavedRoute, SurfaceRoute
            self.surface_route = InterleavedRoute() if interleaved else SurfaceRoute()
        end_margin = float(self.declare_parameter('end_strip_margin_m', 2.2).value)
        self.end_strip_max_s = float(self.declare_parameter('end_strip_max_s', 210.0).value)
        self.end_strip_soft_weight = float(self.declare_parameter('end_strip_soft_weight', 0.0).value)
        self.end_strip_unlock_on_last_marker = bool(self.declare_parameter('end_strip_unlock_on_last_marker', False).value)
        self.structure_views_enabled = bool(self.declare_parameter('structure_views_enabled', True).value)
        self.outline_skip_inspected_structures = str(
            self.declare_parameter('outline_skip_inspected_structures', 'confirmed').value
        )
        self.end_filter = RoomEndFilter(margin_m=end_margin) if end_margin > 0 else None
        self.optical_alignment = None
        if self.declare_parameter('optical_structure_alignment', False).value:
            from optical_alignment import OpticalAlignment
            self.optical_alignment = OpticalAlignment()
        self.arrival_enabled = self.declare_parameter('arrival_face_yaw', False).value
        self.arrival_budget = float(self.declare_parameter('arrival_face_max_turn_s', 4.).value)
        self.arrival_range = float(self.declare_parameter('arrival_face_range_m', 0.).value)
        self.arrival_turn_overhead_s = float(self.declare_parameter('arrival_face_turn_overhead_s', 0.0).value)
        if not all(math.isfinite(v) and v >= 0 for v in (self.arrival_budget, self.arrival_range, self.arrival_turn_overhead_s)):
            raise ValueError('arrival turn budget, range, and overhead must be finite and nonnegative')
        # M2: Near unread compact-obstacle & protrusion head-on look-back (flag-gated, default off)
        self.compact_lookback_enabled = bool(self.declare_parameter('compact_lookback_enabled', False).value)
        self.compact_lookback_turn_all_phases = bool(self.declare_parameter('compact_lookback_turn_all_phases', False).value)
        self.compact_lookback_only_last_marker = bool(self.declare_parameter('compact_lookback_only_last_marker', True).value)
        self.compact_lookback_pass_radius_m = float(self.declare_parameter('compact_lookback_pass_radius_m', 2.5).value)
        self.compact_lookback_max_detour_m = float(self.declare_parameter('compact_lookback_max_detour_m', 3.5).value)
        self.compact_lookback_in_place_min_m = float(self.declare_parameter('compact_lookback_in_place_min_m', 0.80).value)
        if not math.isfinite(self.compact_lookback_in_place_min_m) or self.compact_lookback_in_place_min_m < 0.25:
            raise ValueError('compact_lookback_in_place_min_m must be finite and >= 0.25')
        self.compact_lookback_in_place_max_m = float(self.declare_parameter('compact_lookback_in_place_max_m', 3.0).value)
        self.compact_lookback_close_miss_cooldown_s = float(
            self.declare_parameter('compact_lookback_close_miss_cooldown_s', 0.0).value)
        if not math.isfinite(self.compact_lookback_close_miss_cooldown_s) or self.compact_lookback_close_miss_cooldown_s < 0.0:
            raise ValueError('compact_lookback_close_miss_cooldown_s must be finite and nonnegative')
        self.compact_lookback_skip_confirmed_hosts = bool(
            self.declare_parameter('compact_lookback_skip_confirmed_hosts', False).value)
        self.compact_lookback_confirmed_face_radius_m = float(
            self.declare_parameter('compact_lookback_confirmed_face_radius_m', 0.60).value)
        if not math.isfinite(self.compact_lookback_confirmed_face_radius_m) or self.compact_lookback_confirmed_face_radius_m < 0.0:
            raise ValueError('compact_lookback_confirmed_face_radius_m must be finite and nonnegative')
        self.compact_lookback_host_conn4 = bool(
            self.declare_parameter('compact_lookback_host_conn4', False).value)
        self.compact_lookback_max_nav = int(self.declare_parameter('compact_lookback_max_nav', 3).value)
        self.compact_lookback_max_turns = int(self.declare_parameter('compact_lookback_max_turns', 12).value)
        self.compact_lookback_min_face_cells = int(self.declare_parameter('compact_lookback_min_face_cells', 3).value)
        self.compact_lookback_free_normals = bool(self.declare_parameter('compact_lookback_free_normals', False).value)
        self.compact_lookback_prioritize_compact = bool(self.declare_parameter('compact_lookback_prioritize_compact', False).value)
        self.compact_lookback_min_host_span_m = float(self.declare_parameter('compact_lookback_min_host_span_m', 0.0).value)
        if not math.isfinite(self.compact_lookback_min_host_span_m) or self.compact_lookback_min_host_span_m < 0.0:
            raise ValueError('compact_lookback_min_host_span_m must be finite and nonnegative')
        self.compact_lookback_min_host_cells = max(1, int(self.declare_parameter('compact_lookback_min_host_cells', 3).value))
        self.compact_lookback_nav_after_s = float(self.declare_parameter('compact_lookback_nav_after_s', 0.0).value)
        if not math.isfinite(self.compact_lookback_nav_after_s) or self.compact_lookback_nav_after_s < 0.0:
            raise ValueError('compact_lookback_nav_after_s must be finite and nonnegative')
        self.compact_lookback_nav_after_confirmed = max(
            0, int(self.declare_parameter('compact_lookback_nav_after_confirmed', 0).value))
        self.compact_lookback_nav_gate_mode = str(
            self.declare_parameter('compact_lookback_nav_gate_mode', 'or').value or 'or'
        ).strip().lower()
        if self.compact_lookback_nav_gate_mode not in ('or', 'and'):
            raise ValueError("compact_lookback_nav_gate_mode must be 'or' or 'and'")
        self.compact_lookback_retire_failed_turn = bool(
            self.declare_parameter('compact_lookback_retire_failed_turn', False).value)
        self.compact_lookback_turn_cooldown_s = float(
            self.declare_parameter('compact_lookback_turn_cooldown_s', 0.0).value)
        if not math.isfinite(self.compact_lookback_turn_cooldown_s) or self.compact_lookback_turn_cooldown_s < 0.0:
            raise ValueError('compact_lookback_turn_cooldown_s must be finite and nonnegative')
        self.compact_lookback_choice = None
        self.compact_lookback_goal = None
        self._compact_lookback_turn_goal = None
        self._compact_lookback_nav_req = None
        self._compact_lookback_turn_req = None
        self._compact_lookback_done = set()
        self._compact_lookback_failed = set()
        self._compact_lookback_turn_cooldown = {}
        self._compact_lookback_nav_count = 0
        self._compact_lookback_turn_count = 0
        self._compact_lookback_leg_start = None
        self._compact_lookback_pending_turn = False
        self._compact_lookback_nav_checked = True
        self.nflb_enabled = bool(self.declare_parameter('nflb_enabled', False).value)
        self.nflb_after_s = float(self.declare_parameter('nflb_after_s', 300.0).value)
        if not math.isfinite(self.nflb_after_s) or self.nflb_after_s < 0.0:
            raise ValueError('nflb_after_s must be finite and nonnegative')
        self.nflb_patch_size_m = float(self.declare_parameter('nflb_patch_size_m', 0.50).value)
        if not math.isfinite(self.nflb_patch_size_m) or self.nflb_patch_size_m <= 0.0:
            raise ValueError('nflb_patch_size_m must be finite and positive')
        self.nflb_max_range_m = float(self.declare_parameter('nflb_max_range_m', 4.30).value)
        if not math.isfinite(self.nflb_max_range_m) or self.nflb_max_range_m <= 0.5:
            raise ValueError('nflb_max_range_m must be finite and > 0.5')
        self.nflb_max_incidence_deg = float(self.declare_parameter('nflb_max_incidence_deg', 60.0).value)
        if not math.isfinite(self.nflb_max_incidence_deg) or not (0.0 < self.nflb_max_incidence_deg <= 85.0):
            raise ValueError('nflb_max_incidence_deg must be finite and in (0, 85]')
        self.nflb_min_edge_px = float(self.declare_parameter('nflb_min_edge_px', 22.0).value)
        if not math.isfinite(self.nflb_min_edge_px) or self.nflb_min_edge_px < 1.0:
            raise ValueError('nflb_min_edge_px must be finite and >= 1.0')
        self.nflb_marker_size_m = float(self.declare_parameter('nflb_marker_size_m', 0.10).value)
        if not math.isfinite(self.nflb_marker_size_m) or self.nflb_marker_size_m <= 0.01:
            raise ValueError('nflb_marker_size_m must be finite and > 0.01')
        self.nflb_cancel_on_raised = bool(self.declare_parameter('nflb_cancel_on_raised', False).value)
        self.nflb_raised_cancel_radius_m = float(self.declare_parameter('nflb_raised_cancel_radius_m', 0.35).value)
        if not math.isfinite(self.nflb_raised_cancel_radius_m) or self.nflb_raised_cancel_radius_m <= 0.0:
            raise ValueError('nflb_raised_cancel_radius_m must be finite and positive')
        self.nflb_any_confirmed_after_s = float(self.declare_parameter('nflb_any_confirmed_after_s', 0.0).value)
        if not math.isfinite(self.nflb_any_confirmed_after_s) or self.nflb_any_confirmed_after_s < 0.0:
            raise ValueError('nflb_any_confirmed_after_s must be finite and nonnegative')
        self.nflb_tour_commit_enabled = bool(self.declare_parameter('nflb_tour_commit_enabled', False).value)
        self.nflb_full_replan_min_s = float(self.declare_parameter('nflb_full_replan_min_s', 90.0).value)
        if not math.isfinite(self.nflb_full_replan_min_s) or self.nflb_full_replan_min_s < 0.0:
            raise ValueError('nflb_full_replan_min_s must be finite and nonnegative')
        self.nflb_full_replan_growth_frac = float(self.declare_parameter('nflb_full_replan_growth_frac', 0.30).value)
        if not math.isfinite(self.nflb_full_replan_growth_frac) or self.nflb_full_replan_growth_frac < 0.0:
            raise ValueError('nflb_full_replan_growth_frac must be finite and nonnegative')
        self.nflb_min_new_patches_replan = int(self.declare_parameter('nflb_min_new_patches_replan', 6).value)
        if self.nflb_min_new_patches_replan < 1:
            raise ValueError('nflb_min_new_patches_replan must be >= 1')
        self.nflb_replan_stable_checks = int(self.declare_parameter('nflb_replan_stable_checks', 2).value)
        if self.nflb_replan_stable_checks < 1:
            raise ValueError('nflb_replan_stable_checks must be >= 1')
        self.nflb_budget_aware = bool(self.declare_parameter('nflb_budget_aware', False).value)
        self.nflb_stop_fixed_s = float(self.declare_parameter('nflb_stop_fixed_s', 7.5).value)
        if not math.isfinite(self.nflb_stop_fixed_s) or self.nflb_stop_fixed_s < 0.0:
            raise ValueError('nflb_stop_fixed_s must be finite and nonnegative')
        self.nflb_travel_s_per_m = float(self.declare_parameter('nflb_travel_s_per_m', 6.5).value)
        if not math.isfinite(self.nflb_travel_s_per_m) or self.nflb_travel_s_per_m < 0.0:
            raise ValueError('nflb_travel_s_per_m must be finite and nonnegative')
        self.nflb_budget_reserve_s = float(self.declare_parameter('nflb_budget_reserve_s', 10.0).value)
        if not math.isfinite(self.nflb_budget_reserve_s) or self.nflb_budget_reserve_s < 0.0:
            raise ValueError('nflb_budget_reserve_s must be finite and nonnegative')
        self.nflb_patch_weighting_enabled = bool(self.declare_parameter('nflb_patch_weighting_enabled', False).value)
        self.nflb_heading_set_cover_enabled = bool(self.declare_parameter('nflb_heading_set_cover_enabled', False).value)
        self.nflb_obs_vfov_envelope_enabled = bool(self.declare_parameter('nflb_obs_vfov_envelope_enabled', False).value)
        self.nflb_obs_marker_z_min_m = float(self.declare_parameter('nflb_obs_marker_z_min_m', 0.05).value)
        self.nflb_obs_marker_z_max_m = float(self.declare_parameter('nflb_obs_marker_z_max_m', 0.40).value)
        if not (math.isfinite(self.nflb_obs_marker_z_min_m) and math.isfinite(self.nflb_obs_marker_z_max_m)):
            raise ValueError('nflb_obs_marker_z_min_m and nflb_obs_marker_z_max_m must be finite')
        self.nflb_obs_min_range_m = float(self.declare_parameter('nflb_obs_min_range_m', 0.25).value)
        if not math.isfinite(self.nflb_obs_min_range_m) or self.nflb_obs_min_range_m < 0.25:
            raise ValueError('nflb_obs_min_range_m must be finite and >= 0.25')
        self.nflb_obs_max_incidence_deg = float(self.declare_parameter('nflb_obs_max_incidence_deg', 60.0).value)
        if not math.isfinite(self.nflb_obs_max_incidence_deg) or not (5.0 <= self.nflb_obs_max_incidence_deg <= 85.0):
            raise ValueError('nflb_obs_max_incidence_deg must be finite in [5, 85]')
        self.nflb_tier2_in_tail_enabled = bool(self.declare_parameter('nflb_tier2_in_tail_enabled', False).value)
        self.nflb_latency_order_enabled = bool(self.declare_parameter('nflb_latency_order_enabled', False).value)
        self.nflb_prefix_cliff_guard_enabled = bool(self.declare_parameter('nflb_prefix_cliff_guard_enabled', False).value)
        self.nflb_t1_strict_stage3 = bool(self.declare_parameter('nflb_t1_strict_stage3', False).value)
        self.nflb_latency_first_orienteering = bool(self.declare_parameter('nflb_latency_first_orienteering', False).value)
        self.nflb_lfo_alpha = float(self.declare_parameter('nflb_lfo_alpha', 1.0).value)
        if not math.isfinite(self.nflb_lfo_alpha) or not (0.0 <= self.nflb_lfo_alpha <= 1.0):
            raise ValueError('nflb_lfo_alpha must be finite in [0.0, 1.0]')
        self.nflb_verify_weak_seen_enabled = bool(self.declare_parameter('nflb_verify_weak_seen_enabled', False).value)
        self.nflb_t3_opportunistic_heading_enabled = bool(self.declare_parameter('nflb_t3_opportunistic_heading_enabled', False).value)
        self.nflb_goal_checker_enabled = bool(self.declare_parameter('nflb_goal_checker_enabled', False).value)
        self.nflb_tree = str(self.declare_parameter('nflb_tree', '').value)
        self.nflb_settled_arrival_enabled = bool(self.declare_parameter('nflb_settled_arrival_enabled', False).value)
        self.nflb_yaw_departure_opt_enabled = bool(self.declare_parameter('nflb_yaw_departure_opt_enabled', False).value)
        self.nflb_fast_scan_turn_enabled = bool(self.declare_parameter('nflb_fast_scan_turn_enabled', False).value)
        self.nflb_still_gated_dwell_enabled = bool(self.declare_parameter('nflb_still_gated_dwell_enabled', False).value)
        self.nflb_precompute_next_enabled = bool(self.declare_parameter('nflb_precompute_next_enabled', False).value)
        self.nflb_odom_skew_tolerant_enabled = bool(self.declare_parameter('nflb_odom_skew_tolerant_enabled', False).value)
        self.nflb_stall_gap_tol_enabled = bool(self.declare_parameter('nflb_stall_gap_tol_enabled', False).value)
        self.nflb_near_nav_m = float(self.declare_parameter('nflb_near_nav_m', 0.55).value)
        if not math.isfinite(self.nflb_near_nav_m) or self.nflb_near_nav_m < 0.25:
            raise ValueError('nflb_near_nav_m must be finite and >= 0.25')
        self.nflb_promote_recessed_walls = bool(self.declare_parameter('nflb_promote_recessed_walls', False).value)
        self.nflb_near_nav_occ_max_m = float(self.declare_parameter('nflb_near_nav_occ_max_m', 0.55).value)
        if not math.isfinite(self.nflb_near_nav_occ_max_m) or self.nflb_near_nav_occ_max_m < 0.25:
            raise ValueError('nflb_near_nav_occ_max_m must be finite and >= 0.25')
        self.nflb_near_nav_unk_max_m = float(self.declare_parameter('nflb_near_nav_unk_max_m', 0.55).value)
        if not math.isfinite(self.nflb_near_nav_unk_max_m) or self.nflb_near_nav_unk_max_m < 0.25:
            raise ValueError('nflb_near_nav_unk_max_m must be finite and >= 0.25')
        self.nflb_recessed_pocket_promote_enabled = bool(
            self.declare_parameter('nflb_recessed_pocket_promote_enabled', False).value
        )
        self.nflb_recessed_pocket_dn_thresh_m = float(
            self.declare_parameter('nflb_recessed_pocket_dn_thresh_m', 0.50).value
        )
        if not math.isfinite(self.nflb_recessed_pocket_dn_thresh_m) or self.nflb_recessed_pocket_dn_thresh_m <= 0.0:
            raise ValueError('nflb_recessed_pocket_dn_thresh_m must be finite and > 0.0')
        # v11a.13 F1r (default OFF). Port contract, schema exception: these 3 parameters are always declared and
        # recorded in run_args.json; the thresholds are validated only when F1r is enabled.
        self.nflb_last_call_enabled = bool(self.declare_parameter('nflb_last_call_enabled', False).value)
        self.nflb_last_call_remaining_s = float(self.declare_parameter('nflb_last_call_remaining_s', 120.0).value)
        self.nflb_last_call_margin_s = float(self.declare_parameter('nflb_last_call_margin_s', 15.0).value)
        if self.nflb_last_call_enabled:
            for lc_name in ('nflb_last_call_remaining_s', 'nflb_last_call_margin_s'):
                lc_val = getattr(self, lc_name)
                if not math.isfinite(lc_val) or lc_val < 0.0:
                    raise ValueError(f'{lc_name} must be finite and >= 0.0 when nflb_last_call_enabled')
        # Item C (default OFF): deterministic work budget for the NFLB min-latency order instead of the host
        # wall-clock deadlines (8 / 12.5 / 25 ms). Schema exception like F1r: these 3 parameters are always
        # declared and recorded in run_args.json; the two values are validated only when the flag is enabled.
        self.nflb_latency_order_deterministic_enabled = bool(
            self.declare_parameter('nflb_latency_order_deterministic_enabled', False).value
        )
        self.nflb_latency_order_units_per_ms = float(
            self.declare_parameter('nflb_latency_order_units_per_ms', 16000.0).value
        )
        self.nflb_latency_order_safety_wall_ms = float(
            self.declare_parameter('nflb_latency_order_safety_wall_ms', 250.0).value
        )
        if self.nflb_latency_order_deterministic_enabled:
            for lo_name in ('nflb_latency_order_units_per_ms', 'nflb_latency_order_safety_wall_ms'):
                lo_val = getattr(self, lo_name)
                if not math.isfinite(lo_val) or lo_val <= 0.0:
                    raise ValueError(f'{lo_name} must be finite and > 0.0 when nflb_latency_order_deterministic_enabled')
            from nflb_sweep import latency_order_work_budgets
            latency_order_work_budgets(self.nflb_latency_order_units_per_ms)   # 8 / 12.5 / 25 ms: ints in [1, 2**53]
        # L1 replan continuity (default OFF; hard3 2nd round). Schema exception like F1r / item C: always declared
        # and recorded in run_args.json. ON: pose_failed / pose_unreachable / new_map_growth_90s repair the tour in
        # place (nflb_tour_repair event) instead of a full re-solve, unless the PREFIX overruns the budget.
        self.nflb_replan_continuity_enabled = bool(
            self.declare_parameter('nflb_replan_continuity_enabled', False).value
        )
        # L2 near-stop merge (default OFF; same schema exception). ON: when the next tour stop is <= 1.0 m away and
        # every unseen target patch of it would be seen from here, its headings are appended to this arrival scan
        # (nflb_near_stop_merge event); the stop itself is only skipped if those headings really mark it done.
        self.nflb_near_stop_merge_enabled = bool(
            self.declare_parameter('nflb_near_stop_merge_enabled', False).value
        )
        # L3 turn-aware leg cost (default OFF; same schema exception). ON: the NFLB min-latency order adds
        # nflb_turn_cost_s_per_rad * (depart + arrive turn) per leg to its objective (budgets stay distance-only);
        # the robot yaw is passed to next_pose. The cost is validated only when enabled.
        self.nflb_turn_aware_leg_cost_enabled = bool(
            self.declare_parameter('nflb_turn_aware_leg_cost_enabled', False).value
        )
        self.nflb_turn_cost_s_per_rad = float(self.declare_parameter('nflb_turn_cost_s_per_rad', 1.6).value)
        if self.nflb_turn_aware_leg_cost_enabled and (
            not math.isfinite(self.nflb_turn_cost_s_per_rad) or self.nflb_turn_cost_s_per_rad <= 0.0
        ):
            raise ValueError('nflb_turn_cost_s_per_rad must be finite and > 0.0 when nflb_turn_aware_leg_cost_enabled')
        self._nflb = None
        if self.nflb_enabled:
            from nflb_sweep import NflbSweepPlanner
            self._nflb = NflbSweepPlanner(
                cell_size=float(getattr(self.visibility, 'cell_size', 0.15)),
                face_bins=max(4, int(getattr(self, 'face_bins', 8) or 8)),
                patch_size_m=self.nflb_patch_size_m,
                max_range_m=self.nflb_max_range_m,
                max_incidence_deg=self.nflb_max_incidence_deg,
                marker_size_m=self.nflb_marker_size_m,
                min_edge_px=self.nflb_min_edge_px,
                tour_commit_enabled=self.nflb_tour_commit_enabled,
                full_replan_min_s=self.nflb_full_replan_min_s,
                full_replan_growth_frac=self.nflb_full_replan_growth_frac,
                min_new_patches_replan=self.nflb_min_new_patches_replan,
                replan_stable_checks=self.nflb_replan_stable_checks,
                budget_aware=self.nflb_budget_aware,
                stop_fixed_s=self.nflb_stop_fixed_s,
                travel_s_per_m=self.nflb_travel_s_per_m,
                budget_reserve_s=self.nflb_budget_reserve_s,
                patch_weighting_enabled=self.nflb_patch_weighting_enabled,
                heading_set_cover_enabled=self.nflb_heading_set_cover_enabled,
                obs_vfov_envelope_enabled=self.nflb_obs_vfov_envelope_enabled,
                obs_marker_z_min_m=self.nflb_obs_marker_z_min_m,
                obs_marker_z_max_m=self.nflb_obs_marker_z_max_m,
                obs_min_range_m=self.nflb_obs_min_range_m,
                obs_max_incidence_deg=self.nflb_obs_max_incidence_deg,
                tier2_in_tail_enabled=self.nflb_tier2_in_tail_enabled,
                latency_order_enabled=self.nflb_latency_order_enabled,
                prefix_cliff_guard_enabled=self.nflb_prefix_cliff_guard_enabled,
                t1_strict_stage3=self.nflb_t1_strict_stage3,
                latency_first_orienteering=self.nflb_latency_first_orienteering,
                lfo_alpha=self.nflb_lfo_alpha,
                verify_weak_seen_enabled=self.nflb_verify_weak_seen_enabled,
                t3_opportunistic_heading_enabled=self.nflb_t3_opportunistic_heading_enabled,
                yaw_departure_opt_enabled=self.nflb_yaw_departure_opt_enabled,
                near_nav_m=self.nflb_near_nav_m,
                promote_recessed_walls=self.nflb_promote_recessed_walls,
                near_nav_occ_max_m=(
                    None
                    if (abs(self.nflb_near_nav_occ_max_m - 0.55) <= 1e-9
                        and abs(self.nflb_near_nav_unk_max_m - 0.55) <= 1e-9
                        and abs(self.nflb_near_nav_m - 0.55) > 1e-9)
                    else self.nflb_near_nav_occ_max_m
                ),
                near_nav_unk_max_m=(
                    None
                    if (abs(self.nflb_near_nav_occ_max_m - 0.55) <= 1e-9
                        and abs(self.nflb_near_nav_unk_max_m - 0.55) <= 1e-9
                        and abs(self.nflb_near_nav_m - 0.55) > 1e-9)
                    else self.nflb_near_nav_unk_max_m
                ),
                recessed_pocket_promote_enabled=self.nflb_recessed_pocket_promote_enabled,
                recessed_pocket_dn_thresh_m=self.nflb_recessed_pocket_dn_thresh_m,
                last_call_enabled=self.nflb_last_call_enabled,
                last_call_remaining_s=self.nflb_last_call_remaining_s,
                last_call_margin_s=self.nflb_last_call_margin_s,
                latency_order_deterministic_enabled=self.nflb_latency_order_deterministic_enabled,
                latency_order_units_per_ms=self.nflb_latency_order_units_per_ms,
                latency_order_safety_wall_ms=self.nflb_latency_order_safety_wall_ms,
                replan_continuity_enabled=self.nflb_replan_continuity_enabled,
                near_stop_merge_enabled=self.nflb_near_stop_merge_enabled,
                turn_aware_leg_cost_enabled=self.nflb_turn_aware_leg_cost_enabled,
                turn_cost_s_per_rad=self.nflb_turn_cost_s_per_rad,
            )
        self._nflb_choice = None
        self._nflb_goal = None
        self._nflb_nav_req = None
        self._nflb_raised_preempt_handle = None
        self._nflb_dispatched = 0
        self._nflb_arrival_pending = None
        self._nflb_sweep_active = False
        self._nflb_direct_turn = None
        self._nflb_turn_timer = None
        self._nflb_dwell_timer = None
        self._nflb_precomp = None
        self._in_tick = False
        self._goal_seq = 0
        self._cancelled_spin_handles = []
        self._cancelled_spin_futures = []
        self._cancelled_spin_req_futures = []
        self._cancelled_spin_seqs = []
        self._faces = None
        self._face_choices = {}
        self._camera_yaw = None
        if self.face_coverage or self.abeam_glance:
            from facecov import Faces
            self._faces = Faces()
        self._collision = None
        raised_min = self.declare_parameter('raised_min_z', .30).value
        self.raised_costmap_pin_enabled = bool(self.declare_parameter('raised_costmap_pin_enabled', False).value)
        self.raised_costmap_ttl_s = float(self.declare_parameter('raised_costmap_ttl_s', 8.0).value)
        if not math.isfinite(self.raised_costmap_ttl_s) or self.raised_costmap_ttl_s <= 0.0:
            raise ValueError('raised_costmap_ttl_s must be finite and positive')
        self.raised_costmap_pin_radius_m = float(self.declare_parameter('raised_costmap_pin_radius_m', 0.0).value)
        if not math.isfinite(self.raised_costmap_pin_radius_m) or self.raised_costmap_pin_radius_m < 0.0:
            raise ValueError('raised_costmap_pin_radius_m must be finite and nonnegative')
        self.raised_costmap_pin_max_ttl_s = float(self.declare_parameter('raised_costmap_pin_max_ttl_s', 0.0).value)
        if not math.isfinite(self.raised_costmap_pin_max_ttl_s) or self.raised_costmap_pin_max_ttl_s < 0.0:
            raise ValueError('raised_costmap_pin_max_ttl_s must be finite and nonnegative')
        self.raised_costmap_max_cells = int(self.declare_parameter('raised_costmap_max_cells', 0).value)
        if self.raised_costmap_max_cells < 0:
            raise ValueError('raised_costmap_max_cells must be nonnegative')
        if self.declare_parameter('raised_costmap', False).value:
            from raised_costmap import CollisionMemory
            if self.raised_costmap_pin_enabled:
                self._collision = CollisionMemory(
                    z_min=raised_min,
                    ttl=self.raised_costmap_ttl_s,
                    pin_radius=self.raised_costmap_pin_radius_m,
                    max_cells=self.raised_costmap_max_cells,
                    pin_max_ttl=self.raised_costmap_pin_max_ttl_s,
                )
            else:
                self._collision = CollisionMemory(z_min=raised_min)
            self._collision_radius = self.declare_parameter('raised_exclusion_radius', .25).value
            if self.raised_range <= 0:
                raise ValueError('raised_costmap needs raised_view_range > 0')
        self.raised = (RaisedLayer(max_range=self.raised_range, z_min=min(.20, raised_min) if self._faces else raised_min, track_geometry=self.furniture_end_looks or self.abeam_glance)
                       if self.raised_range > 0 else None)
        self.last_raised_depth = 0.0
        self.raised_skipped_views = 0
        if self.raised is not None:
            v13_surfaces = self.visibility.surfaces
            self.visibility.surfaces = lambda grid, res, origin, robot: v13_surfaces(
                self.raised.augment(grid, res, origin, key=self.map_version), res, origin, robot)
        # A wall counts as camera-seen only where a 0.19 m marker on it would be >= `seen_min_edge_px`
        # wide (view_incidence.py; field 2026-11-17: grazing views along the column wall, <= 22 px,
        # were counted as seen and the marker there never decoded; 24 px leaves a margin).
        # 0 = v13 rule (any angle). -1 (default) = follows `view_rules` (below): 24 px with the
        # field rules, 0 with v13's. Cells that stay unseen after two completed scans that should
        # have shown them are dropped from the planner (`view_strike_limit`), so walls behind
        # furniture do not pull the robot back again.
        seen_edge_param = float(self.declare_parameter("seen_min_edge_px", -1.0).value)
        self._seen_edge_auto = seen_edge_param < 0
        self.seen_edge = max(seen_edge_param, 0.0)
        self.seen_max_incidence_deg = float(self.declare_parameter("seen_max_incidence_deg", 90.0).value)
        self.seen_unknown_normal_cos = float(self.declare_parameter("seen_unknown_normal_cos", 0.0).value)
        self.seen_hybrid_normal = bool(self.declare_parameter("seen_hybrid_normal", False).value)
        self.incidence = ViewIncidence(
            min_edge_px=self.seen_edge,
            max_incidence_deg=self.seen_max_incidence_deg,
            unknown_normal_cos=self.seen_unknown_normal_cos,
            hybrid_normal=self.seen_hybrid_normal,
        )
        self.face_views = bool(self.declare_parameter('face_views', False).value)
        self.size_agnostic = bool(self.declare_parameter('size_agnostic', False).value)
        self.size_min = float(self.declare_parameter('marker_size_min', .15).value)
        self.size_max = float(self.declare_parameter('marker_size_max', .25).value)
        self.seen_size_m = float(self.declare_parameter('seen_size_m', 0.).value)
        if not math.isfinite(self.seen_size_m) or self.seen_size_m < 0:
            raise ValueError('seen_size_m must be finite and nonnegative; zero preserves legacy rules')
        # Smallest marker the furniture-end looks must read (0 = marker_size_min, legacy). Sizes the end decode band, so
        # an end counts as viewed only from where a marker of this size spans 22 px, and look poses use the same band.
        self.end_size_m = float(self.declare_parameter('end_size_m', 0.).value)
        if not math.isfinite(self.end_size_m) or self.end_size_m < 0 or self.end_size_m > self.size_max:
            raise ValueError('end_size_m must be finite, nonnegative and <= marker_size_max; zero preserves legacy rules')
        self._glance = None
        self._glance_last = self._glance_probe = -math.inf
        self._glance_ends = set()
        self._glance_spent = 0.
        decode_band(.64, self.size_min, self.size_max)  # validate before driving
        end_min = self.end_size_m or self.size_min
        self.furniture_ends = FurnitureEnds(end_min, self.size_max) if self.furniture_end_looks else None
        from end_census import EndCensus
        self.end_census = EndCensus(self.now, self.event) if self.declare_parameter("furniture_end_census", False).value else None
        panel_edges = self.declare_parameter("furniture_end_panel_edges", False).value
        if self.furniture_ends:
            self.furniture_ends.census = self.end_census
            self.furniture_ends.panel_edges = bool(panel_edges) and self.batch is None
        self._glance_memory = (self.furniture_ends or FurnitureEnds(end_min,self.size_max)) if self.abeam_glance else None
        self.furniture_detour_sec = float(self.declare_parameter("furniture_end_max_detour_sec", 8.).value)
        self.furniture_sweep_after = float(self.declare_parameter("furniture_end_sweep_after_sec", 420.).value)
        self.furniture_low_frontiers = int(self.declare_parameter("furniture_end_low_frontiers", 1).value)
        if not (math.isfinite(self.furniture_detour_sec) and self.furniture_detour_sec >= 0
                and math.isfinite(self.furniture_sweep_after) and self.furniture_sweep_after >= 0
                and self.furniture_low_frontiers >= 0):
            raise ValueError("furniture-end scheduling parameters must be finite and nonnegative")
        self.furniture_choice = self.furniture_goal = self.furniture_dwell = None
        self.furniture_refresh_at = -math.inf
        self.last_furniture_depth = self.furniture_motion_stamp = -math.inf
        self.face_visits = {}
        self.face_goal = False
        self._seen_cam_xy = None
        if True:
            surfaces_before = self.visibility.surfaces
            observe_before = self.visibility.observe_points

            def surfaces_readable(grid, res, origin, robot):
                angles, pts = surfaces_before(grid, res, origin, robot)
                if not len(pts) or self.incidence.min_edge_px <= 0:
                    return angles, pts
                g = self.raised.augment(grid, res, origin, key=self.map_version) if self.raised is not None else grid
                self.incidence.update(g, res, origin, key=(self.map_version,
                                                           self.raised.version if self.raised is not None else 0))
                keep = self.incidence.keep(pts, robot)
                dmin = self.seen_min_distance()
                if dmin > 0:
                    # promise a surface only from where a marker of any confirmable height would be
                    # fully in frame (camera ~0.06 m behind the base centre)
                    keep &= np.hypot(pts[:, 0] - robot[0], pts[:, 1] - robot[1]) >= dmin - 0.05
                return angles[keep], pts[keep]

            def observe_readable(points):
                points = np.asarray(points)
                if self.weak_holder is not None and len(points):
                    self.weak_holder.observe(self._transit_stamp, self._transit_still)
                if self.transit is not None and self._transit_stamp is not None:
                    self.transit.observe(points, self._seen_cam_xy, self._camera_yaw,
                                         self._transit_stamp, self._transit_still)
                if self.corner_route is not None and self._route_depth_still:
                    self.corner_route.measured(self,self._corner_depth_header,points,self._seen_cam_xy,
                                               self._camera_yaw,min(self.scan_half_fov(),math.radians(20)))
                elif self.surface_route is not None and self._route_depth_still:
                    self.surface_route.observe(points, self._seen_cam_xy, self._camera_yaw,
                                               min(self.scan_half_fov(), math.radians(23)))
                if (self.face_views or self.size_agnostic or self.seen_size_m) and self._seen_cam_xy is None:
                    return
                if getattr(self, "seen_height_gate_enabled", False) and len(points) and points.ndim == 2 and points.shape[1] >= 3:
                    z_lo, z_hi = getattr(self, "seen_heights", (0.15, 0.77))
                    points = points[(points[:, 2] >= max(0.05, float(z_lo) - 0.08)) & (points[:, 2] <= float(z_hi) + 0.03)]
                if self.seen_size_m and len(points):
                    # Depth z is shorter than radial distance at the edge of the image.
                    points = points[np.linalg.norm(points[:, :2] - self._seen_cam_xy, axis=1) <= self.readable_range]
                if len(points) and self._seen_cam_xy is not None and self.incidence.min_edge_px > 0:
                    if getattr(self.incidence, "hybrid_normal", False) and self.map_msg is not None:
                        g_map, res_map, orig_map = self.grid_info()
                        scene_map = self.raised.augment(g_map, res_map, orig_map, key=self.map_version) if self.raised is not None else g_map
                        self.incidence.update(scene_map, res_map, orig_map,
                                              key=(self.map_version, self.raised.version if self.raised is not None else 0))
                    points = points[self.incidence.keep(points[:, :2], self._seen_cam_xy)]
                    dmin = self.seen_min_distance()
                    if len(points) and dmin > 0:
                        cx, cy = self._seen_cam_xy
                        points = points[np.hypot(points[:, 0] - cx, points[:, 1] - cy) >= dmin]
                if getattr(self, "face_bins", 0) > 0 and len(points):
                    self._face_observe(points, self._seen_cam_xy if self.incidence.min_edge_px > 0 else None)
                if self._faces is not None and len(points):
                    self._faces.observe(points, self._seen_cam_xy, self._camera_yaw)
                observe_before(points)

            self.visibility.surfaces = surfaces_readable
            self.visibility.observe_points = observe_readable
        # With the readable rule, still frames count up to `readable_seen_range` (24 px at 4.0 m head-on
        # is the readable limit itself), and a surface counts as seen (and is promised by the planner)
        # only from >= `seen_min_distance`, where a marker of ANY confirmable height (centre 0.15-0.77 m,
        # marker_height_limit.py) is fully in the image: placement is unknown, so a view that frames
        # only low markers must not close the surface. -1 = from camera_info (1.71 m for the OAK-D
        # 640x360). SIL 2026-11-18: a viewpoint 1.13 m from a desk end (marker at 0.64 m, needs 1.34 m)
        # closed it via the table legs; the marker was never framed (field rules 2/3 timeouts there).
        self.readable_range = float(self.declare_parameter("readable_seen_range", 4.0).value)
        self.seen_min_param = float(self.declare_parameter("seen_min_distance", -1.0).value)
        self.novel_min_distance = float(self.declare_parameter("novel_min_distance", -1.0).value)
        self.seen_heights = (0.15, 0.77)
        # Markers whose centre is clearly above the confirmable height (camera_framing.py) are not
        # inspected again: no viewpoint <= 1.9 m can frame them.
        self.too_high_skip = set()
        self.visibility.max_range = max(self.seen_range, self.moving_range)
        self.local_radius = float(self.declare_parameter("local_view_radius", 3.0).value)
        self.local_max_streak = int(self.declare_parameter("local_view_max_streak", 3).value)
        self.local_min_gain = int(self.declare_parameter("local_view_min_gain", 4).value)
        self.tsp_exploration = bool(self.declare_parameter("tsp_exploration", False).value)
        self.tsp_local_radius = float(self.declare_parameter("tsp_local_radius", 0.0).value)
        self.tsp_local_max_streak = int(self.declare_parameter("tsp_local_max_streak", -1).value)
        self.tsp_frontier_only = bool(self.declare_parameter("tsp_frontier_only", False).value)
        self.tsp_local_first = bool(self.declare_parameter("tsp_local_first", False).value)
        self.tsp_coverage = bool(self.declare_parameter("tsp_coverage", False).value)
        self.frontier_split_span = float(self.declare_parameter("frontier_split_span", 0.0).value)
        self.min_frontier_cells = max(1, int(self.declare_parameter("min_frontier_cells", 3).value))
        self.global_after = float(self.declare_parameter("global_view_after", 90.0).value)
        # 0 = off: no gain in the SIL field replica (A 2,2,2 / D 3,2 / E 3 vs 2,2,3 / 2,3 / 3,3 without)
        self.global_every = int(self.declare_parameter("global_view_every", 0).value)
        self.global_min_gain = int(self.declare_parameter("global_view_min_gain", 15).value)
        self.global_cooldown_s = max(float(self.declare_parameter("global_view_cooldown_s", 0.0).value), 0.0)
        self.global_late_min_gain = max(int(self.declare_parameter("global_view_late_min_gain", 0).value), 0)
        self.global_late_after_s = max(float(self.declare_parameter("global_view_late_after_s", 210.0).value), 0.0)
        self.global_explore_min_gain = max(int(self.declare_parameter("global_view_explore_min_gain", 0).value), 0)
        self.global_explore_max_path_m = max(float(self.declare_parameter("global_view_explore_max_path_m", 0.0).value), 0.0)
        self.global_late_cooldown_s = max(float(self.declare_parameter("global_view_late_cooldown_s", 0.0).value), 0.0)
        self.global_defer_while_frontiers = bool(self.declare_parameter("global_view_defer_while_frontiers", False).value)
        self.global_view_tsp = bool(self.declare_parameter("global_view_tsp", False).value)
        self.global_view_tsp_min_sep_m = max(0.0, float(self.declare_parameter("global_view_tsp_min_sep_m", 2.2).value))
        self.global_view_phase2_tiers = str(self.declare_parameter("global_view_phase2_tiers", "").value)
        self.global_view_tsp_dist_weight = max(0.0, float(self.declare_parameter("global_view_tsp_dist_weight", 0.5).value))
        self.global_view_tsp_dedup_sep_m = max(0.0, float(self.declare_parameter("global_view_tsp_dedup_sep_m", 0.0).value))
        self.global_view_tsp_min_views = max(1, int(self.declare_parameter("global_view_tsp_min_views", 1).value))
        self.global_view_tsp_max_k = max(1, int(self.declare_parameter("global_view_tsp_max_k", 8).value))
        self.global_view_tsp_los_nms = bool(self.declare_parameter("global_view_tsp_los_nms", False).value)
        self.global_view_unvisited_dist_m = max(0.0, float(self.declare_parameter("global_view_unvisited_dist_m", 0.0).value))
        self.global_view_unvisited_max_inject = max(0, int(self.declare_parameter("global_view_unvisited_max_inject", 6).value))
        self.global_view_unvisited_boost = max(0.0, float(self.declare_parameter("global_view_unvisited_boost", 1.0).value))
        self.near_sector_explore_arrival = bool(self.declare_parameter("near_sector_explore_arrival", False).value)
        self.global_view_late_interleave = bool(self.declare_parameter("global_view_late_interleave", False).value)
        self.global_view_late_interleave_cooldown_s = max(0.0, float(self.declare_parameter("global_view_late_interleave_cooldown_s", 28.0).value))
        self.global_view_late_interleave_min_streak = max(0, int(self.declare_parameter("global_view_late_interleave_min_streak", 0).value))
        self.global_view_late_interleave_min_gain = max(0, int(self.declare_parameter("global_view_late_interleave_min_gain", 0).value))
        self.global_view_cooldown_from_completion = bool(
            self.declare_parameter("global_view_cooldown_from_completion", False).value)
        self.global_view_max_consecutive = max(
            0, int(self.declare_parameter("global_view_max_consecutive", 0).value))
        self.global_view_far_frontier_dist_m = max(0.0, float(self.declare_parameter("global_view_far_frontier_dist_m", 0.0).value))
        self.global_view_far_frontier_joint_m = max(0.0, float(self.declare_parameter("global_view_far_frontier_joint_m", 0.0).value))
        self.global_view_far_frontier_max_count = max(1, int(self.declare_parameter("global_view_far_frontier_max_count", 2).value))
        self.global_view_far_frontier_gain = max(1.0, float(self.declare_parameter("global_view_far_frontier_gain", 28.0).value))
        self.global_view_far_frontier_min_progress_m = max(0.0, float(self.declare_parameter("global_view_far_frontier_min_progress_m", 1.0).value))
        self.global_view_far_frontier_max_detour_ratio = max(1.0, float(self.declare_parameter("global_view_far_frontier_max_detour_ratio", 1.25).value))
        self.global_view_far_frontier_min_gain = max(0, int(self.declare_parameter("global_view_far_frontier_min_gain", 12).value))
        self.global_view_compact_bonus = max(1.0, float(self.declare_parameter("global_view_compact_bonus", 1.0).value))
        self.global_view_sublinear_gain = bool(self.declare_parameter("global_view_sublinear_gain", False).value)
        self.tail_search_mode = bool(self.declare_parameter("tail_search_mode", False).value)
        self.tail_search_min_elapsed_s = max(0.0, float(self.declare_parameter("tail_search_min_elapsed_s", 45.0).value))
        self.tail_search_fallback_elapsed_s = max(0.0, float(self.declare_parameter("tail_search_fallback_elapsed_s", 150.0).value))
        self.tiered_switch_on_last_marker = bool(self.declare_parameter("tiered_switch_on_last_marker", False).value)
        self.frontier_tsp_interior_first = bool(self.declare_parameter("frontier_tsp_interior_first", False).value)
        self.tsp_hysteresis_s = max(0.0, float(self.declare_parameter("tsp_hysteresis_s", 0.0).value))
        self.frontier_tsp_hysteresis_s = float(self.declare_parameter("frontier_tsp_hysteresis_s", -1.0).value)
        self._tsp_prev_tour = []
        self._tsp_prev_phase = None
        self.scan_order_optimal = bool(self.declare_parameter("scan_order_optimal", False).value)
        self.global_view_hub_cover = bool(self.declare_parameter("global_view_hub_cover", False).value)
        self.global_view_hub_sep_los_m = max(0.5, float(self.declare_parameter("global_view_hub_sep_los_m", 2.1).value))
        self.global_view_hub_sep_wall_m = max(0.3, float(self.declare_parameter("global_view_hub_sep_wall_m", 0.80).value))
        self.global_view_hub_pool_limit = max(12, int(self.declare_parameter("global_view_hub_pool_limit", 80).value))
        self.global_view_hub_pre_sep_m = max(0.0, float(self.declare_parameter("global_view_hub_pre_sep_m", 0.85).value))
        self.global_view_hub_min_marginal_gain = max(1, int(self.declare_parameter("global_view_hub_min_marginal_gain", 4).value))
        self.global_view_hub_protrusion_bonus = max(1.0, float(self.declare_parameter("global_view_hub_protrusion_bonus", 1.5).value))
        self.global_view_hub_ml_tsp = bool(self.declare_parameter("global_view_hub_ml_tsp", False).value)
        self.global_view_hub_tsp_alpha = max(0.0, float(self.declare_parameter("global_view_hub_tsp_alpha", 0.85).value))
        self.global_view_hub_gain_power = max(0.1, float(self.declare_parameter("global_view_hub_gain_power", 0.55).value))
        self.global_view_hub_commit_bonus_s = max(0.0, float(self.declare_parameter("global_view_hub_commit_bonus_s", 3.5).value))
        self._visited_global_hubs = deque(maxlen=32)
        self.minimal_arc_scan_enabled = bool(self.declare_parameter("minimal_arc_scan_enabled", False).value)
        self.scan_secondary_min_rays = max(0, int(self.declare_parameter("scan_secondary_min_rays", 0).value))
        self.seen_height_gate_enabled = bool(self.declare_parameter("seen_height_gate_enabled", False).value)
        self.strike_occlusion_guard_enabled = bool(self.declare_parameter("strike_occlusion_guard_enabled", False).value)
        self.strike_max_range_m = max(0.5, float(self.declare_parameter("strike_max_range_m", 2.15).value))
        self.strike_min_bearing_sep_deg = max(0.0, float(self.declare_parameter("strike_min_bearing_sep_deg", 25.0).value))
        self.view_strike_bearings = {}
        self.failed_goal_cooldown_s = max(float(self.declare_parameter("failed_goal_cooldown_s", 0.0).value), 0.0)
        self.failed_goal_cooldown_radius_m = max(float(self.declare_parameter("failed_goal_cooldown_radius_m", 0.85).value), 0.2)
        self._temp_goal_blocks = []
        self.surface_route_timeout_slack_s = max(float(self.declare_parameter("surface_route_timeout_slack_s", 6.0).value), 1.0)
        self.surface_route_timeout_scale = max(float(self.declare_parameter("surface_route_timeout_scale", 1.0).value), 1.0)
        self.surface_route_skip_late_zero_match = bool(
            self.declare_parameter("surface_route_skip_late_zero_match", False).value)
        self.surface_route_late_after_s = max(
            0.0, float(self.declare_parameter("surface_route_late_after_s", 360.0).value))
        self.frontier_streak, self.global_choice, self._last_global_t = 0, None, None
        self._frontier_streak_req = None
        self._frontier_streak_seq = 0
        self._last_popped_fs_gv_consec = None
        self._gv_active = None
        self._gv_consecutive = 0
        self._gv_guard_frontier_rejects = 0
        self._active_goal_handle = None
        self._active_res_future = None
        self._weave_continuation = False
        self.blocked = BlockedZones(float(self.declare_parameter("blocked_zone_radius", 2.5).value),
                                    float(self.declare_parameter("blocked_zone_timeout_radius", 1.0).value))
        self.goal_start_xy = None
        self.goal_xy = None
        self._prog_hist = deque()
        self.local_choice = None
        self.local_streak = 0
        self.odom_w, self.odom_v, self.odom_wall = 0.0, 0.0, -1.0
        self.odom_ros_t = None
        self._odom_recv_ros_t = None
        self._odom_skew_offset_s = None
        self._odom_prev_stamp_s = None
        self._odom_prev_recv_ros_t = None
        self._odom_prev_recv_wall_t = None
        self._odom_ros_last_change_wall = None
        self._odom_ros_last_change_stamp = None
        self._odom_cand_stamp_s = None
        self._odom_cand_recv_ros_t = None
        self._odom_cand_streak = 0
        self._odom_last_seen_recv_ros = None
        self._odom_post_reset_rearm = False
        self._odom_rearm_base_nr = None
        self._odom_rearm_base_st = None
        self._odom_rearm_streak = 0
        self._odom_stream_consistent = False
        self._robot_odom_w = 0.0
        self._robot_still_for_fusion = True
        self.depth_skipped_blur = 0
        self.create_subscription(Odometry, "/odom", self._on_odom, qos_profile_sensor_data)
        latch = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                           durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.excluded_marker_id = self.declare_parameter('excluded_marker_id', -1).value
        self.marker_timing = None
        timing_mode = os.getenv('TB4_EXPOSURE_TIMING', '')
        if timing_mode:
            from exposure_timing import ExposureTiming
            self.marker_timing = ExposureTiming(timing_mode)
        self.strict_marker_tf = self.declare_parameter('strict_marker_tf', False).value
        self.ignored_observations = 0
        self.revisit_gaussian_radius = float(self.declare_parameter('revisit_gaussian_radius', 0.0).value)
        self.confirmed_repel_radius = float(self.declare_parameter('confirmed_repel_radius', 0.0).value)
        self.drive_by_mode = str(self.declare_parameter('drive_by_mode', 'off').value)
        if self.drive_by_mode not in ('off', 'pure', 'adaptive'):
            raise ValueError('drive_by_mode must be off, pure, or adaptive')
        self.drive_by_scan_min_rays = int(self.declare_parameter('drive_by_scan_min_rays', 14).value)
        self.coverage_drive_by_min_rays = int(self.declare_parameter('coverage_drive_by_min_rays', -1).value)
        self.explore_drive_by_min_rays = int(self.declare_parameter('explore_drive_by_min_rays', -1).value)
        self.coverage_skip_arrival_face = bool(self.declare_parameter('coverage_skip_arrival_face', False).value)
        self.drive_by_skip_confirm_scan = bool(self.declare_parameter('drive_by_skip_confirm_scan', False).value)
        self.drive_by_explore_scan = bool(self.declare_parameter('drive_by_explore_scan', False).value)
        self.adaptive_speed_limit = bool(self.declare_parameter('adaptive_speed_limit', False).value)
        self.adaptive_speed_limit_clutter_m = float(
            self.declare_parameter('adaptive_speed_limit_clutter_m', 0.0).value
        )
        self._speed_limit_pub = None
        self._last_speed_pct = None
        self._last_speed_pub_wall = -math.inf
        self._last_confirmed_visit_n = 0
        if self.adaptive_speed_limit:
            from nav2_msgs.msg import SpeedLimit
            self._speed_limit_cls = SpeedLimit
            self._speed_limit_pub = self.create_publisher(SpeedLimit, '/speed_limit', 1)
        self.visits = (
            VisitMemory(
                gaussian_radius=self.revisit_gaussian_radius,
                confirmed_repel_radius=self.confirmed_repel_radius,
            )
            if self.declare_parameter('prefer_unvisited', False).value
            else None
        )
        self.follow_path_handoff = FollowPathHandoff(self) if self.visits is not None else None
        self.bumper_escape = BumperEscape() if self.declare_parameter('bumper_escape', False).value else None
        self._pressed_sectors = frozenset()
        self._bumper_seen = -math.inf
        self._bumper_cancel_hold = False
        self._unlocated_bump = None
        if self.bumper_escape is not None:
            self.create_subscription(NavPath, '/plan', self._check_bumper_path, qos_profile_sensor_data)
        if self.visits is not None:
            source = self.declare_parameter('visit_map_input', '/map').value
            self.visit_map_pub = self.create_publisher(OccupancyGrid, '/demo/exploration_cost_map', latch)
            self.create_subscription(OccupancyGrid, source, self._publish_visit_costs, latch)
        # dead-end recovery
        self.retrace_enabled = bool(self.declare_parameter("retrace_enabled", True).value)
        self.reverse_max = float(self.declare_parameter("retrace_reverse_max", 1.2).value)
        self.retrace_distance = float(self.declare_parameter("retrace_distance", 1.5).value)
        self.max_recoveries = int(self.declare_parameter("retrace_max", 4).value)
        self.recovery_escape_v2 = bool(self.declare_parameter("recovery_escape_v2", False).value)
        self.recovery_escape_v3 = bool(self.declare_parameter("recovery_escape_v3", False).value)
        self.recovery_reverse_speed = float(self.declare_parameter("recovery_reverse_speed", 0.06).value)
        if not math.isfinite(self.recovery_reverse_speed) or not (0.04 <= self.recovery_reverse_speed <= 0.14):
            raise ValueError("recovery_reverse_speed must be finite and within 0.04-0.14")
        self.recovery_reverse_timeout_s = float(self.declare_parameter("recovery_reverse_timeout_s", 30.0).value)
        if not math.isfinite(self.recovery_reverse_timeout_s) or not (3.0 <= self.recovery_reverse_timeout_s <= 60.0):
            raise ValueError("recovery_reverse_timeout_s must be finite and within 3.0-60.0")
        self.recovery_start_blocked_min_m = float(self.declare_parameter("recovery_start_blocked_min_m", 0.30).value)
        if not math.isfinite(self.recovery_start_blocked_min_m) or not (0.20 <= self.recovery_start_blocked_min_m <= 1.20):
            raise ValueError("recovery_start_blocked_min_m must be finite and within 0.20-1.20")
        # 2026-12-12 v3.2 bump quick escape (field runs 1128/1212: 9-42 s from a bump to normal driving). On a
        # bump recovery (needs bumper_escape + recovery_escape_v3): turn in place away from every recorded
        # contact, then drive forward bump_quick_drive_m at bump_quick_speed, then normal planning. No reverse:
        # after each bump the Create 3 bump reflex backs off a few cm and re-arms its backup limit, which
        # refused every later reverse command (odom 0) even under the backup_only lease. Off = identical.
        self.bump_quick_escape = bool(self.declare_parameter("bump_quick_escape", False).value)
        self.bump_quick_drive_m = float(self.declare_parameter("bump_quick_drive_m", 0.35).value)
        if not math.isfinite(self.bump_quick_drive_m) or not (0.15 <= self.bump_quick_drive_m <= 0.50):
            raise ValueError("bump_quick_drive_m must be finite and within 0.15-0.50")
        self.bump_quick_speed = float(self.declare_parameter("bump_quick_speed", 0.12).value)
        if not math.isfinite(self.bump_quick_speed) or not (0.05 <= self.bump_quick_speed <= 0.15):
            raise ValueError("bump_quick_speed must be finite and within 0.05-0.15")
        # 2026-12-12 v3 (field telemetry 140012), both 0 = off (identical decisions):
        # approach_reseed_retarget_m: when the track of the marker being approached is reseeded by at least this
        #   distance, cancel that approach and clear its retry lock so the next tick re-approaches the new estimate.
        # instant_abort_tight_radial_m: when the LiDAR radial clearance is below this value, start the existing
        #   start_blocked retrace recovery on the FIRST instant abort instead of the second.
        self.approach_reseed_retarget_m = float(self.declare_parameter("approach_reseed_retarget_m", 0.0).value)
        if not math.isfinite(self.approach_reseed_retarget_m) or not (0.0 <= self.approach_reseed_retarget_m <= 5.0):
            raise ValueError("approach_reseed_retarget_m must be finite and within 0.0-5.0")
        self.instant_abort_tight_radial_m = float(self.declare_parameter("instant_abort_tight_radial_m", 0.0).value)
        if not math.isfinite(self.instant_abort_tight_radial_m) or not (0.0 <= self.instant_abort_tight_radial_m <= 0.60):
            raise ValueError("instant_abort_tight_radial_m must be finite and within 0.0-0.60")
        # 2026-12-12 v4 (field runs 125233 / 142404 / 143343), 0 = off (identical decisions):
        # nflb_tiny_hop_skip_m: an NFLB look-back stop that covers a single patch and lies closer than this to the
        #   robot is marked done without driving there (nflb_tiny_hop_skip event) and the next tour stop is used,
        #   unless it is the last stop of the tour or a weak-seen verify stop. Five such 0.4-1.0 m hops today
        #   cost 4.8-11.3 s each and none revealed a marker.
        self.nflb_tiny_hop_skip_m = float(self.declare_parameter("nflb_tiny_hop_skip_m", 0.0).value)
        self.nflb_turn_cost_and_skip_guard = self.declare_parameter("nflb_turn_cost_and_skip_guard", False).value
        self.nflb_unseen_face_yaw_bias = self.declare_parameter("nflb_unseen_face_yaw_bias", False).value
        self.nflb_local_streak_k = int(self.declare_parameter("nflb_local_streak_k", 0).value)
        escape_streak = self.declare_parameter("nflb_local_escape_streak", 0).value
        if escape_streak:
            # The v45 switch requests the active K3 policy. Legacy K3 defaults to shadow.
            if type(escape_streak) is not int or escape_streak != 5 or self.nflb_local_streak_k not in (0, 5):
                raise ValueError("nflb_local_escape_streak requires a five-stop window")
            self.nflb_local_streak_k = escape_streak
        if self.nflb_local_streak_k:
            from nflb_escape import LocalStreak

            mode = self.declare_parameter("nflb_local_streak_mode", "active" if escape_streak else "shadow").value
            self._k3 = LocalStreak(self.nflb_local_streak_k, mode, out=self.out)
        if not math.isfinite(self.nflb_tiny_hop_skip_m) or not (0.0 <= self.nflb_tiny_hop_skip_m <= 2.0):
            raise ValueError("nflb_tiny_hop_skip_m must be finite and within 0.0-2.0")
        # 2026-12-12 v3.2 (field runs 134003-143343): the stepped FULL scan (initial 360) turned 393-396 deg in the
        # field: every relative 1.05 rad Spin step overshoots ~5 deg and the 6th step re-sweeps ~35 deg past the
        # start heading. full_scan_closed_loop sizes each next step from the measured map yaw turned so far, so the
        # scan ends at start + 360 deg - full_scan_trim_deg (+ the last step's own overshoot). Off / 0 = identical.
        self.full_scan_closed_loop = bool(self.declare_parameter("full_scan_closed_loop", False).value)
        self.full_scan_trim_deg = float(self.declare_parameter("full_scan_trim_deg", 0.0).value)
        if not math.isfinite(self.full_scan_trim_deg) or not (0.0 <= self.full_scan_trim_deg <= 50.0):
            raise ValueError("full_scan_trim_deg must be finite and within 0.0-50.0")
        self._full_scan_cl = None
        # 2026-12-12 v2: the mission start / first departure is never held. Before the robot has moved
        # start_escape_depart_m from its start pose: escape on the FIRST start block (no 2nd-abort wait,
        # no start_blocked_suppressed / 6-unblock cooldown), allow the in-place turn and short back-out down
        # to start_escape_turn_min_radial_m (round base, rear check unchanged), and shrink the Nav2 costmap
        # robot_radius to start_escape_radius_m until departure, then restore start_escape_restore_radius_m.
        self.start_escape_enabled = bool(self.declare_parameter("start_escape_enabled", False).value)
        self.start_escape_radius_m = float(self.declare_parameter("start_escape_radius_m", 0.175).value)
        self.start_escape_restore_radius_m = float(self.declare_parameter("start_escape_restore_radius_m", 0.245).value)
        self.start_escape_depart_m = float(self.declare_parameter("start_escape_depart_m", 0.6).value)
        self.start_escape_turn_min_radial_m = float(self.declare_parameter("start_escape_turn_min_radial_m", 0.20).value)
        for _name in ("start_escape_radius_m", "start_escape_restore_radius_m", "start_escape_turn_min_radial_m"):
            if not (0.15 <= getattr(self, _name) <= 0.40):
                raise ValueError(f"{_name} must be within 0.15-0.40")
        if not (0.2 <= self.start_escape_depart_m <= 3.0):
            raise ValueError("start_escape_depart_m must be within 0.2-3.0")
        # Logging only: a decision tick longer than 1 s writes `tick_profile` (total length + the measured
        # planner stages that ran inside it), so the next field run attributes every executor_stall.
        self.stall_attribution = bool(self.declare_parameter("stall_attribution", False).value)
        self.recovery_position_only_retrace = bool(self.declare_parameter("recovery_position_only_retrace", False).value)
        self.progress_strict_recede_m = max(0.0, float(self.declare_parameter("progress_strict_recede_m", 0.0).value))
        self.transit_allow_checked = bool(self.declare_parameter("transit_allow_checked", False).value)
        self.nav_timeout_min_s = float(self.declare_parameter("nav_timeout_min_s", 45.0).value)
        if not math.isfinite(self.nav_timeout_min_s) or not (10.0 <= self.nav_timeout_min_s <= 100.0):
            raise ValueError("nav_timeout_min_s must be finite and within 10.0-100.0")
        self.nav_timeout_speed_mps = float(self.declare_parameter("nav_timeout_speed_mps", 0.20).value)
        if not math.isfinite(self.nav_timeout_speed_mps) or not (0.10 <= self.nav_timeout_speed_mps <= 0.40):
            raise ValueError("nav_timeout_speed_mps must be finite and within 0.10-0.40")
        self.nav_timeout_from_plan = bool(self.declare_parameter("nav_timeout_from_plan", False).value)
        self.nav_timeout_plan_max_s = float(self.declare_parameter("nav_timeout_plan_max_s", 120.0).value)
        if not math.isfinite(self.nav_timeout_plan_max_s) or not (30.0 <= self.nav_timeout_plan_max_s <= 240.0):
            raise ValueError("nav_timeout_plan_max_s must be finite and within 30.0-240.0")
        if self.nav_timeout_from_plan:
            self.create_subscription(NavPath, '/plan', self._on_nav_plan, qos_profile_sensor_data)
        self._latest_scan = None
        self._latest_scan_t = -math.inf
        self._start_blocked_spots = deque(maxlen=6)
        self._recovery_fail_spots = deque(maxlen=8)
        self._last_reached_goal = None
        self._last_aborted_goal = None
        if self.recovery_escape_v2 or self.recovery_escape_v3:
            self.create_subscription(LaserScan, "/scan", self._on_escape_scan, qos_profile_sensor_data)
        self.force_recovery_at = float(self.declare_parameter("debug_force_recovery_at", -1.0).value)
        self.trail = Trail(0.15)
        self.fast_escape = bool(self.declare_parameter('fast_escape', False).value)
        self.stuck = StuckMonitor(0.30, 2, float(self.declare_parameter(
            "stuck_no_progress_sec", 20.0 if self.fast_escape else 40.0).value))
        self.rec, self.recoveries, self.forced = None, 0, False
        # separate budgets: bumps must not use up the dead-end budget (SIL start A: 6 bump
        # recoveries, then 251 s of goals aborting from a lethal start with no recovery left)
        self.bump_recoveries, self.unblocks, self.instant_aborts = 0, 0, 0
        self.marker_pull = bool(self.declare_parameter("marker_pull", True).value)
        self.ghost_track_confirm_guard = bool(self.declare_parameter("ghost_track_confirm_guard", False).value)
        self.ghost_track_min_obs = max(2, int(self.declare_parameter("ghost_track_min_obs", 2).value))
        self.ghost_track_min_range_m = float(self.declare_parameter("ghost_track_min_range_m", 3.5).value)
        if not math.isfinite(self.ghost_track_min_range_m) or self.ghost_track_min_range_m < 0.0:
            raise ValueError("ghost_track_min_range_m must be finite and nonnegative")
        self.ghost_track_confirmed_radius_m = float(self.declare_parameter("ghost_track_confirmed_radius_m", 1.0).value)
        if not math.isfinite(self.ghost_track_confirmed_radius_m) or self.ghost_track_confirmed_radius_m < 0.0:
            raise ValueError("ghost_track_confirmed_radius_m must be finite and nonnegative")
        self.ghost_track_defer_max_s = float(self.declare_parameter("ghost_track_defer_max_s", 45.0).value)
        if not math.isfinite(self.ghost_track_defer_max_s) or self.ghost_track_defer_max_s < 0.0:
            raise ValueError("ghost_track_defer_max_s must be finite and nonnegative")
        self._ghost_defer_no_other_work = False
        # Far-alias suppression (W10 §25.8, default OFF). Schema exception (F1r convention): these 7
        # parameters are always declared and recorded in run_args.json; they are validated only when enabled.
        self.far_alias_suppress_enabled = bool(self.declare_parameter("far_alias_suppress_enabled", False).value)
        self.far_alias_min_range_m = float(self.declare_parameter("far_alias_min_range_m", 4.5).value)
        self.far_alias_radius_m = float(self.declare_parameter("far_alias_radius_m", 1.0).value)
        self.far_alias_release_range_m = float(self.declare_parameter("far_alias_release_range_m", 4.0).value)
        self.far_alias_release_radius_m = float(self.declare_parameter("far_alias_release_radius_m", 1.25).value)
        self.far_alias_release_quality_obs = int(self.declare_parameter("far_alias_release_quality_obs", 1).value)
        self.far_alias_max_suppress_s = float(self.declare_parameter("far_alias_max_suppress_s", 45.0).value)
        if self.far_alias_suppress_enabled:
            if not math.isfinite(self.far_alias_max_suppress_s) or self.far_alias_max_suppress_s <= 0.0:
                raise ValueError("far_alias_max_suppress_s must be finite and > 0.0 when far_alias_suppress_enabled")
            fa_vals = (self.far_alias_min_range_m, self.far_alias_radius_m,
                       self.far_alias_release_range_m, self.far_alias_release_radius_m)
            if not all(math.isfinite(v) for v in fa_vals):
                raise ValueError("far_alias_* distances must be finite when far_alias_suppress_enabled")
            if not (0.0 <= self.far_alias_release_range_m <= self.far_alias_min_range_m):
                raise ValueError("far_alias_release_range_m must be in [0, far_alias_min_range_m]")
            if not (0.35 < self.far_alias_radius_m <= self.far_alias_release_radius_m):
                raise ValueError("far_alias_radius_m must be in (0.35, far_alias_release_radius_m]")
            if self.far_alias_release_quality_obs < 1:
                raise ValueError("far_alias_release_quality_obs must be >= 1")
        self.prior_dir = str(self.declare_parameter("prior_dir", "").value)
        self.room, self.room_reg, self.room_rejected = None, None, 0
        self.room_margin = float(self.declare_parameter("room_inner_margin", 0.45).value)
        self.room_scope = str(self.declare_parameter("room_scope", "glass").value)
        # View rules = one switch for everything the 2026-11-17 field runs motivated: readable-angle
        # "seen" rule (24 px, still frames to 4 m, vertical framing), strikes on undeliverable cells,
        # real camera FOV for scan turns, 0.45 m scan clearance from mapped obstacles, hard limits
        # before v13's top-k cut. auto (default) = `field` in practice runs (dev glass guard, i.e. a
        # prior is loaded: session.bash mission-dev), `v13` otherwise (final demo). Reason: the field
        # replay of the 11-17 zone run showed grazing views counted as seen (marker never decoded),
        # but the SIL cannot reproduce that failure and a concurrent A/B there (ab42/ab43, 23 trials
        # each) found markers at the same rate while the field rules took longer in the demo
        # condition (placement median 331 vs 237-289 s, more coverage visits). The next practice run
        # is the field test; switch per run with `demo.sh start --view-rules field|v13`.
        vr = str(self.declare_parameter("view_rules", "auto").value)
        self.view_rules = vr if vr in ("field", "v13") else ("field" if self.prior_dir else "v13")
        field = self.view_rules == "field"
        if self._seen_edge_auto:
            self.seen_edge = 24.0 if field else 0.0
            self.incidence.min_edge_px = self.seen_edge
        if self.face_views or self.size_agnostic:
            self.seen_edge = self.incidence.min_edge_px = (seen_edge_param if self.size_agnostic and seen_edge_param>0 else 22.)
            self.incidence.size = self.size_min
            self.incidence.require_normal = True
        if self.seen_edge > 0 and self.readable_range > self.seen_range:
            self.seen_range = self.readable_range
            self.visibility.max_range = max(self.seen_range, self.moving_range)
        self.get_logger().info(f"view rules: {self.view_rules} (param {vr}); camera seen rule: readable >= "
                               f"{self.seen_edge:g} px (0 = v13 any angle), still range {self.seen_range:g} m")
        self._zone_wait_logged = False
        self.zone_prelock = float(self.declare_parameter("zone_prelock_radius", 1.0).value)
        # While the goal pre-filter is active (see _install_candidate_filter), goals that end in a
        # scan keep `virtual_goal_clearance` from virtual obstacles (emulated walls, bump walls: not
        # in v13's 0.30 m safe grid at all) and `scan_goal_clearance` from mapped obstacles; both
        # are relaxed only when nothing else is left. Field 2026-11-17: scans
        # at goals 0.21-0.29 m from walls or 0.24 m from an emulated wall aborted (Nav2 Spin
        # "Collision Ahead" / time allowance). scan_goal_clearance -1 (default) = 0.45 m in every
        # mode; 0 = v13's 0.30 m safe grid. (The whole-room cost once blamed on it, b33, was within
        # the run-to-run spread of a concurrent A/B.) A scan that still aborts moves the robot
        # 0.3-1.2 m to the clearest reachable spot (>= 0.45 m) and scans there (at most
        # `scan_reposition_max` times, once per spot); the local costmap at each abort is saved.
        self.scan_clearance = float(self.declare_parameter("scan_goal_clearance", -1.0).value)
        if self.scan_clearance < 0:
            self.scan_clearance = 0.45 if field else 0.0
        self.virtual_clearance = float(self.declare_parameter("virtual_goal_clearance", 0.45).value)
        # all: hard limits (room/zone while restricted, scan clearance) before v13's top-k cut in every
        # mode; restricted: only while a room/zone restriction is active; off: v13; auto (default):
        # all with the field view rules, restricted with v13's.
        self.goal_prefilter = str(self.declare_parameter("goal_prefilter", "auto").value)
        if self.goal_prefilter not in ("all", "restricted", "off"):
            self.goal_prefilter = "all" if field else "restricted"
        self.frontier_goal_mask_clearance = bool(self.declare_parameter("frontier_goal_mask_clearance", False).value)
        self.frontier_through_passage_allow = bool(self.declare_parameter("frontier_through_passage_allow", False).value)
        self.frontier_through_passage_min_clearance = max(
            0.30, float(self.declare_parameter("frontier_through_passage_min_clearance", 0.31).value))
        self.frontier_through_passage_min_unknown_cells = max(
            1, int(self.declare_parameter("frontier_through_passage_min_unknown_cells", 24).value))
        self.frontier_cleared_preempt = bool(self.declare_parameter("frontier_cleared_preempt", False).value)
        self.frontier_cleared_radius_m = float(self.declare_parameter("frontier_cleared_radius_m", 1.3).value)
        if not math.isfinite(self.frontier_cleared_radius_m) or self.frontier_cleared_radius_m <= 0.0:
            raise ValueError("frontier_cleared_radius_m must be finite and positive")
        self.frontier_cleared_max_unknown = max(
            1, int(self.declare_parameter("frontier_cleared_max_unknown", 6).value))
        self.frontier_cleared_min_dist_m = float(self.declare_parameter("frontier_cleared_min_dist_m", 0.6).value)
        if not math.isfinite(self.frontier_cleared_min_dist_m) or self.frontier_cleared_min_dist_m < 0.0:
            raise ValueError("frontier_cleared_min_dist_m must be finite and nonnegative")
        self.frontier_cleared_prefilter = bool(self.declare_parameter("frontier_cleared_prefilter", False).value)
        self.frontier_streak_rollback = bool(self.declare_parameter("frontier_streak_rollback", False).value)
        self._frontier_cleared_preempt_handle = None
        self.repos_max = int(self.declare_parameter("scan_reposition_max", 6).value)
        self.repos_from, self.scan_repositions, self.clearance_relaxed = [], 0, 0
        self._scan_abort_pose = None
        self._scan_abort_count = 0
        self._clear_cache, self._raised_cache = None, None
        self.bump_walls = BumpWalls() if bool(self.declare_parameter("bump_walls", True).value) else None
        # Planner cells (0.15 m) promised by the viewpoint/scan planner but still unseen after a
        # completed scan from a pose that should have shown them get a strike; at
        # `view_strike_limit` strikes they are no longer targets (0 = off, v13).
        self.strike_limit = int(self.declare_parameter("view_strike_limit", -1).value)
        if self.strike_limit < 0:
            self.strike_limit = 2 if field else 0
        self.view_strikes, self.view_exhausted, self._strike_at = {}, set(), None
        # Scan turn planning assumes this camera half-FOV. v13: 38 deg (inner part of Isaac's 90 deg
        # camera); the OAK-D RGB at 640 px / fx 509 has 32.1 deg. -1 = camera_info - 4 deg, 0 = v13.
        self.scan_fov_param = float(self.declare_parameter("scan_half_fov_deg", -1.0).value)
        if self.scan_fov_param < 0 and not field:
            self.scan_fov_param = 0.0            # v13 rules: v13's 38 deg, v13 scan_angle untouched
        self.camera_width_px = None
        if self.strike_limit > 0 or self.scan_fov_param != 0:
            self._install_view_bookkeeping()
        # Face-aware seen memory (field rules): v13 keeps one "seen" flag per 0.15 m cell and calls a
        # surface novel only if no cell of its 3x3 neighbourhood is seen, so the back or side of a
        # desk, column, locker or box closed its front. SIL 2026-11-18 (29 placements): every
        # desk-end miss in both rule sets was passed at 0.7-2.1 m, with 7/9 cells around the marker
        # already "seen" from behind (incidence 111-136 deg). Here each seen cell also records which
        # way the observed face points (grid normal oriented to the camera; viewing direction where
        # the grid has no clear normal) in `seen_face_bins` sectors, and a surface is novel unless a
        # neighbour cell was seen facing the same sector +-1. 0 (default) = v13 cell rule.
        # Off by default: a concurrent SIL A/B (16 trials each, field rules, same code) found desk
        # ends 22/31 vs 20/31 with it, but other placements 9/12 vs 12/12 in the demo condition,
        # markers 36/48 vs 37/48, time-outs 11 vs 9 and collisions 8 vs 0 (more back-side views near
        # furniture). Enable per run: TB4_AUTOPILOT_PARAMS='{"seen_face_bins": 8}'.
        self.face_bins = max(int(self.declare_parameter("seen_face_bins", 8 if self.face_views else 0).value), 0)
        self.face_strict_neighbors = bool(self.declare_parameter("seen_face_strict_neighbors", False).value)
        self.face_exact_self = bool(self.declare_parameter("seen_face_exact_self", False).value)
        self.seen_face, self._face_last = {}, None
        self.seen_face_t1, self._face_last_t1 = {}, None
        self.hang_after = float(self.declare_parameter("hang_dump_after", 20.0).value)
        self._hang_file = None
        # Goal requests whose accept/reject response never arrives (sent while Nav2 was being reset)
        # are dropped after `goal_response_timeout` s; a late acceptance of a dropped request is
        # cancelled. While the NavigateToPose server is unavailable no goal is sent, and a rejected
        # goal is taken off the visited list and retried after 1 s. VM SIL 2026-11-18: a 6 s stall
        # made the lifecycle manager reset Nav2 (bond 5 s); a goal sent during the reset never got a
        # response and v13 waited on it (`pending`) for the rest of the run, 150-190 s idle.
        self.goal_response_timeout = float(self.declare_parameter("goal_response_timeout", 5.0).value)
        self._req_future, self._req_wall, self._req_kind = None, 0.0, None
        self._abandoned = set()
        self.goals_lost = self.goals_rejected = self.late_cancelled = 0
        self.nav_down_since, self.nav_outages, self.nav_down_total = None, 0, 0.0
        for client in (self.nav, self.spin):
            self._wrap_send(client)
        if self.face_bins > 0:
            self._install_face_seen()
        self.local_costmap, self.abort_snapshots = None, 0
        self.reposition_turn_radius = self.declare_parameter('reposition_turn_radius', 0.).value
        self.transit_tree = self.declare_parameter('transit_tree', '').value
        self.create_subscription(OccupancyGrid, "/local_costmap/costmap", self._on_local_costmap, 1)
        self.progress_timeout = float(self.declare_parameter("progress_timeout", 30.0).value)
        self.progress_gain = float(self.declare_parameter("progress_min_gain", 0.25).value)
        self.prog_best, self.prog_t, self.prog_cancelled, self.no_progress = None, None, False, 0
        self.idle_sec = float(self.declare_parameter("idle_escape_sec", 30.0).value)
        self.idle_max = int(self.declare_parameter("idle_escape_max", 4).value)
        self.idle_relax_preserve_s = max(0.0, float(self.declare_parameter("idle_relax_preserve_s", 0.0).value))
        self.pinched_start_retrace_enabled = bool(
            self.declare_parameter("pinched_start_retrace_enabled", False).value)
        self.pinched_start_edt_m = float(
            self.declare_parameter("pinched_start_edt_m", 0.27).value)
        if not math.isfinite(self.pinched_start_edt_m) or self.pinched_start_edt_m <= 0.0:
            raise ValueError("pinched_start_edt_m must be finite and positive")
        self.last_nav, self.idle_escapes = None, 0
        self._last_pinched_retrace_t = -1e9
        self._nflb_last_empty_pinch = False
        self._nflb_last_empty_edt_m = None
        self._idle_pairs = deque(maxlen=3)
        self._idle_zero_scan_at = None
        self._idle_plan_empty = False
        self.virtual = bool(self.declare_parameter("virtual_obstacles", True).value)
        self.bumps, self.last_bump = [], -100.0
        self._backup_limited_at = -math.inf
        self.room_ring_pts = []
        self.route_rings = []
        if self._collision is not None:
            self._collision_pub = self.create_publisher(PointCloud2, '/demo/raised_obstacles', 1)
            self.create_timer(.4, self._publish_collision)
            self.create_timer(30., self._collision_stats)
        self.virtual_pub = self.create_publisher(PointCloud2, "/demo/virtual_obstacles", 1)
        # v11a.13 F1r: the same 1 Hz steady timer; its wrapper adds the audit flush after the publish.
        self.create_timer(1.0, self._virtual_timer_tick, clock=Clock(clock_type=ClockType.STEADY_TIME))
        try:
            from irobot_create_msgs.msg import HazardDetectionVector
            pi_topic = self.declare_parameter('pi_hazard_topic', '').value
            callback = self._on_wired_hazard if pi_topic else self._on_hazard
            self.create_subscription(HazardDetectionVector, "/hazard_detection", callback, qos_profile_sensor_data)
            if pi_topic:
                self.create_subscription(HazardDetectionVector, pi_topic, callback, qos_profile_sensor_data)
        except ImportError:
            pass
        self.scan_mode = str(self.declare_parameter("scan_mode", "stepped").value)
        self.scan_step = float(self.declare_parameter("scan_step", 0.9).value)
        self.scan_dwell = float(self.declare_parameter("scan_dwell", 0.75).value)
        self.exploration = exploration_params({
            key: self.declare_parameter(key, default).value
            for key, default in EXPLORATION_DEFAULTS.items()
        })
        self.perimeter = None
        if self.exploration["explore_strategy"] == "perimeter":
            self.perimeter = boundary_search.Perimeter(self.exploration["perimeter_second_loop"],
                                                       self.exploration["perimeter_time_cap"], self.event)
        self.perimeter_initial = self.perimeter is not None
        self.perimeter_scan = False
        self.perimeter_choice = self.perimeter_goal = self.perimeter_dwell = None
        self.perimeter_guard_hold = False
        self.step_left, self.step_timer, self.step_sign = 0.0, None, 1.0
        self.create_subscription(String, "/demo/prior_room", self._on_prior_room, latch)
        self.mac_view_goal = None
        if os.environ.get('TB4_MAC_ADVISOR') == '1':
            from mac_view_goal import MacViewGoal
            self.mac_view_goal = MacViewGoal(self, self.declare_parameter('mac_view_robot_radius', 0.).value)
        self.pulls, self.pull_choice = PullLedger(), None
        self.track_reseed = bool(self.declare_parameter("track_reseed", True).value)
        self.track_alt, self.track_reseeds = {}, 0
        self.track_dead_far_reseed = bool(self.declare_parameter("track_dead_far_reseed", False).value)
        self.track_dead_far_s = float(self.declare_parameter("track_dead_far_s", 30.0).value)
        self.track_far_m = float(self.declare_parameter("track_far_m", 3.0).value)
        self.track_range_k = float(self.declare_parameter("track_range_k", 0.025).value)
        self.pull_preempt_refund = bool(self.declare_parameter("pull_preempt_refund", False).value)
        self.pull_preempt_s = float(self.declare_parameter("pull_preempt_s", 5.0).value)
        self.pull_preempt_m = float(self.declare_parameter("pull_preempt_m", 0.5).value)
        self.stale_far_retrace = bool(self.declare_parameter("stale_far_retrace", False).value)
        self.stale_far_attempts = int(self.declare_parameter("stale_far_attempts", 3).value)
        self.stale_far_standoff_m = float(self.declare_parameter("stale_far_standoff_m", 1.3).value)
        if self.stale_far_retrace:
            self._stale, self._retraced = {}, set()
        self.toohigh_near_only = bool(self.declare_parameter("toohigh_near_only", False).value)
        if self.toohigh_near_only:
            self._l1_relaxed = set()
        self.flex_idle_coverage = bool(self.declare_parameter("flex_idle_coverage", False).value)
        self.flex_hop_bounds = bool(self.declare_parameter("flex_hop_bounds", False).value)
        self.tier1_hop_summary_log = bool(self.declare_parameter("tier1_hop_summary_log", False).value)
        self.arrival_marker_relook_once = bool(self.declare_parameter("arrival_marker_relook_once", False).value)
        self.relook_reapproach_once = bool(self.declare_parameter("relook_reapproach_once", False).value)
        if self.arrival_marker_relook_once or self.relook_reapproach_once:
            from arrival_relook import ArrivalRelook
            self._arrival_relook = ArrivalRelook()
        self.robot_offline_since = None
        self.exec_beat = self.exec_resume = -1.0
        self.create_timer(0.1, self._exec_heartbeat, clock=Clock(clock_type=ClockType.STEADY_TIME))
        self.recovery_pub = self.create_publisher(TwistStamped, "/demo/recovery_cmd", 10)
        self.recovery_swept_handoff = self.declare_parameter("recovery_swept_handoff", False).value
        if self.recovery_swept_handoff:
            self.create_subscription(Stamp, "/demo/recovery_reverse_veto", self._on_reverse_veto, 10)
        self.guard_radial = None
        self.guard_rear = None
        self.guard_front = None
        self.create_subscription(String, "/demo/guard_state", self._on_guard, latch)
        self.create_timer(0.1, self._recovery_tick, clock=Clock(clock_type=ClockType.STEADY_TIME))
        # Promote only the no-prior demo regime tested at 0.30; practice contacts increased.
        demo_sweep = not self.prior_dir and self.view_rules == 'v13' and abs(self.travel_speed-.30)<1e-6
        self.scan_policy = self.declare_parameter('scan_policy', 'sector' if demo_sweep else 'full').value
        if self.scan_policy not in ('full', 'sector'):
            raise ValueError('scan_policy must be full or sector')
        near_enabled = self.declare_parameter('near_sector', False).value
        near_record = self.declare_parameter('near_sector_record', False).value
        self.near_sector = None
        if near_enabled or near_record:
            from near_sector import NearSector
            self.near_sector = NearSector(near_enabled, near_record)
        self.weave = self.declare_parameter('weave', demo_sweep).value
        self.weave_deg = self.declare_parameter('weave_max_deg', 25.).value
        self.sweep_queue = []
        self.sweep_initial = True
        enabled = self.declare_parameter('tiered_seen', False).value
        switch_s = float(self.declare_parameter('tiered_switch_s', 300.).value)
        clearance = float(self.declare_parameter('tier1_raised_clearance_m', 0.).value)
        clearance_all = bool(self.declare_parameter('raised_clearance_all_tiers', False).value)
        path_check = bool(self.declare_parameter('raised_clearance_path_check', False).value)
        starve_s = float(self.declare_parameter('raised_clearance_starve_s', 0.).value)
        max_z = float(self.declare_parameter('raised_clearance_max_z', 0.).value)
        soft = bool(self.declare_parameter('tiered_soft_fallback', False).value)
        probe_limit = max(1, int(self.declare_parameter('tier1_probe_limit', 2).value))
        self.tier1_seen_size_m = float(self.declare_parameter('tier1_seen_size_m', 0.).value)
        self.tier1_match_camera_range = bool(self.declare_parameter('tier1_match_camera_range', False).value)
        self.tsp_clearance = max(0.23, float(self.declare_parameter('tsp_clearance', 0.25).value))
        self.scan_max_sectors = max(1, int(self.declare_parameter('scan_max_sectors', 1).value))
        self.coverage_scan_max_sectors = max(0, int(self.declare_parameter('coverage_scan_max_sectors', 0).value))
        self._arrival_scan_kind = None
        self.scan_visit_memory_ttl_s = float(self.declare_parameter('scan_visit_memory_ttl_s', 60.).value)
        self.furniture_end_skip_confirmed = bool(self.declare_parameter('furniture_end_skip_confirmed', False).value)
        self.furniture_end_late_max_m = float(self.declare_parameter('furniture_end_late_max_m', 0.).value)
        self.tiers = None
        if enabled:
            from tiered_seen import Tiers
            self.tiers = Tiers(self, switch_s, clearance, clearance_all, path_check, starve_s, max_z, soft, probe_limit=probe_limit)
            if self.face_bins > 0:
                if self.tier1_match_camera_range:
                    self._install_face_seen(self.tiers.big, seen_face=self.seen_face_t1, inc=self.tiers.inc)
                else:
                    self._install_face_seen(self.tiers.big)
        args_file = self.out / 'run_args.json'
        configured_run = (str(self.out) != "/tmp/osp_results"
                          or "output_dir" in getattr(self, "_parameter_overrides", {}))
        if configured_run and (args_file.is_file() or self.perimeter is not None or self.structure_pair_retire or self.recovery_swept_handoff):
            args = json.loads(args_file.read_text()) if args_file.is_file() else {}
            if self.visits is not None:
                args.update(prefer_unvisited=True, visit_map_input=source, excluded_marker_id=self.excluded_marker_id)
            if self.optical_alignment:
                args['optical_structure_alignment'] = True
            if self.near_sector is not None:
                args.update(near_sector=near_enabled, near_sector_record=near_record, **self.near_sector.settings())
            args["surface_route"] = self.surface_route is not None
            args["surface_route_interleaved"] = bool(interleaved or survey)
            args["structure_survey"] = bool(survey)
            if legacy_corner or outline:
                args["outline_inspection" if outline else "box_corner_probe"] = True
            args["recovery_swept_handoff"] = self.recovery_swept_handoff
            args["bumper_escape"] = self.bumper_escape is not None
            args["structure_pair_retire"] = self.structure_pair_retire
            args["marker_reacquire"] = bool(getattr(self, "marker_reacquire", False))
            args['weak_visual_cue'] = self.weak_holder is not None
            args['transit_surface_glance'] = self.transit is not None
            if self.end_census: args["furniture_end_census"] = True
            if panel_edges: args["furniture_end_panel_edges"] = True
            if self.arrival_enabled:
                args.update(arrival_face_yaw=True,arrival_face_max_turn_s=self.arrival_budget,arrival_face_range_m=self.arrival_range,arrival_face_turn_overhead_s=self.arrival_turn_overhead_s)
            args.update(tiered_soft_fallback=soft, raised_clearance_max_z=max_z, raised_clearance_path_check=path_check, raised_clearance_starve_s=starve_s, tier1_raised_clearance_m=clearance, raised_clearance_all_tiers=clearance_all, tiered_seen=bool(enabled), tiered_switch_s=switch_s, face_coverage=self.face_coverage, seen_size_m=self.seen_size_m, end_size_m=self.end_size_m, abeam_glance=self.abeam_glance, size_agnostic=self.size_agnostic, marker_size_min=self.size_min, marker_size_max=self.size_max, face_views=self.face_views, scan_policy=self.scan_policy, weave=self.weave, weave_max_deg=self.weave_deg,
                        fast_escape=self.fast_escape, stuck_no_progress_sec=self.stuck.no_progress_sec,
                        end_batch=self.batch is not None, end_batch_budget_s=self.end_batch_budget,
                        furniture_end_looks=self.furniture_end_looks,
                        furniture_end_max_detour_sec=self.furniture_detour_sec,
                        furniture_end_sweep_after_sec=self.furniture_sweep_after,
                        furniture_end_low_frontiers=self.furniture_low_frontiers,
                        furniture_end_dwell_sec=max(DWELL_MIN, self.scan_dwell),
                        perimeter_standoff_m=boundary_search.STANDOFF,
                        perimeter_leg_spacing_m=boundary_search.GOAL_SPACING,
                        perimeter_inner_offset_m=boundary_search.INNER_OFFSET,
                        perimeter_yaw_deg=boundary_search.YAW_DEG,
                        perimeter_dwell_sec=max(boundary_search.MIN_DWELL, self.scan_dwell),
                        tsp_exploration=self.tsp_exploration,
                        tsp_local_radius=self.tsp_local_radius,
                        tsp_local_max_streak=self.tsp_local_max_streak,
                        tsp_frontier_only=self.tsp_frontier_only,
                        tsp_local_first=self.tsp_local_first,
                        tsp_coverage=self.tsp_coverage,
                        frontier_split_span=self.frontier_split_span,
                        min_frontier_cells=self.min_frontier_cells,
                        irls_marker_fusion=self.irls_marker_fusion,
                        drive_by_mode=self.drive_by_mode,
                        drive_by_scan_min_rays=self.drive_by_scan_min_rays,
                        coverage_drive_by_min_rays=self.coverage_drive_by_min_rays,
                        explore_drive_by_min_rays=self.explore_drive_by_min_rays,
                        coverage_scan_max_sectors=self.coverage_scan_max_sectors,
                        coverage_skip_arrival_face=self.coverage_skip_arrival_face,
                        drive_by_skip_confirm_scan=self.drive_by_skip_confirm_scan,
                        drive_by_explore_scan=self.drive_by_explore_scan,
                        outline_frontier_cooldown_s=self.outline_frontier_cooldown_s,
                        outline_frontier_max_path_m=self.outline_frontier_max_path_m,
                        outline_frontier_max_goals=self.outline_frontier_max_goals,
                        outline_defer_while_frontiers=self.outline_defer_while_frontiers,
                        outline_dwell_cap_s=self.outline_dwell_cap_s,
                        outline_phase2_cooldown_s=self.outline_phase2_cooldown_s,
                        outline_tail_interleave=self.outline_tail_interleave,
                        outline_skip_seen_visibility=self.outline_skip_seen_visibility,
                        structure_views_enabled=self.structure_views_enabled,
                        end_strip_soft_weight=self.end_strip_soft_weight,
                        end_strip_unlock_on_last_marker=self.end_strip_unlock_on_last_marker,
                        global_view_compact_bonus=self.global_view_compact_bonus,
                        global_view_sublinear_gain=self.global_view_sublinear_gain,
                        tail_search_mode=self.tail_search_mode,
                        tail_search_min_elapsed_s=self.tail_search_min_elapsed_s,
                        tail_search_fallback_elapsed_s=self.tail_search_fallback_elapsed_s,
                        tiered_switch_on_last_marker=self.tiered_switch_on_last_marker,
                        frontier_tsp_interior_first=self.frontier_tsp_interior_first,
                        tsp_hysteresis_s=self.tsp_hysteresis_s,
                        frontier_tsp_hysteresis_s=self.frontier_tsp_hysteresis_s,
                        scan_order_optimal=self.scan_order_optimal,
                        global_view_hub_cover=self.global_view_hub_cover,
                        global_view_hub_ml_tsp=self.global_view_hub_ml_tsp,
                        minimal_arc_scan_enabled=self.minimal_arc_scan_enabled,
                        scan_secondary_min_rays=self.scan_secondary_min_rays,
                        seen_height_gate_enabled=self.seen_height_gate_enabled,
                        seen_max_incidence_deg=self.seen_max_incidence_deg,
                        seen_unknown_normal_cos=self.seen_unknown_normal_cos,
                        seen_hybrid_normal=self.seen_hybrid_normal,
                        seen_face_exact_self=self.face_exact_self,
                        compact_lookback_enabled=self.compact_lookback_enabled,
                        compact_lookback_turn_all_phases=self.compact_lookback_turn_all_phases,
                        compact_lookback_only_last_marker=self.compact_lookback_only_last_marker,
                        compact_lookback_pass_radius_m=self.compact_lookback_pass_radius_m,
                        compact_lookback_max_detour_m=self.compact_lookback_max_detour_m,
                        compact_lookback_in_place_max_m=self.compact_lookback_in_place_max_m,
                        compact_lookback_max_nav=self.compact_lookback_max_nav,
                        compact_lookback_max_turns=self.compact_lookback_max_turns,
                        compact_lookback_min_face_cells=self.compact_lookback_min_face_cells,
                        compact_lookback_free_normals=self.compact_lookback_free_normals,
                        compact_lookback_prioritize_compact=self.compact_lookback_prioritize_compact,
                        compact_lookback_min_host_span_m=self.compact_lookback_min_host_span_m,
                        compact_lookback_min_host_cells=self.compact_lookback_min_host_cells,
                        compact_lookback_nav_after_s=self.compact_lookback_nav_after_s,
                        compact_lookback_nav_after_confirmed=self.compact_lookback_nav_after_confirmed,
                        compact_lookback_nav_gate_mode=self.compact_lookback_nav_gate_mode,
                        compact_lookback_retire_failed_turn=self.compact_lookback_retire_failed_turn,
                        compact_lookback_turn_cooldown_s=self.compact_lookback_turn_cooldown_s,
                        strike_occlusion_guard_enabled=self.strike_occlusion_guard_enabled,
                        global_view_defer_while_frontiers=self.global_defer_while_frontiers,
                        global_view_tsp=self.global_view_tsp,
                        global_view_tsp_min_sep_m=self.global_view_tsp_min_sep_m,
                        global_view_phase2_tiers=self.global_view_phase2_tiers,
                        global_view_tsp_dist_weight=self.global_view_tsp_dist_weight,
                        global_view_tsp_dedup_sep_m=self.global_view_tsp_dedup_sep_m,
                        global_view_tsp_min_views=self.global_view_tsp_min_views,
                        global_view_tsp_max_k=self.global_view_tsp_max_k,
                        global_view_tsp_los_nms=self.global_view_tsp_los_nms,
                        global_view_unvisited_dist_m=self.global_view_unvisited_dist_m,
                        global_view_unvisited_max_inject=self.global_view_unvisited_max_inject,
                        global_view_unvisited_boost=self.global_view_unvisited_boost,
                        near_sector_explore_arrival=self.near_sector_explore_arrival,
                        global_view_late_after_s=self.global_late_after_s,
                        global_view_late_interleave=self.global_view_late_interleave,
                        global_view_late_interleave_cooldown_s=self.global_view_late_interleave_cooldown_s,
                        global_view_late_interleave_min_streak=self.global_view_late_interleave_min_streak,
                        global_view_late_interleave_min_gain=self.global_view_late_interleave_min_gain,
                        global_view_cooldown_from_completion=self.global_view_cooldown_from_completion,
                        global_view_max_consecutive=self.global_view_max_consecutive,
                        global_view_far_frontier_dist_m=self.global_view_far_frontier_dist_m,
                        global_view_far_frontier_joint_m=self.global_view_far_frontier_joint_m,
                        global_view_far_frontier_max_count=self.global_view_far_frontier_max_count,
                        global_view_far_frontier_gain=self.global_view_far_frontier_gain,
                        global_view_far_frontier_min_progress_m=self.global_view_far_frontier_min_progress_m,
                        global_view_far_frontier_max_detour_ratio=self.global_view_far_frontier_max_detour_ratio,
                        global_view_far_frontier_min_gain=self.global_view_far_frontier_min_gain,
                        close_fusion_max_w=self.close_fusion_max_w,
                        still_close_hold_s=self.still_close_hold_s,
                        confirm_close_gate=self.confirm_close_gate,
                        confirm_close_min_obs=self.confirm_close_min_obs,
                        confirm_close_range_m=self.confirm_close_range_m,
                        confirm_final_still_hold_s=self.confirm_final_still_hold_s,
                        cancel_approach_on_confirm=self.cancel_approach_on_confirm,
                        cancel_approach_max_dist_m=self.cancel_approach_max_dist_m,
                        cancel_approach_still_hold_s=self.cancel_approach_still_hold_s,
                        cancel_approach_final_refine_dist_m=self.cancel_approach_final_refine_dist_m,
                        track_odom_reanchor=self.track_odom_reanchor,
                        nflb_enabled=self.nflb_enabled,
                        nflb_after_s=self.nflb_after_s,
                        nflb_cancel_on_raised=self.nflb_cancel_on_raised,
                        nflb_raised_cancel_radius_m=self.nflb_raised_cancel_radius_m,
                        nflb_any_confirmed_after_s=self.nflb_any_confirmed_after_s,
                        nflb_tour_commit_enabled=self.nflb_tour_commit_enabled,
                        nflb_full_replan_min_s=self.nflb_full_replan_min_s,
                        nflb_full_replan_growth_frac=self.nflb_full_replan_growth_frac,
                        nflb_min_new_patches_replan=self.nflb_min_new_patches_replan,
                        nflb_replan_stable_checks=self.nflb_replan_stable_checks,
                        nflb_budget_aware=self.nflb_budget_aware,
                        nflb_stop_fixed_s=self.nflb_stop_fixed_s,
                        nflb_travel_s_per_m=self.nflb_travel_s_per_m,
                        nflb_budget_reserve_s=self.nflb_budget_reserve_s,
                        nflb_patch_weighting_enabled=self.nflb_patch_weighting_enabled,
                        nflb_heading_set_cover_enabled=self.nflb_heading_set_cover_enabled,
                        nflb_obs_vfov_envelope_enabled=self.nflb_obs_vfov_envelope_enabled,
                        nflb_obs_marker_z_min_m=self.nflb_obs_marker_z_min_m,
                        nflb_obs_marker_z_max_m=self.nflb_obs_marker_z_max_m,
                        nflb_obs_min_range_m=self.nflb_obs_min_range_m,
                        nflb_obs_max_incidence_deg=self.nflb_obs_max_incidence_deg,
                        nflb_tier2_in_tail_enabled=self.nflb_tier2_in_tail_enabled,
                        nflb_latency_order_enabled=self.nflb_latency_order_enabled,
                        nflb_prefix_cliff_guard_enabled=self.nflb_prefix_cliff_guard_enabled,
                        nflb_t1_strict_stage3=self.nflb_t1_strict_stage3,
                        nflb_latency_first_orienteering=self.nflb_latency_first_orienteering,
                        nflb_lfo_alpha=self.nflb_lfo_alpha,
                        nflb_verify_weak_seen_enabled=self.nflb_verify_weak_seen_enabled,
                        nflb_t3_opportunistic_heading_enabled=self.nflb_t3_opportunistic_heading_enabled,
                        nflb_goal_checker_enabled=self.nflb_goal_checker_enabled,
                        nflb_settled_arrival_enabled=self.nflb_settled_arrival_enabled,
                        nflb_yaw_departure_opt_enabled=self.nflb_yaw_departure_opt_enabled,
                        nflb_fast_scan_turn_enabled=self.nflb_fast_scan_turn_enabled,
                        nflb_still_gated_dwell_enabled=self.nflb_still_gated_dwell_enabled,
                        nflb_precompute_next_enabled=self.nflb_precompute_next_enabled,
                        nflb_odom_skew_tolerant_enabled=self.nflb_odom_skew_tolerant_enabled,
                        nflb_stall_gap_tol_enabled=self.nflb_stall_gap_tol_enabled,
                        nflb_near_nav_m=self.nflb_near_nav_m,
                        nflb_promote_recessed_walls=self.nflb_promote_recessed_walls,
                        nflb_near_nav_occ_max_m=self.nflb_near_nav_occ_max_m,
                        nflb_near_nav_unk_max_m=self.nflb_near_nav_unk_max_m,
                        nflb_recessed_pocket_promote_enabled=self.nflb_recessed_pocket_promote_enabled,
                        nflb_recessed_pocket_dn_thresh_m=self.nflb_recessed_pocket_dn_thresh_m,
                        nflb_last_call_enabled=self.nflb_last_call_enabled,
                        nflb_last_call_remaining_s=self.nflb_last_call_remaining_s,
                        nflb_last_call_margin_s=self.nflb_last_call_margin_s,
                        far_alias_suppress_enabled=self.far_alias_suppress_enabled,
                        far_alias_min_range_m=self.far_alias_min_range_m,
                        far_alias_radius_m=self.far_alias_radius_m,
                        far_alias_release_range_m=self.far_alias_release_range_m,
                        far_alias_release_radius_m=self.far_alias_release_radius_m,
                        far_alias_release_quality_obs=self.far_alias_release_quality_obs,
                        far_alias_max_suppress_s=self.far_alias_max_suppress_s,
                        nflb_latency_order_deterministic_enabled=self.nflb_latency_order_deterministic_enabled,
                        nflb_latency_order_units_per_ms=self.nflb_latency_order_units_per_ms,
                        nflb_latency_order_safety_wall_ms=self.nflb_latency_order_safety_wall_ms,
                        nflb_replan_continuity_enabled=self.nflb_replan_continuity_enabled,
                        nflb_near_stop_merge_enabled=self.nflb_near_stop_merge_enabled,
                        nflb_turn_aware_leg_cost_enabled=self.nflb_turn_aware_leg_cost_enabled,
                        nflb_turn_cost_s_per_rad=self.nflb_turn_cost_s_per_rad,
                        nav2_c6_rpp_smac_trim=os.environ.get("TB4_NAV2_C6_RPP_SMAC_TRIM", "").strip().lower() in ("1", "true", "yes", "on"),
                        approach_standoff_max_m=self.approach_standoff_max_m,
                        confirm_max_range_m=self.confirm_max_range_m,
                        approach_confirm_range_cap=self.approach_confirm_range_cap,
                        approach_confirm_margin_m=self.approach_confirm_margin_m,
                        approach_bearing_cycle=self.approach_bearing_cycle,
                        approach_retry_cap_enabled=self.approach_retry_cap_enabled,
                        approach_retry_min_angle_deg=self.approach_retry_min_angle_deg,
                        pinched_start_retrace_enabled=self.pinched_start_retrace_enabled,
                        pinched_start_edt_m=self.pinched_start_edt_m,
                        safe_grid_main_component_guard=self.safe_grid_main_component_guard,
                        frontier_through_passage_min_unknown_cells=self.frontier_through_passage_min_unknown_cells,
                        frontier_cleared_preempt=self.frontier_cleared_preempt,
                        frontier_cleared_radius_m=self.frontier_cleared_radius_m,
                        frontier_cleared_max_unknown=self.frontier_cleared_max_unknown,
                        frontier_cleared_min_dist_m=self.frontier_cleared_min_dist_m,
                        adaptive_speed_limit=self.adaptive_speed_limit,
                        revisit_gaussian_radius=self.revisit_gaussian_radius,
                        confirmed_repel_radius=self.confirmed_repel_radius,
                        **self.exploration)
            tmp = args_file.with_suffix('.scan.tmp')
            tmp.write_text(json.dumps(args)+'\n')
            tmp.replace(args_file)
        self.plan_pub = self.create_publisher(String, '/demo/explore_plan', latch)
        self.plan = dict(goal=None, waypoints=[], scan_sectors=[], scan_skipped=False)
        self.sweep_cost = None
        if self.weave or self.abeam_glance or self.transit is not None or self.weak_holder is not None or self.corner_route is not None:
            self.create_subscription(OccupancyGrid, '/global_costmap/costmap',
                                     lambda m: setattr(self, 'sweep_cost', m), latch)
        if self.unexplored_region_unblock_retry_once:
            from far_unexplored_guard import RegionGuard
            self._region_guard = RegionGuard()
            if not (self.weave or self.abeam_glance or self.transit is not None
                    or self.weak_holder is not None or self.corner_route is not None):
                self.create_subscription(OccupancyGrid, '/global_costmap/costmap',
                                         lambda m: setattr(self, 'sweep_cost', m), latch)
        self.blocked_pub = self.create_publisher(String, "/demo/blocked_zones", latch)
        self.blocked_viz = self.create_publisher(MarkerArray, "/demo/blocked_zones_markers", latch)
        self._install_candidate_filter()
        if self._faces is not None:
            self._fc_stats = dict(ranks=0, input_poses=0, surface_choices=0, fallbacks=0, dispatched=0)
            self.create_timer(30., self._emit_facecov_stats, clock=Clock(clock_type=ClockType.STEADY_TIME))
        self._publish_blocked()   # clear zones left on the dashboard by a previous run
        if self.furniture_end_looks:
            self.event("furniture_end_enabled", raised_depth=self.raised is not None,
                       max_detour_sec=self.furniture_detour_sec, sweep_after_sec=self.furniture_sweep_after,
                       low_frontiers=self.furniture_low_frontiers, dwell_sec=max(DWELL_MIN, self.scan_dwell))

    # --- run-local blocked zones --------------------------------------------
    def _publish_visit_costs(self, msg):
        if msg.header.frame_id != 'map':
            return
        info, origin = msg.info, msg.info.origin
        grid = np.frombuffer(msg.data, np.int8).reshape(info.height, info.width)
        costs = self.visits.costs(grid, info.resolution,
                                  (origin.position.x, origin.position.y, _yaw_from_quat(origin.orientation)))
        if costs is not grid:
            out = OccupancyGrid(header=msg.header, info=info)
            out.data.frombytes(costs.tobytes())
            msg = out
        self.visit_map_pub.publish(msg)

    def _install_candidate_filter(self):
        # v13.tick() looks these names up in its module globals on every call.
        self.v13_frontier_goals = v13.frontier_goals
        v13.frontier_goals = lambda *a, **k: self._frontier_then_local(*a, **k)
        coverage, viewpoints = v13.coverage_goals, self.visibility.goals

        # While a room/zone restriction is active, the allowed area and the scan clearance are
        # applied BEFORE v13's top-5 cut (local_views.camera_view_goals / coverage_view_goals):
        # filtering the 5 afterwards left no goal for 272 s of the 600 s zone field run on
        # 2026-11-17 (first in-zone viewpoint ranked 280th). Blocked zones and raised objects stay
        # post-filters as in v13: pre-filtering them too sent the whole-room SIL set to low-gain
        # viewpoints next to desks (coverage visits 10 -> 19, 3 of 15 runs timed out, b33/b35).
        def _active_end_filter(now=None):
            ef = getattr(self, "end_filter", None)
            if ef is None:
                return None
            if getattr(self, "end_strip_unlock_on_last_marker", False):
                tracks = getattr(self, "tracks", None) or {}
                confirmed = sum(1 for t in tracks.values() if isinstance(t, dict) and t.get("confirmed"))
                if int(getattr(self, "target_count", 3)) - confirmed <= 1:
                    return None
            max_s = getattr(self, "end_strip_max_s", 0.0)
            started = getattr(self, "started", None)
            if max_s > 0.0 and started is not None:
                cur = self.now() if now is None else now
                if cur - started >= max_s:
                    return None
            return ef
        self._active_end_filter = _active_end_filter

        def _post_filter_goals(points):
            if getattr(self, "_region_guard", None):
                # The idle watchdog may have cleared the native block and the visit list.
                points = self._region_guard.ordinary(points)
            filtered = self._in_room(self.blocked.filter(points))
            tb = getattr(self, '_temp_blocked', None)
            if callable(tb) and filtered:
                now_t = self.now()
                filtered = [p for p in filtered if not tb(p, now_t)]
            return filtered

        def coverage_goals(grid, res, origin, robot, observed, attempted=()):
            memory = getattr(self, 'visits', None)
            sw_fn = DemoAutopilot._end_filter_weights_fn(self, grid, res, origin)
            if (self._prefilter_active() or memory is not None or sw_fn is not None
                    or getattr(self, "_region_guard", None)):
                out = self._eligible_first(lambda elig: coverage_view_goals(
                    grid, res, origin, robot, observed, attempted, eligible=elig, memory=memory,
                    score_weights=sw_fn), grid, res, origin)
            else:
                out = coverage(grid, res, origin, robot, observed, attempted)
            if getattr(self, "flex_idle_coverage", False) and len(self.trail.points) >= 5:
                candidates = out
                out = _post_filter_goals(candidates)
                if not out and len(candidates):
                    out = self._idle_coverage_retry(candidates, grid, res, origin, robot)
            else:
                out = _post_filter_goals(out)
            end_filter = self._active_end_filter()
            if end_filter is not None and sw_fn is None and len(out):
                out = end_filter.filter_soft(out, grid, res, origin, getattr(self, "map_version", None))
            if self.tiers:
                out = self.tiers.safe_hops(self, robot, out)
            goals = self._rank_faces(out, (grid,res,origin), robot) if self.face_coverage else out
            # v13 calls this last, after frontier and camera viewpoint choices are empty.
            self._idle_plan_empty = not len(goals)
            return goals

        def viewpoint_goals(grid, res, origin, robot, attempted=(), planner=None):
            if planner is None:
                if self.tiers is not None:
                    return self.tiers.select(self, lambda vis: viewpoint_goals(grid, res, origin, robot, attempted, vis))
                planner = self.visibility
            memory = getattr(self, 'visits', None)
            sw_fn = DemoAutopilot._end_filter_weights_fn(self, grid, res, origin)
            cb = float(getattr(self, "global_view_compact_bonus", 1.0))
            sg = bool(getattr(self, "global_view_sublinear_gain", False))
            use_tsp_cov = bool(getattr(self, 'tsp_exploration', False)) and bool(getattr(self, 'tsp_coverage', False))
            view_limit = 8 if use_tsp_cov else 5
            if (self._prefilter_active() or memory is not None or sw_fn is not None or cb > 1.0 or sg
                    or getattr(self, "_region_guard", None)):
                out = self._eligible_first(lambda elig: camera_view_goals(
                    planner, grid, res, origin, robot, attempted, eligible=elig, limit=view_limit, memory=memory,
                    compact_bonus=cb, sublinear_gain=sg, score_weights=sw_fn), grid, res, origin)
            else:
                fn = viewpoints if planner is self.visibility else planner.goals
                out = fn(grid, res, origin, robot, attempted)
            out = self._off_raised(_post_filter_goals(out))
            end_filter = self._active_end_filter()
            if end_filter is not None and sw_fn is None and len(out):
                out = end_filter.filter_soft(out, grid, res, origin, getattr(self, "map_version", None))
            if self.tiers:
                out = self.tiers.safe_hops(self, robot, out)
            if self.face_coverage:
                return self._rank_faces(out, (grid, res, origin), robot)
            if use_tsp_cov and len(out) >= 2:
                try:
                    yaw = self._pose()[2]
                    cands = [dict(xy=xy, kind='coverage') for xy in out]
                    ordered, stats = _measured_with_heartbeat(self, "tsp_planning", lambda: plan_tsp_order(
                        grid, res, origin, robot, yaw, cands,
                        v_max=self.travel_speed, w_max=self.max_w, min_sep=1.2, max_k=10))
                    if ordered:
                        self.event("tsp_plan", phase="coverage", chosen_kind="coverage", **stats)
                        return [c["xy"] for c in ordered]
                except TransformException:
                    pass
            return out

        v13.coverage_goals = lambda *a, **k: coverage_goals(*a, **k)
        self.visibility.goals = lambda *a, **k: viewpoint_goals(*a, **k)

    def _idle_coverage_retry(self, points, grid, res, origin, robot):
        """Only the outer ring of an old, non-contact failure, for this final list only."""
        from collections import Counter
        now = self.now()
        if (self.started is None or self.finished or self.last_nav is None or self.idle_escapes
                or getattr(self, "_idle_coverage_used", False) or not now < self.started + self.limit
                or not 4. <= now - self.last_nav < self.idle_sec or len(self.trail.points) < 5
                or self.raised is None or self.bumps or self._bumper_pressed(now)
                or self._unlocated_bump is not None or self._bumper_cancel_hold
                or type(self.guard_radial) not in (float, int) or not .35 <= self.guard_radial < math.inf
                or self._collision is None or not 0 <= now - self._collision.stamp <= 1.):
            return []
        try:
            pose = self._pose()
        except TransformException:
            return []
        if not self._idle_evidence_live(pose, now) or not (math.dist(robot[:2], pose[:2]) <= .10):
            return []
        # Protect the entire segment from both TF samples. Only the outer
        # ring of an old, non-repeated failure is eligible for a retry.
        starts = [np.asarray(robot[:2], float)]
        if not np.array_equal(starts[0], pose[:2]):
            starts.append(np.asarray(pose[:2], float))
        disks = [(x, y, .65) for x, y, count in self.blocked.failed_regions if count >= 2]
        if self.bumper_escape:
            disks.extend((x, y, r) for (x, y), r in self.bumper_escape.hits.items())
        occurrences = Counter(z[:2] for z in self.blocked.zones)
        soft = {}
        for z in self.blocked.zones:
            x, y, reason, radius = z
            t = self.blocked.zone_times.get(z)
            if (reason in ("timeout", "no_progress") and t is not None and 15. <= now - t < math.inf
                    and occurrences[z[:2]] == 1):
                soft[z[:2]] = t
                radius = min(radius, .65)
            disks.append((x, y, radius))
        if not soft:
            return []
        active = [b for b in self._temp_goal_blocks if b[2] > now]
        for x, y, until, radius in active:
            t = soft.get((x, y))
            if (t is not None and radius == self.failed_goal_cooldown_radius_m
                    and abs(until - t - self.failed_goal_cooldown_s) <= .1):
                radius = min(radius, .65)
            disks.append((x, y, radius))

        def clear_segment(start, end):
            if not self.blocked.approach_mask([end], start)[0]:
                return False
            delta = end - start
            length2 = delta @ delta
            for x, y, radius in disks:
                offset = np.asarray((x, y)) - start
                dot = offset @ delta
                if offset @ offset < radius * radius:
                    # Already inside: distance must never decrease and the goal must exit.
                    if dot > 0 or math.dist(end, (x, y)) < radius:
                        return False
                else:
                    t = max(0., min(1., dot / length2)) if length2 else 0.
                    nearest = offset - t * delta
                    if nearest @ nearest < radius * radius:
                        return False
            return True

        if getattr(self, "_region_guard", None):
            # Only the one comparison may reopen a reserved region, not this outer-ring retry.
            points = self._region_guard.ordinary(points)
        for xy in points:
            if not self._allowed(xy)[0] or not (self.blocked.blocks(xy)
                    or any(math.dist(xy, b[:2]) < b[3] for b in active)):
                continue
            clear = [clear_segment(start, xy) for start in starts]
            if not all(clear):
                if any(clear):
                    # Conflicting poses invalidate this retry list. Let the next tick replan.
                    return []
                continue
            # Check both corridors in one map lookup, including tier 2.
            scene = self.raised.augment(grid, res, origin, key=self.map_version)
            chords = np.vstack([np.linspace(start, xy, 1 + math.ceil(math.dist(start, xy) / (.5 * res)))
                                for start in starts])
            if self._goal_mask(chords, np.where(scene < 0, 100, scene), res, origin,
                               max(.34, self.scan_clearance), max(.34, self.virtual_clearance)).all():
                self._idle_coverage_used = True
                self.event("idle_coverage_candidate", x=float(xy[0]), y=float(xy[1]))
                return [xy]
        return []

    def _prefilter_active(self):
        if self.goal_prefilter == "all":
            return True
        return self.goal_prefilter == "restricted" and self._restricting()

    def _eligible_first(self, plan, grid, res, origin):
        # Reserve before the nearest-five cut, including the relaxed clearance pass.
        if getattr(self, "_region_guard", None):
            plan = self._region_guard.before_limit(plan)
        if not self._prefilter_active():
            return plan(None)
        out = plan(self._goal_mask_fn(grid, res, origin, self.scan_clearance, self.virtual_clearance))
        if not len(out) and (self.scan_clearance > 0 or self.virtual_clearance > 0):
            out = plan(self._goal_mask_fn(grid, res, origin, 0.0, 0.0))
            if len(out):
                self.clearance_relaxed += 1
        return out

    def _view_eligible(self, grid, res, origin):
        if getattr(self, "_region_guard", None):
            native = self._goal_mask_fn(grid, res, origin, self.scan_clearance, self.virtual_clearance)
            return self._region_guard.ordinary_mask(native if self._prefilter_active() else None)
        if not self._prefilter_active():
            return None
        return self._goal_mask_fn(grid, res, origin, self.scan_clearance, self.virtual_clearance)

    def _goal_mask_fn(self, grid, res, origin, clearance, virtual_clearance=0.0):
        return lambda pts: self._goal_mask(pts, grid, res, origin, clearance, virtual_clearance)

    def _goal_mask(self, points, grid, res, origin, clearance=0.0, virtual_clearance=0.0, soft=False):
        """Vectorised goal eligibility: zone/room and obstacle clearance (`clearance` from mapped
        obstacles, `virtual_clearance` from virtual obstacle points); with `soft` also blocked
        zones and raised objects (the post-filters, for the scan reposition spot)."""
        pts = np.atleast_2d(np.asarray(points, float))[:, :2]
        ok = np.ones(len(pts), bool)
        if not len(pts):
            return ok
        if self._restricting():
            ok &= self._allowed(pts)
        if soft:
            for x, y, _, r in self.blocked.zones:
                ok &= np.hypot(pts[:, 0] - x, pts[:, 1] - y) >= r
            if self.raised is not None and self.raised.cells:
                ok &= ~self._raised_near_mask(pts, 0.25)
        if clearance > 0 or virtual_clearance > 0:
            d_map, d_virt = self._clearance_parts(pts, grid, res, origin)
            if clearance > 0:
                ok &= d_map >= clearance
            if virtual_clearance > 0:
                ok &= d_virt >= virtual_clearance
        return ok

    def _raised_near_mask(self, pts, radius):
        """Same test as RaisedLayer.near (disk of raised cells), for many points at once."""
        c = self.raised.cell
        k = int(math.ceil(radius / c))
        key = (self.raised.version, radius)
        if self._raised_cache is None or self._raised_cache[0] != key:
            cells = np.array(sorted(self.raised.cells), int)
            lo = cells.min(0) - k
            img = np.zeros(tuple(cells.max(0) + k - lo + 1), np.uint8)
            img[cells[:, 0] - lo[0], cells[:, 1] - lo[1]] = 1
            r2 = (radius / c) ** 2
            disk = np.array([[1 if i * i + j * j <= r2 else 0 for j in range(-k, k + 1)]
                             for i in range(-k, k + 1)], np.uint8)
            self._raised_cache = (key, cv2.dilate(img, disk) > 0, lo)
        _, img, lo = self._raised_cache
        idx = np.floor(pts / c).astype(int) - lo
        inside = (idx[:, 0] >= 0) & (idx[:, 0] < img.shape[0]) & (idx[:, 1] >= 0) & (idx[:, 1] < img.shape[1])
        out = np.zeros(len(pts), bool)
        out[inside] = img[idx[inside, 0], idx[inside, 1]]
        return out

    def _raised_near_metric(self, pts, radius_m):
        """Exact continuous metric test: True where `pts` (N,2) is <= `radius_m` from any raised cell rectangle."""
        raised = getattr(self, "raised", None)
        arr = np.atleast_2d(np.asarray(pts, dtype=np.float64))[:, :2]
        if raised is None or not getattr(raised, "cells", None) or not len(arr):
            return np.zeros(len(arr), dtype=bool)
        c = float(raised.cell)
        key = (getattr(raised, "version", 0), len(raised.cells), c)
        cache = getattr(self, "_raised_rect_cache", None)
        if cache is None or cache[0] != key:
            cells = np.asarray(list(raised.cells), dtype=np.float64).reshape(-1, 2)
            lo = cells * c
            hi = lo + c
            self._raised_rect_cache = (key, lo, hi)
        _, lo, hi = self._raised_rect_cache
        r2 = float(radius_m) ** 2
        out = np.zeros(len(arr), dtype=bool)
        for s in range(0, len(arr), 128):
            sub = arr[s:s + 128]
            dx = np.maximum(0.0, np.maximum(lo[None, :, 0] - sub[:, 0:1], sub[:, 0:1] - hi[None, :, 0]))
            dy = np.maximum(0.0, np.maximum(lo[None, :, 1] - sub[:, 1:2], sub[:, 1:2] - hi[None, :, 1]))
            out[s:s + 128] = np.any(dx * dx + dy * dy <= r2 + 1e-12, axis=1)
        return out

    def _virtual_xy(self):
        pts = [p[:2] for seg in self.bumps for p in seg] + [p[:2] for p in self.room_ring_pts]
        if self.bump_walls is not None:
            pts += [p[:2] for p in self.bump_walls.points()]
        return np.asarray(pts, float).reshape(-1, 2)

    def _clearance_parts(self, pts, grid, res, origin):
        """(distance to the nearest occupied map cell, to the nearest virtual obstacle point), m."""
        virt = self._virtual_xy()
        occ = np.asarray(grid) >= 65
        # Key includes exact occupied-cell signature so base LiDAR grid and raised-augmented
        # grids NEVER alias each other in `_clear_cache`.
        occ_sig = (int(np.count_nonzero(occ)), hash(occ.tobytes()))
        key = (self.map_version, grid.shape, len(virt), occ_sig)
        if self._clear_cache is None or self._clear_cache[0] != key:
            d_map = cv2.distanceTransform((~occ).astype(np.uint8), cv2.DIST_L2, 5) * res
            vocc = np.zeros(occ.shape, bool)
            if len(virt):
                r, c = _cells(virt, res, origin)
                inside = (r >= 0) & (r < occ.shape[0]) & (c >= 0) & (c < occ.shape[1])
                vocc[r[inside], c[inside]] = True
            d_virt = (cv2.distanceTransform((~vocc).astype(np.uint8), cv2.DIST_L2, 5) * res if vocc.any()
                      else np.full(occ.shape, np.inf, np.float32))
            self._clear_cache = (key, d_map, d_virt)
        _, d_map, d_virt = self._clear_cache
        r, c = _cells(pts, res, origin)
        a = np.zeros(len(r))
        b = np.full(len(r), np.inf) if (d_virt.size and np.isinf(d_virt.flat[0])) else np.zeros(len(r))
        inside = (r >= 0) & (r < d_map.shape[0]) & (c >= 0) & (c < d_map.shape[1])
        a[inside], b[inside] = d_map[r[inside], c[inside]], d_virt[r[inside], c[inside]]
        return a, b

    def _clearance_at(self, pts, grid, res, origin):
        """Distance (m) to the nearest mapped or virtual obstacle."""
        a, b = self._clearance_parts(pts, grid, res, origin)
        return np.minimum(a, b)

    def _reposition_spot(self, here, grid, res, origin, lo=0.3, hi=1.2):
        """Clearest eligible reachable spot 0.3-1.2 m (path) away: (xy, clearance_m) or None."""
        reachable = safe_grid(grid, res, here, origin)
        path = geodesic_field(reachable, res, origin, here)
        cells = np.argwhere(reachable & np.isfinite(path))
        if not len(cells):
            return None
        pts = cells_to_world(cells[:, 0], cells[:, 1], res, origin)
        d = path[cells[:, 0], cells[:, 1]]
        ok = (d >= lo) & (d <= hi)
        if not ok.any():
            return None
        pts, d = pts[ok], d[ok]
        mask = self._goal_mask(pts, grid, res, origin, max(self.scan_clearance, 0.32),
                               max(self.virtual_clearance, 0.32), soft=True)
        if not mask.any():
            return None
        pts, d = pts[mask], d[mask]
        if self.reposition_turn_radius:
            from mac_view_goal import turn_space

            msg = self.local_costmap
            if msg is None:
                self.event('reposition_costmap_unavailable', reason='missing')
                return None
            stamp = msg.header.stamp
            if not 0 <= self.now() - (stamp.sec + stamp.nanosec * 1e-9) <= 1.5:
                self.event('reposition_costmap_unavailable', reason='stale')
                return None
            try:
                checks = turn_space(msg, pts, self.reposition_turn_radius, self.tf)
                clear = np.fromiter((check is None for check in checks), dtype=bool, count=len(pts))
            except (ValueError, TransformException) as exc:
                self.event('reposition_costmap_unavailable', reason=str(exc))
                return None
            if not clear.any():
                return None
            pts, d = pts[clear], d[clear]
        clr = self._clearance_at(pts, grid, res, origin)
        i = int(np.argmax(np.minimum(clr, 0.8) - 0.3 * d))
        return np.asarray(pts[i], float), float(clr[i])

    def _scan_reposition(self):
        """A scan (Nav2 Spin) aborted: drive to a nearby spot with clearance; v13 scans on arrival."""
        try:
            pose = self._pose()
        except TransformException:
            return False
        here = np.array(pose[:2], float)
        if self.map_msg is None or any(np.linalg.norm(here - p) < 0.4 for p in self.repos_from):
            return False
        grid, res, origin = self.grid_info()
        spot = self._reposition_spot(here, grid, res, origin)
        if spot is None:
            self.event("scan_reposition_none", x=float(here[0]), y=float(here[1]))
            return False
        xy, clr = spot
        self.repos_from.append(here)
        self.scan_repositions += 1
        # The next scan chooses its heading from the arrival pose.
        position_only = getattr(self, "visits", None) is not None and bool(self.transit_tree)
        self.event("scan_reposition", n=self.scan_repositions, position_only=position_only, x=float(xy[0]), y=float(xy[1]),
                   from_x=float(here[0]), from_y=float(here[1]), clearance_m=round(clr, 2),
                   here_clearance_m=round(float(self._clearance_at(here[None], grid, res, origin)[0]), 2))
        self.visited.append(np.asarray(xy, float))
        self.navigate(xy, pose[2], "coverage", near_terminal=False, position_only=position_only)
        return True

    def _reset_scan_abort_if_far(self, pose_xy):
        abort_pose = getattr(self, "_scan_abort_pose", None)
        if abort_pose is not None and pose_xy is not None and math.dist(pose_xy[:2], abort_pose) > 0.60:
            self._scan_abort_count = 0
            self._scan_abort_pose = None

    def _mark_scan_abort_unrecoverable(self, here):
        """Retire an unrecoverable scan-abort pose so coverage/viewpoints stop re-picking it."""
        pt = np.asarray(here, dtype=float)[:2].copy()
        if hasattr(self, "observed") and isinstance(self.observed, list):
            self.observed.append(pt.copy())
        if hasattr(self, "visited"):
            self.visited.append(pt.copy())
        self._add_temp_goal_block(pt, self.now(), radius_m=0.80, ttl_s=45.0)
        count = int(getattr(self, "_scan_abort_count", 0))
        if count >= 2 and getattr(self, "blocked", None) is not None:
            zones = getattr(self.blocked, "zones", None)
            if isinstance(zones, list):
                if not any(math.hypot(float(pt[0]) - zx, float(pt[1]) - zy) < 0.2 and zr >= 0.80
                           for zx, zy, _, zr in zones):
                    zones.append((float(pt[0]), float(pt[1]), "scan_abort", 0.80))
            else:
                self.blocked.add(pt, "scan_abort", "scan")
            pub = getattr(self, "_publish_blocked", None)
            if callable(pub):
                pub()
        self.need_scan = False
        self.sweep_queue.clear()
        self.step_left = 0.0
        self._arrival_scan_kind = None
        self._maybe_finish_gv_scan()
        self.event("scan_abort_blacklisted", x=float(pt[0]), y=float(pt[1]), count=count)

    def _off_raised(self, points, key=lambda p: p, heartbeat=None):
        """Drop camera viewpoints on or next to a raised object (e.g. under a desk)."""
        if self.raised is None:
            return points
        keep = []
        for idx, p in enumerate(points):
            if heartbeat is not None and idx > 0 and idx % 32 == 0:
                heartbeat()
            if not self.raised.near(key(p), 0.25):
                keep.append(p)
        self.raised_skipped_views += len(points) - len(keep)
        return keep

    # --- room restriction from the 11-06 map ----------------------------------
    def _on_prior_room(self, msg):
        try:
            data = json.loads(msg.data)
        except (TypeError, ValueError):
            return
        reg = data.get("transform") if data.get("locked") else None
        if reg is not None and self.room is None and self.prior_dir:
            self.room = PriorRoom(self.prior_dir, inner_margin=self.room_margin, scope=self.room_scope)
        if reg is not None and self.room_reg is None and self.started is not None:
            self.event("prior_room_locked", inlier=round(reg["inlier"], 3), yaw_deg=round(reg["yaw_deg"], 1),
                       t=[round(v, 2) for v in reg["t"]])
        self.room_reg = reg
        rings = data.get("boundary") or []
        self.route_rings = [np.asarray(r, np.float32) for r in rings if len(r) >= 3] if reg else []
        if reg is not None and data.get("walls") is not None and data.get("scope") == self.room_scope:
            self.room_ring_pts = [tuple(p) for p in data["walls"]]
        elif reg is not None and rings:
            pts = []
            for ring in rings:
                ring = np.asarray(ring, float)
                for a, b in zip(ring, np.roll(ring, -1, axis=0)):
                    n = max(1, int(np.linalg.norm(b - a) / 0.05))
                    pts += [a + (b - a) * k / n for k in range(n)]
            self.room_ring_pts = pts

    def _zone_waiting(self):
        """scope zone with the prior enabled but not yet locked: every goal is held back."""
        return self.room_scope == "zone" and bool(self.prior_dir) and self.room_reg is None

    def _restricting(self):
        escape = getattr(self, 'bumper_escape', None)
        return (bool(escape and escape.hits) or self.room_reg is not None or self._zone_waiting()
                or bool(self.bump_walls and self.bump_walls.walls)
                or (self.fast_escape and bool(self.blocked.contacts or self.blocked.failed_regions)))

    def _allowed(self, points):
        pts = np.atleast_2d(np.asarray(points, float))
        ok = np.ones(len(pts), bool)
        escape = getattr(self, 'bumper_escape', None)
        if escape and escape.hits:
            ok &= escape.allowed(pts)
        if self.fast_escape and (self.blocked.contacts or self.blocked.failed_regions):
            start = self.trail.points[-1] if self.trail.points else None
            ok &= self.blocked.approach_mask(pts, start)
        if self._zone_waiting():
            if not self._zone_wait_logged and self.started is not None:
                self._zone_wait_logged = True
                self.event("zone_waiting_for_lock", prelock_radius_m=self.zone_prelock)
            return ok & (np.hypot(pts[:, 0], pts[:, 1]) <= self.zone_prelock)    # map origin = start pose
        if self.room is not None and self.room_reg is not None:
            ok &= self.room.allowed(pts, self.room_reg)
        if self.bump_walls and self.bump_walls.walls:
            ok &= ~self.bump_walls.beyond(pts)
        return ok

    def _in_room(self, points):
        if not len(points) or not self._restricting():
            return points
        keep = self._allowed(np.asarray([p[:2] for p in points]))
        self.room_rejected += int((~keep).sum())
        return [p for p, k in zip(points, keep) if k]

    # --- nearby camera viewpoints before the next frontier -------------------
    def _prefer_interior(self, candidates, key=lambda item: item):
        rings = getattr(self, "route_rings", ())
        if not rings or len(candidates) < 2:
            return candidates
        # Within the three highest-ranked goals, prefer a candidate farther
        # inside when its gain in wall clearance exceeds 0.5 m per rank.
        def priority(i):
            x, y = key(candidates[i])[:2]
            distance = max(cv2.pointPolygonTest(r, (float(x), float(y)), True) for r in rings)
            return min(2.0, max(0.0, distance)) - 0.5 * i
        best = max(range(min(3, len(candidates))), key=priority)
        return [candidates[best]] + [v for i, v in enumerate(candidates) if i != best]

    def _end_filter_weights_fn(self, grid, res, origin):
        ew = float(getattr(self, "end_strip_soft_weight", 0.0))
        if ew <= 0.0 or ew >= 1.0:
            return None
        ef = self._active_end_filter() if callable(getattr(self, "_active_end_filter", None)) else getattr(self, "end_filter", None)
        if ef is None or not hasattr(ef, "weights"):
            return None
        mv = getattr(self, "map_version", None)
        return lambda pts: ef.weights(pts, grid, res, origin, mv, end_weight=ew)

    def _is_tail_search(self, elapsed):
        if not getattr(self, "tail_search_mode", False) or getattr(self, "started", None) is None:
            return False
        tracks = getattr(self, "tracks", None) or {}
        confirmed = sum(1 for t in tracks.values() if isinstance(t, dict) and t.get("confirmed"))
        missing = int(getattr(self, "target_count", 3)) - confirmed
        if missing <= 0:
            return False
        if missing == 1 and elapsed >= float(getattr(self, "tail_search_min_elapsed_s", 45.0)):
            return True
        fallback_s = float(getattr(self, "tail_search_fallback_elapsed_s", 150.0))
        return fallback_s > 0.0 and elapsed >= fallback_s

    def _frontier_then_local(self, grid, res, origin, robot, visited=(), *, goal_clearance=None, quantization_pad=None):
        self.local_choice = self.pull_choice = self.global_choice = self.furniture_choice = None
        self.compact_lookback_choice = None
        if self.surface_route is not None:
            self.surface_route.choice = None
        self.perimeter_choice = None
        pull = self._marker_pull(grid, res, origin, robot)
        if pull is None and self.perimeter is not None and self.perimeter.active:
            self.perimeter_choice = self.measured(
                "perimeter_planning", lambda: self._perimeter_plan(grid, res, origin, robot))
            if self.perimeter_choice is not None:
                return [np.asarray(self.perimeter_choice.xy)]
        temp_zones = self._active_temp_zones(self.now()) if callable(getattr(self, "_active_temp_zones", None)) else []
        sw_fn = self._end_filter_weights_fn(grid, res, origin) if callable(getattr(self, "_end_filter_weights_fn", None)) else None
        filter_cleared_fn = getattr(self, "_filter_cleared_frontiers", None)
        wrap_cleared_fn = getattr(self, "_cleared_frontier_allowed_fn", None)

        def _wrap_cleared(base_fn):
            if callable(wrap_cleared_fn):
                return wrap_cleared_fn(base_fn, grid, res, origin, robot)
            return base_fn

        fgo_kw = dict(
            allowed=self._allowed if self._restricting() else None,
            memory=getattr(self, "visits", None),
            split_span=getattr(self, "frontier_split_span", 0.0),
            min_frontier_cells=getattr(self, "min_frontier_cells", 3),
        )
        fg_clr = float(goal_clearance if goal_clearance is not None else getattr(self, "frontier_goal_clearance", 0.0) or 0.0)
        q_pad = bool(quantization_pad if quantization_pad is not None else getattr(self, "goal_clearance_quantization_pad", False))
        if sw_fn is not None:
            fgo_kw["score_weights"] = sw_fn
        use_mask_clr = (
            bool(getattr(self, "frontier_goal_mask_clearance", False))
            and hasattr(self, "_goal_mask_fn")
            and (float(getattr(self, "scan_clearance", 0.0) or 0.0) > 0.0
                 or float(getattr(self, "virtual_clearance", 0.0) or 0.0) > 0.0)
        )
        if use_mask_clr:
            floor_clr = max(0.34, fg_clr)
            tp_grid = (
                self.raised.augment(grid, res, origin, key=self.map_version)
                if (getattr(self, "raised", None) is not None and getattr(self.raised, "cells", None))
                else grid
            )
            tp_base_allowed = (
                self._goal_mask_fn(grid, res, origin, 0.0, self.virtual_clearance)
                if float(getattr(self, "virtual_clearance", 0.0) or 0.0) > 0.0
                else (self._allowed if self._restricting() else None)
            )
            # Pass 1 (global strict priority): >= scan_clearance (0.41 m) & virtual_clearance (0.44 m).
            # Narrow through-passage frontiers never compete with or outrank strict frontiers.
            primary_kw = dict(fgo_kw)
            primary_kw["allowed"] = _wrap_cleared(
                self._goal_mask_fn(grid, res, origin, self.scan_clearance, self.virtual_clearance)
            )
            primary_kw["goal_clearance"] = floor_clr
            primary_kw["quantization_pad"] = True
            primary_kw["allow_fallback"] = False
            points = frontier_goals_outside(self.blocked.zones + temp_zones, grid, res, origin, robot, visited, **primary_kw)
            if callable(filter_cleared_fn):
                points = filter_cleared_fn(points, grid, res, origin, robot)
            if not points:
                # Pass 2: quantized floor (>= 0.34 m + 0.5*res = 0.365 m), preserving virtual_clearance.
                floor_kw = dict(fgo_kw)
                floor_base = (
                    self._goal_mask_fn(grid, res, origin, 0.0, self.virtual_clearance)
                    if float(getattr(self, "virtual_clearance", 0.0) or 0.0) > 0.0
                    else fgo_kw["allowed"]
                )
                floor_kw["allowed"] = _wrap_cleared(floor_base)
                floor_kw["goal_clearance"] = floor_clr
                floor_kw["quantization_pad"] = True
                floor_kw["allow_fallback"] = False
                points = frontier_goals_outside(self.blocked.zones + temp_zones, grid, res, origin, robot, visited, **floor_kw)
                if callable(filter_cleared_fn):
                    points = filter_cleared_fn(points, grid, res, origin, robot)
                if points:
                    self.clearance_relaxed = getattr(self, "clearance_relaxed", 0) + 1
            if not points:
                # Pass 3 (only when no strict or floor frontier exists anywhere):
                # When frontier_through_passage_allow is enabled, require continuous cell-edge
                # clearance >= frontier_through_passage_min_clearance (0.31 m) + full swept
                # robot-width through_passage_mask + raised-barrier reachability + centerline.
                if bool(getattr(self, "frontier_through_passage_allow", False)):
                    tp_kw = dict(fgo_kw)
                    tp_kw["through_passage_clearance"] = max(
                        0.30, float(getattr(self, "frontier_through_passage_min_clearance", 0.31) or 0.31))
                    tp_kw["through_passage_min_unknown_cells"] = max(
                        1, int(getattr(self, "frontier_through_passage_min_unknown_cells", 24) or 24))
                    tp_kw["through_passage_allowed"] = _wrap_cleared(tp_base_allowed)
                    tp_kw["through_passage_grid"] = tp_grid
                    tp_kw["through_passage_only"] = True
                    points = frontier_goals_outside(self.blocked.zones + temp_zones, grid, res, origin, robot, visited, **tp_kw)
                else:
                    def _doorway_allowed(pts, _base=tp_base_allowed, _g=tp_grid):
                        ok = doorway_passage_mask(pts, _g, res, origin)
                        if _base is not None and np.any(ok):
                            ok[ok] = _base(pts[ok])
                        return ok
                    door_kw = dict(fgo_kw)
                    door_kw["allowed"] = _wrap_cleared(_doorway_allowed)
                    points = frontier_goals_outside(self.blocked.zones + temp_zones, grid, res, origin, robot, visited, **door_kw)
                if callable(filter_cleared_fn):
                    points = filter_cleared_fn(points, grid, res, origin, robot)
                if points:
                    self.clearance_relaxed = getattr(self, "clearance_relaxed", 0) + 1
        else:
            fgo_kw["allowed"] = _wrap_cleared(fgo_kw["allowed"])
            if fg_clr > 0.0:
                fgo_kw["goal_clearance"] = fg_clr
            if q_pad:
                fgo_kw["quantization_pad"] = True
            points = frontier_goals_outside(self.blocked.zones + temp_zones, grid, res, origin, robot, visited, **fgo_kw)
            if callable(filter_cleared_fn):
                points = filter_cleared_fn(points, grid, res, origin, robot)
        end_filter = self._active_end_filter() if callable(getattr(self, "_active_end_filter", None)) else getattr(self, "end_filter", None)
        if end_filter is not None and sw_fn is None and points:
            points = end_filter.filter_soft(points, grid, res, origin, getattr(self, "map_version", None))
        points = self._prefer_interior(points)
        if getattr(self, "toohigh_near_only", False) and pull is not None:
            proposal = getattr(self, "_l1_proposal", None)
            if proposal is not None and pull[1] is proposal[0]:
                if not self._l1_idle() or not self._l1_live(proposal[1]):
                    pull = None
                else:
                    # v13's append can evict the oldest visit before navigate runs.
                    limit = getattr(visited, "maxlen", None)
                    self._l1_eviction = None
                    if limit is not None and len(visited) > 0 and len(visited) >= limit:
                        self._l1_eviction = (proposal, visited, visited[0])
        if pull is not None:
            self.pull_choice = pull
            return [pull[1]] + list(points)
        if getattr(self, "_region_guard", None) and self.perimeter is not None and self.perimeter.active:
            return self._region_guard.ordinary(points)
        if self.perimeter is not None and self.perimeter.active:
            return points  # use the fallback leg to reveal more LiDAR boundary
        nflb_trig_fn = getattr(self, "_nflb_should_trigger", None)
        if bool(getattr(self, "nflb_enabled", False)) and callable(nflb_trig_fn) and nflb_trig_fn(bool(points)):
            nflb_pose = None
            if bool(getattr(self, "nflb_precompute_next_enabled", False)):
                consume_fn = getattr(self, "_consume_nflb_precomputed", None)
                if callable(consume_fn):
                    try:
                        nflb_pose = consume_fn(robot, self.now(), grid=grid, res=res, origin=origin)
                    except TypeError:
                        nflb_pose = consume_fn(robot, self.now())
            if getattr(self, "_k3", None) and nflb_pose is not None:
                # C5 validates the cached head only. Do not reuse stale alternative costs
                # or discard the accepted head to force a second plan.
                self._k3.probe = None
            if nflb_pose is None:
                nflb_pose = self._nflb_pick_pose(grid, res, origin, robot)
            tiny_skips = 0
            while (nflb_pose is not None and tiny_skips < 3
                   and not (getattr(self, "nflb_turn_cost_and_skip_guard", False)
                            and getattr(self, "_nflb_keep_tiny", None) is nflb_pose)
                   and self._nflb_skip_tiny_hop(nflb_pose, robot)):
                if getattr(self, "nflb_turn_cost_and_skip_guard", False):
                    from nflb_yaw_guard import remember_skip
                    remember_skip(self, nflb_pose)
                tiny_skips += 1
                nflb_pose = self._nflb_pick_pose(grid, res, origin, robot)
            if nflb_pose is not None:
                if getattr(self, "_k3", None):
                    nflb_pose = self._k3.choose(self, nflb_pose, robot)
                self._nflb_choice = nflb_pose
                return [np.asarray(nflb_pose.xy)] + list(points)
        gv_guard_fn = getattr(self, "_gv_consecutive_guard_active", None)
        gv_guard_force_frontier = bool(gv_guard_fn(bool(points))) if callable(gv_guard_fn) else False
        if (not gv_guard_force_frontier
                and getattr(self, "compact_lookback_enabled", False)
                and not getattr(self, "_compact_lookback_nav_checked", True)
                and self._compact_lookback_active(for_turn=False)):
            self._compact_lookback_nav_checked = True
            clb = self._compact_lookback_nav(grid, res, origin, robot)
            if clb is not None:
                self.compact_lookback_choice = clb
                return [np.asarray(clb.xy)] + list(points)
        if self.batch is not None and self.batch.resume is not None:
            dest,self.batch.resume = self.batch.resume,None
            if (not self.batch.marker(self,self.now()) and self._goal_mask([dest],grid,res,origin,max(.32,self.scan_clearance),max(.32,self.virtual_clearance),soft=True)[0]):
                scene=self.raised.augment(grid,res,origin,key=self.map_version)
                if furniture_route_costs(scene,res,origin,robot,dest,max(.32,self.scan_clearance)) is not None:
                    return [np.asarray(dest)] + list(points)
        if self.surface_route is not None and self.started is not None:
            now = self.now()
            remaining = self.limit - (now - self.started)
            missing = self.target_count - sum(t["confirmed"] for t in self.tracks.values())
            if self.surface_route.due(now, remaining, missing, bool(len(points))):
                try:
                    yaw = self._pose()[2]
                except TransformException:
                    self.event("surface_route_skipped", reason="no_pose_tf")
                else:
                    views = _measured_with_heartbeat(self, "surface_route_planning", lambda: self.surface_route.rank(
                        self, grid, res, origin, robot, yaw, remaining))
                    tier_filter = getattr(self.surface_route, "filter_tiers", None)
                    if not self.tiers:
                        allowed = views
                    elif tier_filter is not None:
                        allowed = tier_filter(self, robot, views)
                    else:
                        allowed = self.tiers.safe_hops(self, robot, views, key=lambda v: v.xy)
                    if getattr(self, 'corner_route', None) is not None:
                        self.corner_route.record_selection(views,allowed,res,origin)
                    skip_late_fn = getattr(self, "_surface_route_late_skip", None)
                    if allowed and callable(skip_late_fn) and bool(getattr(self, "surface_route_skip_late_zero_match", False)):
                        kept_late = [v for v in allowed if not skip_late_fn(v, now)]
                        if not kept_late:
                            self.event("surface_route_skipped", reason="late_zero_match", dropped=len(allowed))
                        allowed = kept_late
                    self.event("surface_route_plan", **self.surface_route.stats, shortlist=len(views),
                               accepted=[(v.target, v.band) for v in allowed],
                               tier_rejected=[v.target for v in views if v not in allowed])
                    if allowed:
                        self.surface_route.choice = allowed[0]
                        return [np.asarray(allowed[0].xy)]
        normal = self._frontier_views(grid, res, origin, robot, visited, points)
        if not gv_guard_force_frontier and self.furniture_ends is not None:
            self.furniture_choice = self._furniture_look(
                grid, res, origin, robot, normal[0] if len(normal) else None, len(points))
            if self.furniture_choice is not None:
                return [np.asarray(self.furniture_choice.xy)] + list(normal)
        return self._rank_faces(normal, (grid,res,origin), robot) if self.face_coverage else normal

    def _emit_facecov_stats(self):
        if self.finished or self.started is None: return
        self.event('facecov_stats', **self._fc_stats, seen_faces=len(self._faces.seen),
                   surface_candidates=getattr(self,'_glance_stats',{}).get('surface_candidates',0),
                   glance_spent_s=round(self._glance_spent,3))

    def _rank_faces(self, points, grid, robot):
        self._fc_stats['ranks'] += 1
        self._fc_stats['input_poses'] += len(points)
        self._face_choices.clear()
        self._faces.update(self,grid)
        choice = self._faces.rank(self._off_raised(list(points)),np.asarray(robot))
        if choice is None:
            self._fc_stats['fallbacks'] += 1
            return points
        self._fc_stats['surface_choices'] += 1
        _,xy,yaw,count,patch = choice
        self._face_choices[tuple(xy)] = yaw,count,patch
        return [xy] + [p for p in points if not np.array_equal(p,xy)]

    def _start_perimeter(self):
        if self.perimeter is not None and self.started is not None:
            self.perimeter.start(self.started, **self.exploration)

    def _perimeter_plan(self, grid, res, origin, robot):
        phase = self.perimeter
        try:
            yaw = self._pose()[2]
        except TransformException:
            return None
        band = boundary_search.standoff_band(self.size_min, self.size_max, self.camera_k,
                                             self.camera_height_px)
        now = self.now()
        if band[0] >= band[1]:
            self._end_perimeter(now, "no_decode_band")
            return None
        if phase.lap == 0:
            phase.begin_lap(now, standoff_band_m=band)
        features = self.raised.augment(grid, res, origin, key=self.map_version) if self.raised is not None else grid
        boundary = boundary_search.Boundary(grid, res, origin, robot, features)
        # Strike-exhausted surfaces are excluded from frontier novelty, but do
        # not count as observed for the perimeter coverage handover.
        unseen = phase.update_coverage(boundary, self.observed_novel_mask)
        missing = self.target_count - sum(t["confirmed"] for t in self.tracks.values())
        outcome = phase.lap_outcome(missing)
        if outcome is not None:
            phase.end_lap(now, outcome)
            if phase.lap == 1 and phase.second_loop:
                phase.begin_lap(now, standoff_band_m=band)
            else:
                self._end_perimeter(now, outcome)
                return None
        virtual = max(.32, self.virtual_clearance)
        costs = perimeter_route_costs(
            grid, res, origin, robot,
            route_allowed=lambda pts: self._goal_mask(pts, grid, res, origin, virtual_clearance=virtual),
            goal_allowed=lambda pts: self._goal_mask(pts, grid, res, origin,
                                                     max(.32, self.scan_clearance), virtual, soft=True))
        goal = phase.propose(boundary, robot, yaw, band, unseen, costs)
        if goal is not None:
            phase.empty_plans = 0
            return goal
        # One regular exploration goal can expose the next wall after a short
        # initial look, an occlusion, or a marker detour.
        reason = "no_inner_route" if phase.lap == 2 else "no_route"
        if unseen is None:
            reason = "no_boundary"
        phase.empty_plans += 1
        if phase.empty_plans >= 2:
            self._end_perimeter(now, reason)
        else:
            self.event("perimeter_fallback", lap=phase.lap, reason=reason,
                       elapsed_sec=round(now - phase.started, 3))
        return None

    def _end_perimeter(self, now, reason):
        self._end_perimeter_dwell(now, reason)
        self.perimeter.finish(now, reason)
        self.perimeter_initial = False
        self.perimeter_choice = None

    def _end_perimeter_dwell(self, now, reason):
        if self.perimeter_dwell is None:
            return
        look, since, until = self.perimeter_dwell
        self.perimeter_dwell = None
        if reason == "complete":
            self.perimeter.looked.append(look.feature_xy)
        if self.observe_until == until:
            self.observe_until = now
        self.event("perimeter_dwell", lap=self.perimeter.lap, feature=look.feature, reason=reason,
                   elapsed_sec=round(now - since, 3))

    def _perimeter_focus_ready(self, now):
        # Match v13's focus eligibility, including a currently reachable viewpoint.
        cycle_on = bool(getattr(self, "approach_bearing_cycle", False))
        retry_cap_on = bool(getattr(self, "approach_retry_cap_enabled", False))
        min_retry_ang_rad = math.radians(float(getattr(self, "approach_retry_min_angle_deg", 30.0)))
        cand_state_fn = getattr(self, "_approach_candidate_state", None)
        for mid, track in self.tracks.items():
            ok_c, req_diff = (
                cand_state_fn(mid, track, now, mutate=False) if callable(cand_state_fn)
                else Autopilot._approach_candidate_state(self, mid, track, now, mutate=False)
            )
            if not ok_c:
                continue
            try:
                p, normal, distance, bearing = self.target_view(track)
                ap_kw = {}
                prev_views = track.get("approach_views") if cycle_on else None
                if prev_views:
                    ap_kw["avoid_points"] = prev_views
                if retry_cap_on and req_diff:
                    hyp_views = track.get("hyp_approach_views") or track.get("approach_views") or ()
                    if not hyp_views:
                        continue
                    ap_kw["strict_view_angle_rad"] = min_retry_ang_rad
                    ap_kw["view_angle_points"] = hyp_views
                if bool(getattr(self, "approach_confirm_range_cap", False)) and np.asarray(p).size >= 3:
                    sz = self._approach_track_size(track)
                    if sz > 0.0:
                        ap_kw["target_z"] = float(p[2])
                        ap_kw["target_size"] = sz
                ap_goal = self.approach(*self.grid_info(), self.robot(), p[:2], normal, distance, bearing, **ap_kw)
                if ap_goal is not None:
                    return True
            except TransformException:
                continue
        return False

    def _select_local_views(self, vis, tiers, memory, grid, res, origin, robot, visited,
                            max_path, min_gain, limit=3):
        sw_fn = self._end_filter_weights_fn(grid, res, origin) if callable(getattr(self, "_end_filter_weights_fn", None)) else None
        cb = float(getattr(self, "global_view_compact_bonus", 1.0))
        sg = bool(getattr(self, "global_view_sublinear_gain", False))
        extra_kw = {}
        if cb > 1.0:
            extra_kw["compact_bonus"] = cb
        if sg:
            extra_kw["sublinear_gain"] = True
        if sw_fn is not None:
            extra_kw["score_weights"] = sw_fn
        views = _measured_with_heartbeat(self, "local_view_planning", lambda: local_camera_views(
            vis, grid, res, origin, robot, visited, max_path=max_path,
            min_gain=min_gain, limit=limit, memory=memory,
            eligible=self._view_eligible(grid, res, origin), **extra_kw))
        temp_blocked = getattr(self, "_temp_blocked", None)
        now_t = self.now() if callable(temp_blocked) else 0.0
        views = [v for v in views if not self.blocked.blocks(v[1]) and not (callable(temp_blocked) and temp_blocked(v[1], now_t)) and self._allowed(v[1])[0]]
        if getattr(self, "_region_guard", None):
            views = [v for v in views if not self._region_guard.reserved(v[1])]
        end_filter = self._active_end_filter() if callable(getattr(self, "_active_end_filter", None)) else getattr(self, "end_filter", None)
        if end_filter is not None and sw_fn is None and views:
            views = end_filter.filter_soft(views, grid, res, origin, getattr(self, "map_version", None), key=lambda v: v[1])
        views = self._off_raised(views, key=lambda v: v[1])
        if tiers:
            views = tiers.safe_hops(self, robot, views, key=lambda v: v[1])
            tiers.count[tiers.tier-1] += len(views)
        return views

    def _tsp_hysteresis_kw(self, phase, robot):
        hyst = float(getattr(self, "tsp_hysteresis_s", 0.0))
        if phase == "frontier_only":
            fh = float(getattr(self, "frontier_tsp_hysteresis_s", -1.0))
            if fh >= 0.0:
                hyst = fh
        if hyst <= 0.0:
            return {}
        prev = getattr(self, "_tsp_prev_tour", None) or ()
        if not prev or getattr(self, "_tsp_prev_phase", None) != phase:
            return {}
        if math.hypot(float(prev[0][0]) - float(robot[0]), float(prev[0][1]) - float(robot[1])) > 7.5:
            self._tsp_prev_tour = []
            return {}
        return dict(prev_tour=prev, hysteresis_s=hyst)

    def _record_tsp_tour(self, phase, ordered):
        if float(getattr(self, "tsp_hysteresis_s", 0.0)) <= 0.0:
            return
        self._tsp_prev_phase = phase
        self._tsp_prev_tour = [np.asarray(c["xy"], float)[:2] for c in ordered[1:4]]

    def _order_frontiers_tsp(self, grid, res, origin, robot, points, phase):
        top_pts = [np.asarray(p, float)[:2] for p in points[:6]]
        rest_pts = list(points[6:])
        deferred_end = []
        if bool(getattr(self, "frontier_tsp_interior_first", False)) and len(top_pts) >= 2:
            ef = self._active_end_filter() if callable(getattr(self, "_active_end_filter", None)) else getattr(self, "end_filter", None)
            if ef is not None and hasattr(ef, "allowed"):
                try:
                    mask = ef.allowed(top_pts, grid, res, origin, getattr(self, "map_version", None))
                    inter = [p for p, ok in zip(top_pts, mask) if ok]
                    endp = [p for p, ok in zip(top_pts, mask) if not ok]
                    if inter and endp:
                        top_pts = inter
                        deferred_end = endp
                except Exception:
                    pass
        if getattr(self, "_region_guard", None):
            try:
                self._region_guard.compare(self, grid, res, origin, robot, top_pts)
            except (TransformException, ValueError, OverflowError):
                self.event("unexplored_region_skipped", reason="invalid_map_or_tf")
        front_cands = [dict(xy=p, kind='frontier', extra=None) for p in top_pts]
        if len(front_cands) >= 2:
            try:
                yaw = self._pose()[2]
                hyst_fn = getattr(self, "_tsp_hysteresis_kw", None)
                hyst_kw = hyst_fn(phase, robot) if callable(hyst_fn) else {}
                ordered, stats = _measured_with_heartbeat(self, "tsp_planning", lambda: plan_tsp_order(
                    grid, res, origin, robot, yaw, front_cands,
                    v_max=self.travel_speed, w_max=self.max_w, min_sep=1.0, max_k=10,
                    **optical_options(self, "frontier", grid, res, origin),
                    **hyst_kw))
                if ordered:
                    rec_fn = getattr(self, "_record_tsp_tour", None)
                    if callable(rec_fn):
                        rec_fn(phase, ordered)
                    extra_ev = dict(interior_first=True, n_end_deferred=len(deferred_end)) if deferred_end else {}
                    self.event("tsp_plan", phase=phase, chosen_kind="frontier",
                               n_frontiers=len(front_cands), n_views=0, **extra_ev, **stats)
                    front_ordered = [c["xy"] for c in ordered]
                    return front_ordered + deferred_end + rest_pts
            except TransformException:
                pass
        if deferred_end:
            return top_pts + deferred_end + rest_pts
        return points

    def _add_temp_goal_block(self, xy, now, radius_m=None, ttl_s=None):
        if xy is None:
            return
        eff_ttl = float(ttl_s) if ttl_s is not None else float(getattr(self, "failed_goal_cooldown_s", 0.0))
        if eff_ttl <= 0.0:
            return
        until = float(now) + eff_ttl
        r = float(radius_m) if radius_m is not None else float(getattr(self, "failed_goal_cooldown_radius_m", 0.85))
        gx, gy = float(xy[0]), float(xy[1])
        blocks = [b for b in getattr(self, "_temp_goal_blocks", []) if b[2] > now]
        blocks.append((gx, gy, until, r))
        self._temp_goal_blocks = blocks
        if getattr(self, "_region_guard", None):
            self._region_guard.remember_block((gx, gy), until, r)

    def _active_temp_zones(self, now):
        blocks = getattr(self, "_temp_goal_blocks", None)
        if not blocks:
            return []
        active = [b for b in blocks if b[2] > now]
        self._temp_goal_blocks = active
        return [(x, y, "temp_cooldown", r) for x, y, _, r in active]

    def _temp_blocked(self, xy, now):
        return any(math.hypot(xy[0] - x, xy[1] - y) < r for x, y, _, r in self._active_temp_zones(now))

    def _frontier_views(self, grid, res, origin, robot, visited, points):
        if getattr(self, "_region_guard", None):
            points = self._region_guard.ordinary(points)
        gv_scan_fn = getattr(self, "_maybe_finish_gv_scan", None)
        if callable(gv_scan_fn):
            gv_scan_fn()
        tb_fn = getattr(self, "_temp_blocked", None)
        if points and callable(tb_fn):
            now_fv = float(self.now())
            points = [p for p in points if not tb_fn(p, now_fv)]
        memory = getattr(self, 'visits', None)
        tiers = getattr(self, "tiers", None)
        vis = tiers.planner(self.visibility) if tiers else self.visibility
        started = getattr(self, "started", None)
        elapsed = (self.now() - started) if started is not None else 0.0
        tail_fn = getattr(self, "_is_tail_search", None)
        tail_active = bool(tail_fn(elapsed)) if callable(tail_fn) else False
        cooldown_s = float(getattr(self, "global_cooldown_s", 0.0))
        late_cooldown_s = float(getattr(self, "global_late_cooldown_s", 0.0))
        defer_global = bool(getattr(self, "global_defer_while_frontiers", False))
        late_after = float(getattr(self, "global_late_after_s", 210.0))
        frontier_streak = int(getattr(self, "frontier_streak", 0))
        late_min_streak = max(0, int(getattr(self, "global_view_late_interleave_min_streak", 0)))
        late_interleave = (
            bool(getattr(self, "global_view_late_interleave", False))
            and (late_after <= 0.0 or elapsed >= late_after)
            and (not points or frontier_streak >= late_min_streak)
        )
        far_joint_m = max(0.0, float(getattr(self, "global_view_far_frontier_joint_m", 0.0)))
        far_joint_max = max(1, int(getattr(self, "global_view_far_frontier_max_count", 2)))
        tracks = getattr(self, "tracks", None) or {}
        confirmed_cnt = sum(1 for t in tracks.values() if isinstance(t, dict) and t.get("confirmed"))
        missing_cnt = max(0, int(getattr(self, "target_count", 3)) - confirmed_cnt)
        min_front_d = (
            min(math.hypot(float(p[0]) - float(robot[0]), float(p[1]) - float(robot[1])) for p in points)
            if points else 0.0
        )
        far_frontier_joint = (
            far_joint_m > 0.0
            and bool(getattr(self, "global_view_tsp", False))
            and bool(points)
            and len(points) <= far_joint_max
            and min_front_d >= far_joint_m
            and (late_after <= 0.0 or elapsed >= late_after)
            and (missing_cnt <= 1 or elapsed >= max(late_after, 360.0))
        )
        defer_active = defer_global and not late_interleave and not far_frontier_joint and not tail_active
        if tail_active:
            eff_cooldown = min(cooldown_s, 3.0) if cooldown_s > 0.0 else 0.0
        elif far_frontier_joint:
            eff_cooldown = late_cooldown_s if late_cooldown_s > 0.0 else (cooldown_s if 0.0 < cooldown_s <= 10.0 else 3.0)
        elif defer_global and not points:
            eff_cooldown = late_cooldown_s if late_cooldown_s > 0.0 else (cooldown_s if 0.0 < cooldown_s <= 10.0 else 10.0)
        elif late_interleave and points:
            eff_cooldown = float(getattr(self, "global_view_late_interleave_cooldown_s", 28.0))
            far_front_m = max(0.0, float(getattr(self, "global_view_far_frontier_dist_m", 0.0)))
            if far_front_m > 0.0 and min_front_d >= far_front_m:
                eff_cooldown = late_cooldown_s if late_cooldown_s > 0.0 else cooldown_s
        else:
            eff_cooldown = late_cooldown_s if (late_cooldown_s > 0.0 and not points) else cooldown_s
        last_global_t = getattr(self, "_last_global_t", None)
        global_every = int(getattr(self, "global_every", 0))
        gv_in_progress = (
            bool(getattr(self, "global_view_cooldown_from_completion", False))
            and getattr(self, "_gv_active", None) is not None
        )
        gv_guard_fn = getattr(self, "_gv_consecutive_guard_active", None)
        gv_guard = bool(gv_guard_fn(bool(points))) if callable(gv_guard_fn) else False
        if gv_guard:
            self.event(
                "global_view_consecutive_guard",
                consecutive=int(getattr(self, "_gv_consecutive", 0)),
                max_consecutive=int(getattr(self, "global_view_max_consecutive", 0)),
                n_frontiers=len(points),
            )
        can_global_cooldown = (
            eff_cooldown > 0.0
            and not gv_in_progress
            and (self.now() - last_global_t >= eff_cooldown if last_global_t is not None else (frontier_streak >= 1 or not points or late_interleave or far_frontier_joint or tail_active))
        )
        global_due = (
            global_every > 0
            and started is not None
            and not gv_guard
            and not gv_in_progress
            and not (defer_active and points)
            and (elapsed >= getattr(self, "global_after", 90.0) or (defer_global and not points) or far_frontier_joint or tail_active)
            and (points or getattr(self, "local_streak", 0) >= getattr(self, "local_max_streak", 3) or eff_cooldown > 0.0 or tail_active)
            and (
                (can_global_cooldown if eff_cooldown > 0.0 else True)
                if ((defer_global and not points) or late_interleave or far_frontier_joint or tail_active)
                else (frontier_streak >= global_every or can_global_cooldown or not points)
            )
        )
        if global_due:
            late_gain = int(getattr(self, "global_late_min_gain", 0))
            explore_gain = int(getattr(self, "global_explore_min_gain", 0))
            explore_max_path = float(getattr(self, "global_explore_max_path_m", 0.0))
            explore_phase = bool(points) and not tail_active and not far_frontier_joint and (late_after <= 0.0 or elapsed < late_after)
            min_gain = max(self.global_min_gain, explore_gain) if explore_phase and explore_gain > 0 else self.global_min_gain
            max_path = explore_max_path if (explore_phase and explore_max_path > 0.0) else 1e9
            late_interleave_only = late_interleave and bool(points) and not far_frontier_joint and not tail_active
            li_min_gain = max(0, int(getattr(self, "global_view_late_interleave_min_gain", 0))) if late_interleave_only else 0
            fj_min_gain = max(0, int(getattr(self, "global_view_far_frontier_min_gain", 12))) if far_frontier_joint else 0
            front_min_gain = max(li_min_gain, fj_min_gain)
            raw_p2_tiers = str(getattr(self, "global_view_phase2_tiers", "") or "").strip()
            p2_tiers = []
            if (not points or late_interleave or far_frontier_joint or tail_active) and raw_p2_tiers:
                for tok in raw_p2_tiers.split(","):
                    tok = tok.strip()
                    if not tok:
                        continue
                    try:
                        val = int(tok)
                    except ValueError:
                        continue
                    if val > 0 and val not in p2_tiers:
                        p2_tiers.append(val)
                p2_tiers.sort(reverse=True)
            if p2_tiers:
                gain_tiers = p2_tiers
            elif defer_global and not points and late_gain > 0:
                gain_tiers = [late_gain]
            else:
                gain_tiers = [min_gain]
                if 0 < late_gain < min_gain and (not points or (late_after > 0.0 and elapsed >= late_after)):
                    gain_tiers.append(late_gain)
            if front_min_gain > 0:
                gain_tiers = [g for g in gain_tiers if g >= front_min_gain]
                if not gain_tiers or min(gain_tiers) > front_min_gain:
                    gain_tiers.append(front_min_gain)
            use_global_tsp = bool(getattr(self, "global_view_tsp", False)) and (not points or late_interleave or far_frontier_joint or tail_active)
            los_nms = use_global_tsp and bool(getattr(self, "global_view_tsp_los_nms", False))
            view_limit = 40 if use_global_tsp else 8
            dist_w = float(getattr(self, "global_view_tsp_dist_weight", 0.5)) if use_global_tsp else 0.5
            dedup_sep = float(getattr(self, "global_view_tsp_dedup_sep_m", 0.0)) if use_global_tsp else 0.0
            min_tsp_views = max(1, int(getattr(self, "global_view_tsp_min_views", 1))) if use_global_tsp else 1
            max_tsp_k = max(1, int(getattr(self, "global_view_tsp_max_k", 8))) if use_global_tsp else 8
            elig = self._view_eligible(grid, res, origin)
            end_filter = self._active_end_filter() if callable(getattr(self, "_active_end_filter", None)) else getattr(self, "end_filter", None)
            sw_fn = self._end_filter_weights_fn(grid, res, origin) if callable(getattr(self, "_end_filter_weights_fn", None)) else None
            cb = float(getattr(self, "global_view_compact_bonus", 1.0))
            sg = bool(getattr(self, "global_view_sublinear_gain", False))
            temp_blocked = getattr(self, "_temp_blocked", None)
            hb = getattr(self, "heartbeat", None) or getattr(self, "_exec_heartbeat", None)
            lcv_kw = {}
            if use_global_tsp and (dist_w != 0.5 or dedup_sep > 0.0 or los_nms):
                lcv_kw.update(dist_weight=dist_w, dedup_sep=dedup_sep)
                if los_nms:
                    lcv_kw["los_nms"] = True
            if cb > 1.0:
                lcv_kw["compact_bonus"] = cb
            if sg:
                lcv_kw["sublinear_gain"] = True
            if sw_fn is not None:
                lcv_kw["score_weights"] = sw_fn
            if callable(hb):
                lcv_kw["heartbeat"] = hb
            def _filter_candidates(cand):
                now_t = self.now()
                kept = []
                for idx, v in enumerate(cand):
                    if callable(hb) and idx > 0 and idx % 32 == 0:
                        hb()
                    if getattr(self, "_region_guard", None) and self._region_guard.reserved(v[1]):
                        continue
                    if not self.blocked.blocks(v[1]) and not (callable(temp_blocked) and temp_blocked(v[1], now_t)) and self._allowed(v[1])[0]:
                        kept.append(v)
                cand = kept
                if end_filter is not None and sw_fn is None and cand:
                    if callable(hb):
                        hb()
                    cand = end_filter.filter_soft(cand, grid, res, origin, getattr(self, "map_version", None), key=lambda v: v[1])
                try:
                    cand = self._off_raised(cand, key=lambda v: v[1], heartbeat=hb)
                except TypeError:
                    cand = self._off_raised(cand, key=lambda v: v[1])
                if tiers:
                    if callable(hb):
                        hb()
                    cand = tiers.safe_hops(self, robot, cand, key=lambda v: v[1])
                    tiers.count[tiers.tier-1] += len(cand)
                    if callable(hb):
                        hb()
                return cand
            use_hub_cover = use_global_tsp and bool(getattr(self, "global_view_hub_cover", False))
            unvisited_dist = float(getattr(self, "global_view_unvisited_dist_m", 0.0))
            unvisited_max_inj = int(getattr(self, "global_view_unvisited_max_inject", 0))
            unvisited_boost = float(getattr(self, "global_view_unvisited_boost", 0.0))

            def _call_lcv(mg, kw, lim):
                try:
                    return local_camera_views(
                        vis, grid, res, origin, robot, visited, max_path=max_path,
                        min_gain=mg, limit=lim, memory=memory, eligible=elig, **kw)
                except TypeError:
                    kw_fallback = {k: v for k, v in kw.items() if k != "return_surfaces"}
                    try:
                        return local_camera_views(
                            vis, grid, res, origin, robot, visited, max_path=max_path,
                            min_gain=mg, limit=lim, memory=memory, eligible=elig, **kw_fallback)
                    except TypeError:
                        return local_camera_views(
                            vis, grid, res, origin, robot, visited, max_path=max_path,
                            min_gain=mg, limit=lim, memory=memory, eligible=elig)

            def _plan_global():
                fallback = []
                if use_hub_cover:
                    sp_kw = dict(lcv_kw, dist_weight=dist_w, dedup_sep=0.0, return_surfaces=True)
                    sp_kw.pop("los_nms", None)
                    raw_all = _call_lcv(min(gain_tiers), sp_kw, None)
                    if not raw_all:
                        return []
                    if unvisited_dist > 0.0 and memory is not None and getattr(memory, "cells", None):
                        d_traj = memory.min_distances([v[1] for v in raw_all])
                        boosted = []
                        for item, dt in zip(raw_all, d_traj):
                            dt_f = float(dt)
                            sc = float(item[0])
                            if dt_f >= unvisited_dist and unvisited_boost > 0.0:
                                sc = sc * (1.0 + unvisited_boost * min((dt_f - unvisited_dist) / 2.0, 1.5))
                            boosted.append((sc, item[1], item[2], item[3]) + tuple(item[4:]))
                        raw_all = sorted(boosted, key=lambda v: v[0], reverse=True)
                    pool_lim = max(12, int(getattr(self, "global_view_hub_pool_limit", 80)))
                    pre_sep = max(0.0, float(getattr(self, "global_view_hub_pre_sep_m", 0.85)))
                    now_t = self.now()
                    kept = []
                    kept_xys = []
                    if getattr(self, "tier1_hop_summary_log", False):
                        hop_summary = {"checked": 0, "rejected": 0, "kept": 0, "probed_accepted": 0}
                    for idx, v in enumerate(raw_all):
                        if callable(hb) and idx > 0 and idx % 32 == 0:
                            hb()
                        xy = v[1]
                        vx, vy = float(xy[0]), float(xy[1])
                        if pre_sep > 0.0 and kept_xys:
                            if any(math.hypot(vx - kx, vy - ky) < pre_sep for kx, ky in kept_xys):
                                continue
                        if getattr(self, "_region_guard", None) and self._region_guard.reserved(xy):
                            continue
                        if self.blocked.blocks(xy) or (callable(temp_blocked) and temp_blocked(xy, now_t)) or not self._allowed(xy)[0]:
                            continue
                        one = [v]
                        try:
                            one = self._off_raised(one, key=lambda u: u[1], heartbeat=hb)
                        except TypeError:
                            one = self._off_raised(one, key=lambda u: u[1])
                        if not one:
                            continue
                        if tiers:
                            if getattr(self, "tier1_hop_summary_log", False):
                                one = tiers.safe_hops(self, robot, one, key=lambda u: u[1], summary=hop_summary)
                            else:
                                one = tiers.safe_hops(self, robot, one, key=lambda u: u[1])
                            if not one:
                                continue
                            tiers.count[tiers.tier - 1] += 1
                        kept.append(one[0])
                        kept_xys.append((vx, vy))
                        if len(kept) >= pool_lim:
                            break
                    if getattr(self, "tier1_hop_summary_log", False) and hop_summary["rejected"]:
                        self.event("tier1_hop_filter", **hop_summary)
                    if end_filter is not None and sw_fn is None and kept:
                        kept = end_filter.filter_soft(kept, grid, res, origin, getattr(self, "map_version", None), key=lambda v: v[1])
                    return kept
                if use_global_tsp and len(gain_tiers) > 1:
                    sp_kw = dict(lcv_kw, dist_weight=dist_w, dedup_sep=0.0)
                    sp_kw.pop("los_nms", None)
                    all_valid = _filter_candidates(_call_lcv(min(gain_tiers), sp_kw, None))
                    unvisited_inject = []
                    if all_valid and unvisited_dist > 0.0 and memory is not None and getattr(memory, "cells", None):
                        d_traj = memory.min_distances([v[1] for v in all_valid])
                        boosted_list = []
                        unvisited_pool = []
                        for (sc, xy, dp, gn), dt in zip(all_valid, d_traj):
                            dt_f = float(dt)
                            if dt_f >= unvisited_dist and unvisited_boost > 0.0:
                                sc = sc * (1.0 + unvisited_boost * min((dt_f - unvisited_dist) / 2.0, 1.5))
                            item = (sc, xy, dp, gn)
                            boosted_list.append(item)
                            if dt_f >= unvisited_dist:
                                unvisited_pool.append(item)
                        all_valid = sorted(boosted_list, key=lambda v: v[0], reverse=True)
                        unvisited_pool.sort(key=lambda v: v[0], reverse=True)
                        if unvisited_pool and unvisited_max_inj > 0:
                            uv_sep = dedup_sep if dedup_sep > 0.0 else 1.35
                            if los_nms:
                                unvisited_pool = dedup_scored_views(unvisited_pool, uv_sep, grid=grid, resolution=res, origin=origin)
                            else:
                                unvisited_pool = dedup_scored_views(unvisited_pool, uv_sep)
                            unvisited_inject = unvisited_pool[:unvisited_max_inj]

                    def _with_unvisited(cands):
                        if not unvisited_inject:
                            return cands
                        merged = list(cands)
                        for uv in unvisited_inject:
                            ux, uy = float(uv[1][0]), float(uv[1][1])
                            if all(math.hypot(ux - float(c[1][0]), uy - float(c[1][1])) >= 0.85 for c in merged):
                                merged.append(uv)
                        merged.sort(key=lambda v: v[0], reverse=True)
                        return merged[:view_limit]

                    for idx, mg in enumerate(gain_tiers):
                        cand = [v for v in all_valid if v[3] >= mg]
                        if dedup_sep > 0.0 and cand:
                            if los_nms:
                                cand = dedup_scored_views(cand, dedup_sep, grid=grid, resolution=res, origin=origin)
                            else:
                                cand = dedup_scored_views(cand, dedup_sep)
                        cand = cand[:view_limit]
                        if cand:
                            if len(cand) >= min_tsp_views or idx == len(gain_tiers) - 1:
                                return _with_unvisited(cand)
                            if len(cand) > len(fallback):
                                fallback = cand
                    return _with_unvisited(fallback)
                for idx, mg in enumerate(gain_tiers):
                    if callable(hb) and idx > 0:
                        hb()
                    cand = _filter_candidates(_call_lcv(mg, lcv_kw, view_limit))
                    if cand:
                        if not use_global_tsp or len(cand) >= min_tsp_views or idx == len(gain_tiers) - 1:
                            return cand
                        if len(cand) > len(fallback):
                            fallback = cand
                return fallback
            views = _measured_with_heartbeat(self, "global_view_planning", _plan_global)
            if views:
                if use_global_tsp:
                    min_sep = max(0.0, float(getattr(self, "global_view_tsp_min_sep_m", 2.2)))
                    hub_selected = False
                    if use_hub_cover:
                        from hub_sweep import (
                            order_hubs_ml_tsp,
                            protrusion_obstacle_mask,
                            select_hubs_set_cover,
                        )
                        from local_views import _compact_obstacle_mask
                        try:
                            ref_yaw = float(self._pose()[2])
                        except (TransformException, AttributeError):
                            ref_yaw = 0.0
                        pm = protrusion_obstacle_mask(grid, res)
                        cm = _compact_obstacle_mask(grid, res) if cb > 1.0 else None
                        hub_sep_los = max(0.5, float(getattr(self, "global_view_hub_sep_los_m", 2.1)))
                        hub_sep_wall = max(0.3, float(getattr(self, "global_view_hub_sep_wall_m", 0.80)))
                        hub_pool_lim = max(12, int(getattr(self, "global_view_hub_pool_limit", 80)))
                        hub_min_mg = max(1, int(getattr(self, "global_view_hub_min_marginal_gain", 4)))
                        if front_min_gain > 0:
                            hub_min_mg = max(hub_min_mg, front_min_gain)
                        hub_prot_bonus = max(1.0, float(getattr(self, "global_view_hub_protrusion_bonus", 1.5)))
                        half_fov = self.scan_half_fov() if callable(getattr(self, "scan_half_fov", None)) else math.radians(28.0)
                        hub_kw = dict(
                            max_hubs=max_tsp_k,
                            min_sep_los_m=hub_sep_los,
                            min_sep_wall_m=hub_sep_wall,
                            hard_los_sep=True,
                            pool_limit=hub_pool_lim,
                            pre_sep_m=0.0,
                            compact_mask=cm,
                            compact_bonus=max(cb, 1.6),
                            protrusion_mask=pm,
                            protrusion_bonus=hub_prot_bonus,
                            half_fov_rad=half_fov,
                            ref_xy=robot,
                            ref_yaw=ref_yaw,
                            visited_hubs=tuple(getattr(self, "_visited_global_hubs", ())),
                            visited_sep_los_m=1.7,
                            memory=memory,
                            unvisited_dist_m=unvisited_dist,
                            unvisited_boost=unvisited_boost,
                            quad_face_keys=(int(getattr(self, "face_bins", 0)) > 0),
                            heartbeat=hb,
                        )
                        distinct = select_hubs_set_cover(
                            views, vis, grid, res, origin,
                            min_marginal_gain=hub_min_mg, **hub_kw,
                        )
                        if not distinct and min(gain_tiers) < hub_min_mg:
                            distinct = select_hubs_set_cover(
                                views, vis, grid, res, origin,
                                min_marginal_gain=min(gain_tiers), **hub_kw,
                            )
                        hub_selected = bool(distinct)
                    if not hub_selected:
                        if use_hub_cover and front_min_gain > 0:
                            distinct = []
                        elif los_nms:
                            distinct = deduplicate_candidates(
                                [dict(xy=v[1], kind="coverage", extra=v[:4]) for v in views],
                                min_sep=min_sep, max_k=max_tsp_k,
                                grid=grid, resolution=res, origin=origin,
                            )
                        else:
                            distinct = deduplicate_candidates(
                                [dict(xy=v[1], kind="coverage", extra=v[:4]) for v in views],
                                min_sep=min_sep, max_k=max_tsp_k,
                            )
                    unified_tail = tail_active and bool(points)
                    joint_far = far_frontier_joint and not unified_tail
                    if unified_tail:
                        front_cands = deduplicate_candidates(
                            [dict(xy=np.asarray(p, float)[:2], kind="frontier", extra=None) for p in points[:10]],
                            min_sep=min_sep, max_k=6,
                        )
                        view_cands = distinct[:max(6, max_tsp_k - len(front_cands))]
                        tsp_cands = view_cands + front_cands
                    elif joint_far:
                        from hub_sweep import filter_enroute_hubs
                        fgain = max(1.0, float(getattr(self, "global_view_far_frontier_gain", 28.0)))
                        front_cands = deduplicate_candidates(
                            [
                                dict(
                                    xy=np.asarray(p, float)[:2],
                                    kind="frontier",
                                    extra=None,
                                    marginal_gain=int(round(fgain)),
                                    weighted_gain=fgain,
                                    sweep_delta_yaw=0.0,
                                )
                                for p in points[:far_joint_max]
                            ],
                            min_sep=min_sep,
                            max_k=far_joint_max,
                        )
                        enroute_views = filter_enroute_hubs(
                            distinct,
                            robot,
                            [f["xy"] for f in front_cands],
                            min_progress_m=float(getattr(self, "global_view_far_frontier_min_progress_m", 1.0)),
                            max_detour_ratio=float(getattr(self, "global_view_far_frontier_max_detour_ratio", 1.25)),
                        )
                        if enroute_views and front_cands:
                            view_cap = max(1, max_tsp_k - len(front_cands))
                            view_cands = enroute_views[:view_cap]
                            tsp_cands = view_cands + front_cands
                        else:
                            view_cands = []
                            tsp_cands = []
                    else:
                        front_cands = []
                        view_cands = distinct
                        tsp_cands = distinct
                    ordered = []
                    if tsp_cands:
                        try:
                            yaw = self._pose()[2]
                            if callable(hb):
                                hb()
                            phase_tag = "tail_unified" if unified_tail else ("far_frontier_joint" if joint_far else "global_view_p2")
                            use_hub_ml = (
                                hub_selected
                                and not unified_tail
                                and len(tsp_cands) >= 2
                                and bool(getattr(self, "global_view_hub_ml_tsp", False))
                            )
                            if use_hub_ml:
                                def _solve_hub_ml():
                                    from tsp_planner import geodesic_matrix
                                    from osp_tb4.core import safe_grid
                                    t0_ml = time.perf_counter()
                                    reachable_ml = safe_grid(
                                        grid, res, robot, origin,
                                        clearance=getattr(self, "tsp_clearance", 0.30),
                                    )
                                    kept_idx, sd, pd = geodesic_matrix(
                                        reachable_ml, res, origin, robot,
                                        [c["xy"] for c in tsp_cands],
                                    )
                                    if len(kept_idx) < 2:
                                        if len(kept_idx) == 1:
                                            i0 = kept_idx[0]
                                            tail_ml = [c for j, c in enumerate(tsp_cands) if j != i0]
                                            return [tsp_cands[i0]] + tail_ml, dict(
                                                k=1, tour_cost_s=round(float(sd[0]) / max(self.travel_speed, 0.05), 2),
                                                greedy_cost_s=0.0, saved_s=0.0,
                                                solve_ms=round((time.perf_counter() - t0_ml) * 1000.0, 2),
                                                hub_cover=True, ml_tsp=True,
                                            )
                                        return [], dict(k=0)
                                    kept_ml = [tsp_cands[i] for i in kept_idx]
                                    hyst_fn = getattr(self, "_tsp_hysteresis_kw", None)
                                    hyst_info = hyst_fn(phase_tag, robot) if callable(hyst_fn) else {}
                                    committed = hyst_info.get("prev_tour", ())
                                    ord_idx = order_hubs_ml_tsp(
                                        kept_ml, robot, yaw, sd, pd,
                                        v_max=self.travel_speed, w_max=self.max_w,
                                        scan_w=getattr(self, "scan_w", self.max_w),
                                        tsp_alpha=float(getattr(self, "global_view_hub_tsp_alpha", 0.85)),
                                        gain_power=float(getattr(self, "global_view_hub_gain_power", 0.55)),
                                        committed_xys=committed,
                                        commit_bonus_s=float(getattr(self, "global_view_hub_commit_bonus_s", 3.5)),
                                        heartbeat=hb,
                                    )
                                    ord_ml = [kept_ml[i] for i in ord_idx]
                                    used_ml = set(kept_idx)
                                    tail_ml = [c for j, c in enumerate(tsp_cands) if j not in used_ml]
                                    v_eff_ml = max(float(self.travel_speed), 0.05)
                                    tour_s = float(sd[ord_idx[0]]) / v_eff_ml + sum(
                                        float(pd[a, b]) / v_eff_ml for a, b in zip(ord_idx, ord_idx[1:])
                                    )
                                    st_ml = dict(
                                        k=len(kept_ml), tour_cost_s=round(tour_s, 2),
                                        greedy_cost_s=round(tour_s, 2), saved_s=0.0,
                                        solve_ms=round((time.perf_counter() - t0_ml) * 1000.0, 2),
                                        hub_cover=True, ml_tsp=True,
                                    )
                                    if committed:
                                        st_ml["hysteresis_applied"] = True
                                    return ord_ml + tail_ml, st_ml
                                ordered, stats = _measured_with_heartbeat(self, "tsp_planning", _solve_hub_ml)
                            else:
                                tsp_kw = optical_options(self, "coverage", grid, res, origin)
                                if los_nms:
                                    tsp_kw["los_nms"] = True
                                hyst_fn = getattr(self, "_tsp_hysteresis_kw", None)
                                if callable(hyst_fn):
                                    tsp_kw.update(hyst_fn(phase_tag, robot))
                                ordered, stats = _measured_with_heartbeat(
                                    self, "tsp_planning",
                                    lambda: plan_tsp_order(
                                        grid, res, origin, robot, yaw, tsp_cands,
                                        v_max=self.travel_speed, w_max=self.max_w,
                                        clearance=getattr(self, "tsp_clearance", 0.30),
                                        min_sep=0.0 if hub_selected else min_sep,
                                        max_k=max_tsp_k,
                                        **tsp_kw,
                                    ),
                                )
                                if hub_selected:
                                    stats["hub_cover"] = True
                            if ordered and stats.get("k", 0) > 0:
                                rec_fn = getattr(self, "_record_tsp_tour", None)
                                if callable(rec_fn):
                                    rec_fn(phase_tag, ordered)
                                self.event(
                                    "tsp_plan",
                                    phase=phase_tag,
                                    chosen_kind=ordered[0]["kind"],
                                    n_frontiers=len(front_cands),
                                    n_views=len(view_cands),
                                    **stats,
                                )
                            else:
                                ordered = []
                        except (TransformException, AttributeError):
                            ordered = []
                    if ordered:
                        if ordered[0]["kind"] == "coverage":
                            _, xy, path_m, gain = ordered[0]["extra"][:4]
                            self.global_choice = (xy, path_m, gain)
                            return [c["xy"] for c in ordered] + list(points)
                        front_ordered = [c["xy"] for c in ordered if c["kind"] == "frontier"]
                        return front_ordered + [
                            p for p in points
                            if not any(np.allclose(np.asarray(p, float)[:2], f[:2]) for f in front_ordered)
                        ]
                    if joint_far or (late_interleave_only and front_min_gain > 0):
                        views = []
                if views:
                    score, xy, path_m, gain = self._prefer_interior(views, key=lambda v: v[1])[0][:4]
                    self.global_choice = (xy, path_m, gain)
                    return [xy] + list(points)
            if eff_cooldown > 0.0:
                self._last_global_t = self.now()
        if gv_guard:
            if bool(getattr(self, 'tsp_exploration', False)):
                return self._order_frontiers_tsp(grid, res, origin, robot, points, phase="frontier_only")
            return points
        if getattr(self, "_region_guard", None) and not points and self._region_guard.pending:
            try:
                self._region_guard.compare(self, grid, res, origin, robot, points)
            except (TransformException, ValueError, OverflowError):
                self.event("unexplored_region_skipped", reason="invalid_map_or_tf")
            if points:
                return points
        if memory is not None and not points and self.local_streak >= self.local_max_streak > 0:
            self.local_streak = 0
            self.event('local_view_yield', reason='search_wider_map')
            return []
        use_tsp = bool(getattr(self, 'tsp_exploration', False))
        if use_tsp and points:
            if getattr(self, 'tsp_local_first', False):
                if self.local_radius > 0 and self.local_streak < self.local_max_streak:
                    views = self._select_local_views(
                        vis, tiers, memory, grid, res, origin, robot, visited,
                        self.local_radius, self.local_min_gain)
                    if views:
                        score, xy, path_m, gain = self._prefer_interior(views, key=lambda v: v[1])[0]
                        self.local_choice = (xy, path_m, gain)
                        return [xy] + list(points)
                return self._order_frontiers_tsp(grid, res, origin, robot, points, phase="frontier_local_first")
            if getattr(self, 'tsp_frontier_only', False):
                return self._order_frontiers_tsp(grid, res, origin, robot, points, phase="frontier_only")
            views = []
            max_streak = self.local_max_streak if self.tsp_local_max_streak < 0 else self.tsp_local_max_streak
            eff_radius = self.local_radius if self.tsp_local_radius <= 0 else self.tsp_local_radius
            if eff_radius > 0 and self.local_streak < max_streak:
                views = self._select_local_views(
                    vis, tiers, memory, grid, res, origin, robot, visited,
                    eff_radius, max(self.local_min_gain, 5), limit=12)
            front_cands = deduplicate_candidates(
                [dict(xy=np.asarray(p, float)[:2], kind='frontier', extra=None) for p in points[:10]],
                min_sep=1.0, max_k=6,
            )
            view_cands = deduplicate_candidates(
                [dict(xy=np.asarray(v[1], float)[:2], kind='local_view', extra=(v[1], v[2], v[3])) for v in views[:12]],
                min_sep=1.0, max_k=6,
            )
            candidates = front_cands + view_cands
            if len(candidates) >= 2:
                try:
                    yaw = self._pose()[2]
                    ordered, stats = _measured_with_heartbeat(self, "tsp_planning", lambda: plan_tsp_order(
                        grid, res, origin, robot, yaw, candidates,
                        v_max=self.travel_speed, w_max=self.max_w, clearance=getattr(self, 'tsp_clearance', 0.25), min_sep=1.0, max_k=10))
                    if ordered:
                        self.event("tsp_plan", phase="frontier_local", chosen_kind=ordered[0]["kind"],
                                   n_frontiers=len(front_cands), n_views=len(view_cands), **stats)
                        if ordered[0]["kind"] == "local_view":
                            self.local_choice = ordered[0]["extra"]
                            return [ordered[0]["xy"]] + list(points)
                        front_ordered = [c["xy"] for c in ordered if c["kind"] == "frontier"]
                        return front_ordered + [p for p in points if not any(np.allclose(np.asarray(p, float)[:2], f[:2]) for f in front_ordered)]
                except TransformException:
                    pass
            if views:
                _, xy, path_m, gain = self._prefer_interior(views, key=lambda v: v[1])[0]
                self.local_choice = (xy, path_m, gain)
                return [xy] + list(points)
            return points
        if self.local_radius <= 0 or (points and self.local_streak >= self.local_max_streak):
            return points
        views = self._select_local_views(
            vis, tiers, memory, grid, res, origin, robot, visited,
            self.local_radius, self.local_min_gain)
        if not views:
            return points
        score, xy, path_m, gain = self._prefer_interior(views, key=lambda v: v[1])[0]
        self.local_choice = (xy, path_m, gain)
        return [xy] + list(points)

    def _furniture_look(self, grid, res, origin, robot, destination, frontier_count):
        census = vars(self).get("end_census")
        def result(reason, value=None):
            return census.result(reason, value) if census else value
        if self.started is None or self.raised is None or self.camera_k is None:
            return result("not_ready")
        now = self.now()
        elapsed = now - self.started
        remaining = self.limit - elapsed - 3.  # leave time for a marker result and deadline handling
        dwell = max(DWELL_MIN, self.scan_dwell)
        if remaining <= dwell:
            return result("remaining")
        try:
            yaw = self._pose()[2]
        except TransformException:
            return result("no_pose_tf")
        memory = self.furniture_ends
        memory.refresh(grid, res, origin, self.raised, self.map_version)
        self.furniture_refresh_at = now
        late = elapsed >= self.furniture_sweep_after or frontier_count <= self.furniture_low_frontiers
        if self.batch is None and not late and (destination is None or self.furniture_detour_sec < dwell):
            return result("not_late_no_destination" if destination is None else "detour_budget_below_dwell")
        poses = list(furniture_end_poses(
            memory, grid, res, origin, self.camera_k, self.camera_height_px or 2 * self.camera_k[1, 2],
            lambda xy: self._goal_mask([xy], grid, res, origin, max(.32, self.scan_clearance),
                                       max(.32, self.virtual_clearance), soft=True)[0]))
        if poses and (getattr(self, 'furniture_end_skip_confirmed', False) is True):
            confirmed_views = []
            for track in self.tracks.values():
                if not track.get("confirmed"):
                    continue
                try:
                    cpos, cnorm, _, _ = super(DemoAutopilot, self).target_view(track)
                    confirmed_views.append((np.asarray(cpos[:2], float), cnorm))
                except TransformException:
                    continue
            if confirmed_views:
                def _overlaps_confirmed(end):
                    exy = np.asarray(end.xy, float)
                    for cxy, cnorm in confirmed_views:
                        dist = float(np.linalg.norm(exy - cxy))
                        if dist < 0.50:
                            return True
                        if dist < 1.05 and (cnorm is None or float(end.normal @ cnorm) > 0.25):
                            return True
                    return False
                poses = [p for p in poses if not _overlaps_confirmed(p[0].end)]
                if not poses and self.batch is None:
                    return result("confirmed_skipped")
        if not poses and self.batch is None:
            return result("no_records" if not memory.current else "all_attempted_or_completed" if all(r.attempted or r.completed for r in memory.current) else "no_pose")
        scene = self.raised.augment(grid, res, origin, key=self.map_version)
        if self.batch is not None:
            look = self.batch.choose(self,poses,scene,res,origin,robot,yaw,destination,late,dwell)
            return result("chosen" if look else "none_chosen", look)
        route = furniture_route_costs(scene, res, origin, robot, None if late else destination,
                                      max(.32, self.scan_clearance))
        if route is None:
            return result("route_none")
        late_max_m = getattr(self, 'furniture_end_late_max_m', 0.)
        if late and late_max_m > 0.:
            poses = [p for p in poses if route[0](p[1]) <= late_max_m]
            if not poses:
                return result("late_distance_capped")
        look = choose_look(poses, *route, phase="late_sweep" if late else "detour",
                           speed=self.travel_speed, turn_speed=self.max_w, current_yaw=yaw, dwell=dwell,
                           max_extra=self.furniture_detour_sec, remaining=remaining, census=census)
        return result("chosen" if look else "none_chosen", look)

    def _height_pending(self, mid, track, *, inspection=False):
        # A reseed preloads points, but clears all sizes and ranges. Sizes have
        # their own shorter deque. Only point ranges must align 1:1 for L1.
        held = (mid in getattr(self, "too_high_skip", ())
                or (mid, "skip") in getattr(self, "_l1_relaxed", ()))
        widened = track.get("_p1_widened", False)
        sizes, ranges = track.get("sizes"), track.get("point_ranges")
        if not (held or widened or getattr(self, "real_framing", False)):
            return False
        if sizes and ranges:
            # Even an unseeded high marker must not frame with zero/NaN size.
            if any(not (isinstance(v, (int, float)) and not isinstance(v, bool)
                        and math.isfinite(v) and v > 0.) for v in sizes):
                return True
            if not (held or widened):
                return False
            if any(not (isinstance(v, (int, float)) and not isinstance(v, bool)
                        and math.isfinite(v) and v > 0.) for v in ranges):
                return True
            if len(ranges) == len(track["points"]):
                return False
        # A skip from an older hypothesis still restricts pulls and preemption.
        # Only an idle inspection of a compact replacement may use the size bound.
        if held and not (inspection and track.get("_reseed_after_skip") and not widened and self._l1_idle()):
            return True
        if sizes and ranges and not held:
            # Fresh paired data can immediately clear an ordinary low marker.
            # A high estimate must wait for complete L1 evidence, not a permanent skip.
            size = float(np.median(sizes))
        elif widened:
            return True
        else:
            # Preserve ordinary C reseeds when even the configured upper bound
            # fits. Never put this bound into a track or use it as an observation.
            size = getattr(self, "size_max", None)
            if size is None:
                return True
        need = framing_distance(float(self.point_estimate(track)[2]), size,
                                self.camera_k, self.camera_height_px)
        return need is None or not math.isfinite(need) or need > MAX_STANDOFF

    def _l1_idle(self):
        return (self.goal is None and not self.pending and getattr(self, "_priority_marker", None) is None
                and self.pulls.active is None)

    def _l1_live(self, eta=0.):
        # Reuse the existing motion trail. Never arm anything at START or before departure.
        if self.started is None or not math.isfinite(eta):
            return False
        if not all(math.isfinite(v) for point in self.trail.points for v in point):
            return False
        trail_len = self.trail.length()
        return (math.isfinite(trail_len) and trail_len >= .6
                and self.started <= self.now() < self.started + self.limit - max(45., eta))

    def _l1_evidence(self, mid, track, need, z):
        """Abstain on suspect IDs, invalid samples or three near observations."""
        try:
            if (mid is None or mid in (0, 341, 682, 1023) or mid in self.too_high_skip
                    or not -.7 <= z <= 1.1 or not math.isfinite(need) or not self._l1_live()):
                return None
            points, ranges = track["points"], track["point_ranges"]
            if (not len(points) or len(points) != len(ranges)
                    or any(len(p) != 3 or not all(math.isfinite(v) for v in p) for p in points)
                    or any(not math.isfinite(r) or r <= 0 for r in ranges)):
                return None
            near = sum(r <= 3. for r in ranges)
            if near < 3:
                return dict(id=int(mid), height_m=round(z, 3), need_m=round(need, 2), near_n=int(near))
        except (AttributeError, KeyError, TypeError, ValueError, OverflowError):
            pass
        return None

    def _l1_relax(self, evidence, gate, eta=0.):
        try:
            if evidence is None or not self._l1_live(eta):
                return False
            key = (evidence["id"], gate)
            if key not in self._l1_relaxed:
                self.event("v35a_toohigh_relaxed", gate=gate, **evidence)
                self._l1_relaxed.add(key)
            return self._l1_live(eta)  # logging itself may cross the deadline
        except Exception:  # A failed diagnostic must not open a height gate.
            return False

    def _l1_pull_eta(self, grid, res, origin, robot, xy):
        # Same safe-path field, planning allowance and speed as v13 navigation.
        speeds = (self.travel_speed, self.nav_timeout_speed_mps)
        if not all(isinstance(v, (int, float)) and not isinstance(v, bool)
                   and math.isfinite(v) and v > 0. for v in speeds):
            return math.inf
        row, col = world_to_cell(xy, res, origin)
        if not (0 <= row < grid.shape[0] and 0 <= col < grid.shape[1]):
            return math.inf
        field = geodesic_field(safe_grid(grid, res, robot, origin), res, origin, robot)
        path = float(field[row, col])
        if not (math.isfinite(path) and path >= 0.):
            return math.inf
        return 14. + path / min(speeds)

    def _marker_pull(self, grid, res, origin, robot, *, ids=None, _l1_retry=None):
        if not self.marker_pull:
            return None
        ranked = sorted(self.tracks.items(), key=lambda item: (not item[1]["quality_points"], item[0]))
        if getattr(self, "toohigh_near_only", False) and ids is None:
            # All explicit ID queries (including priority, busy and pending) stay strict.
            deferred = []
            if _l1_retry is not None:
                ranked = _l1_retry
        for mid, track in ranked if ids is None else ((mid, self.tracks[mid]) for mid in ids):
            if (track["confirmed"] or not self.pulls.can_pull(mid) or mid in self.too_high_skip
                    or v13._check_confirmed_alias(self, mid)):
                continue
            if getattr(self, "track_dead_far_reseed", False) or getattr(self, "toohigh_near_only", False):
                if self._height_pending(mid, track):
                    continue
            try:
                position = np.asarray(self.tf_point(self.point_estimate(track)))
                target = snap_target_to_surface(grid, res, origin, position[:2], robot_xy=robot, max_snap=1.0)
            except TransformException:
                continue
            pull_options = {}
            if getattr(self, "toohigh_near_only", False):
                # C permanently excluded this ID. Even a later low estimate must
                # not let it jump the queue or re-enter a priority query.
                retained = (mid, "skip") in self._l1_relaxed
                if retained and (ids is not None or position.size < 3):
                    continue
                evidence = None
            if position.size >= 3:
                sizes = track.get("sizes", [])
                size = float(np.median(sizes)) if sizes else getattr(self, "size_max", 0.25)
                required = framing_distance(float(position[2]), size, getattr(self, "camera_k", None),
                                            getattr(self, "camera_height_px", None))
                min_clear = max(1.25, required or 0.0)
                if (getattr(self, "toohigh_near_only", False) and ids is None
                        and (min_clear > MAX_STANDOFF or retained)):
                    if _l1_retry is None:
                        deferred.append((mid, track))
                        continue
                    evidence = self._l1_evidence(mid, track, required, float(position[2]))
                    if evidence is None:
                        continue
                    min_clear = min(min_clear, MAX_STANDOFF)
                if min_clear > MAX_STANDOFF:
                    continue
                pull_options["min_clear"] = min_clear
            if getattr(self, 'visits', None) is not None and not track['quality_points']:
                stamps = track['stamps']
                if len(set(stamps)) < 3 or max(stamps) - min(stamps) < 0.4:
                    continue
            previous = self.pulls.stale_view(mid, track)

            def blocked(xy):
                if self.blocked.blocks(xy) or not self._allowed(xy)[0] or self.pulls.excluded(mid, xy):
                    return True
                return previous is not None and not (
                    different_viewpoint(previous, xy, target) and line_of_sight(grid, res, origin, xy, target)
                )

            # A near-wall goal can put the marker outside the camera's view.
            app_clr = float(getattr(self, "approach_goal_clearance", 0.0) or 0.0)
            if app_clr > 0.0:
                pull_options["goal_clearance"] = app_clr
            if bool(getattr(self, "goal_clearance_quantization_pad", False)):
                pull_options["quantization_pad"] = True
            goal = self.measured("marker_pull_planning", lambda: marker_pull_goal(
                grid, res, origin, robot, target, blocked=blocked, **pull_options))
            if goal is not None:
                if getattr(self, "toohigh_near_only", False) and _l1_retry is not None:
                    eta = self._l1_pull_eta(grid, res, origin, robot, goal[0])
                    if not self._l1_idle() or not self._l1_relax(evidence, "pull", eta):
                        continue
                    self._l1_proposal = (goal[0], eta)
                return mid, goal[0], goal[1], float(np.linalg.norm(np.asarray(robot) - target))
        if (getattr(self, "toohigh_near_only", False) and ids is None and _l1_retry is None
                and deferred and self._l1_idle() and self._l1_live()):
            # A second pass only for rejected heights, after every normal candidate failed.
            return self._marker_pull(grid, res, origin, robot, _l1_retry=deferred)
        return None

    def _near_marker_in_view(self, mid, now):
        track = self.tracks[mid]
        stamps = track.get("quality_stamps")
        if (track["confirmed"] or track.get("priority_hold_used") or not stamps
                or not 0 <= now - stamps[-1] <= .5):
            return False
        x, y, yaw = self._pose()
        target = self.tf_point(track["quality_points"][-1])
        dx, dy = target[0] - x, target[1] - y
        return (math.hypot(dx, dy) <= 1.9
                and abs(sweep.wrap(math.atan2(dy, dx) - yaw)) <= math.radians(25))

    def _prioritize_marker(self):
        if getattr(self, "_arrival_relook", None) and self._arrival_relook.retry(self):
            return True
        # Preempt exploration only for an observed ID with a reachable viewing pose.
        now = self.now()
        if (not self.marker_pull or self.map_msg is None or self.rec is not None
                or now >= self.started + self.limit or self.perimeter_guard_hold
                or self.pulls.active is not None
                or sum(t["confirmed"] for t in self.tracks.values()) >= self.target_count):
            return False
        busy = self.goal is not None or self.pending
        queued = getattr(self, "_priority_marker", None)
        if busy and queued is not None:
            if now <= queued[1]:
                return True
            self._priority_marker = None
            return False  # allow the action timeout and recovery to run
        if busy and (self.cancel_requested or self.action_kind not in (*NAV_KINDS, "scan", "arrival_face")):
            return False
        if not busy and queued is None and now < self.observe_until:
            return False
        self._priority_marker = None
        eligible = {mid: t for mid, t in self.tracks.items()
                    if not t["confirmed"] and mid != self.excluded_marker_id and mid not in self.too_high_skip}
        if getattr(self, "_arrival_relook", None):
            self._arrival_relook.protect_scan(self, eligible)
        if getattr(self, "track_dead_far_reseed", False) or getattr(self, "toohigh_near_only", False):
            eligible = {mid: t for mid, t in eligible.items() if not self._height_pending(mid, t)}
        if getattr(self, "toohigh_near_only", False):
            eligible = {mid: t for mid, t in eligible.items() if (mid, "skip") not in self._l1_relaxed}
        if queued is not None and now <= queued[1]:
            candidates = [queued[0]] if queued[0] in eligible else []
        else:
            candidates = []
            for mid, track in eligible.items():
                recent = sorted({s for s in track["stamps"] if 0 <= now - s <= 2.})
                quality = track["quality_stamps"]
                if (quality and 0 <= now - quality[-1] <= 2.) or (
                        len(recent) >= 3 and recent[-1] - recent[0] >= .8):
                    candidates.append(mid)
            candidates.sort(key=lambda mid: (not self.tracks[mid]["quality_points"],
                                             -self.tracks[mid]["stamps"][-1], mid))
        candidates = [mid for mid in candidates if not v13._check_confirmed_alias(self, mid)]
        if not candidates or (queued is None and now < getattr(self, "_next_marker_check", 0.0)):
            return False
        self._next_marker_check = now + .5
        try:
            near = next((mid for mid in candidates if self._near_marker_in_view(mid, now)), None)
            if near is None:
                grid, res, origin = self.grid_info()
                robot = self.robot()
                pull = self._marker_pull(grid, res, origin, robot, ids=candidates)
                if pull is None:
                    return False
                mid, xy, _, _ = pull
                if not busy and _direct_inspection_ready(self, mid, grid, res, origin, robot, now):
                    self._priority_marker = None
                    self.pull_choice = None
                    return False
            else:
                mid = near
        except TransformException:
            return False
        self.sweep_queue.clear()
        if busy:
            self._priority_marker = (mid, now + 6.)
            self.plan.update(goal=dict(kind="marker_pending", id=mid), waypoints=[],
                             scan_sectors=[], scan_skipped=False)
            self._publish_plan()
            self.event("marker_priority_cancel", id=mid, interrupted=self.action_kind)
            self.step_left = 0.
            if self.step_timer is not None and self.goal is None:
                self._next_step()
            else:
                DemoAutopilot._mark_compact_lookback_turn_cancel(self, "marker_priority")
                self.cancel()
            return True
        self._end_furniture_dwell("marker_priority")
        self._end_perimeter_dwell(now, "marker_priority")
        self.perimeter_choice = self.furniture_choice = None
        self._nflb_choice = None
        if self.surface_route is not None:
            self.surface_route.choice = None
        if near is not None:
            self.tracks[mid]["priority_hold_used"] = True
            self.observe_until = max(self.observe_until, now + 2.)
            self.need_scan = self.force_scan
            self.plan.update(goal=dict(kind="marker_observe", id=mid), waypoints=[], scan_sectors=[])
            self._publish_plan()
            self.event("marker_priority_dwell", id=mid, seconds=2., reason="visible_in_place")
            return True
        self.pull_choice = pull
        self.navigate(xy, 0., "explore")
        return True

    def camera_info(self, msg):
        super().camera_info(msg)
        self.camera_height_px = int(msg.height) or None
        self.camera_width_px = int(msg.width) or None
        self.incidence.set_fx(msg.k[0])
        if self.size_agnostic or self.seen_size_m:
            if self.seen_size_m:
                self.incidence.size = self.seen_size_m
                self.seen_edge = self.incidence.min_edge_px = self.seen_edge or 22.
            far = self.incidence.fx * (self.seen_size_m or self.size_min) / self.seen_edge
            if self.seen_size_m and self.readable_range != far:
                self.event('seen_size_range', size_m=self.seen_size_m, fx=self.incidence.fx, far_m=far)
            self.seen_range = self.readable_range = self.visibility.max_range = far
        if getattr(self, "tiers", None):
            wide = self.tiers
            wide.inc.set_fx(msg.k[0])
            if self.seen_edge > 0 and wide.inc.min_edge_px <= 0:
                wide.inc.min_edge_px = self.seen_edge
            if getattr(self, "tier1_seen_size_m", 0.) > 0.:
                wide.inc.size = self.tier1_seen_size_m
            if self.size_agnostic and wide.inc.min_edge_px > 0:
                wide.big.max_range = wide.inc.fx * self.size_min / wide.inc.min_edge_px
            elif (bool(getattr(self, "tier1_match_camera_range", False))
                  and wide.inc.fx > 0. and wide.inc.min_edge_px > 0.):
                t1_size = float(getattr(self, "tier1_seen_size_m", 0.) or self.seen_size_m or self.size_min)
                t1_far = wide.inc.fx * t1_size / wide.inc.min_edge_px
                wide.big.max_range = max(t1_far, float(getattr(self.visibility, "max_range", 0.) or 0.))

    # --- viewpoint bookkeeping: undeliverable cells and the real camera FOV --------------------
    def _install_view_bookkeeping(self):
        vis = self.visibility
        novel_before = vis.novel_mask

        def novel_mask(points):
            m = novel_before(points)
            if self.view_exhausted and len(points):
                keys = np.floor(np.asarray(points, float)[:, :2] / vis.cell_size).astype(int)
                m = m & ~np.fromiter(((int(a), int(b)) in self.view_exhausted for a, b in keys), bool, len(keys))
            return m

        def scan_angle(grid, res, origin, robot, yaw):
            if getattr(self,'scan_policy',None) == 'sector':
                return 2*math.pi, -1  # sector controller plans every non-initial request in send()
            if getattr(self, 'minimal_arc_scan_enabled', False):
                from hub_sweep import minimal_arc_scan
                first_turn, sweep_delta, total_turn, n_novel = minimal_arc_scan(
                    vis, grid, res, origin, robot, yaw, self.scan_half_fov(), margin_rad=0.04,
                )
                if n_novel == 0 or total_turn < 0.08:
                    return 0.0, n_novel
                if abs(sweep_delta) < 0.05:
                    return first_turn, n_novel
                sign = sweep_delta if abs(sweep_delta) > 0.05 else first_turn
                return math.copysign(min(total_turn + 0.10, 2 * math.pi), sign), n_novel
            # v13 VisibilityPlanner.scan_angle with the camera half-FOV as a parameter
            angles, points = vis.surfaces(grid, res, origin, robot)
            angles = angles[vis.novel_mask(points)]
            if not len(angles):
                return 0., 0
            half_fov = self.scan_half_fov()
            relative = (angles - yaw + math.pi) % (2 * math.pi) - math.pi
            outside = np.abs(relative) > half_fov
            if not outside.any():
                return 0., int(len(angles))
            forward = float(np.max((relative[outside] - half_fov) % (2 * math.pi)))
            backward = float(np.max((-relative[outside] - half_fov) % (2 * math.pi)))
            turn = forward if forward <= backward else -backward
            return math.copysign(min(abs(turn) + .15, 2 * math.pi), turn), int(len(angles))

        vis.novel_mask = novel_mask
        vis.scan_angle = scan_angle

    # --- face-aware seen memory -------------------------------------------------------------------
    def _face_sector(self, pts, viewer, inc=None):
        """Sector (0..face_bins-1) of the face each point belongs to, as seen from `viewer`."""
        pts = np.atleast_2d(np.asarray(pts, float))[:, :2]
        v = np.asarray(viewer, float)[:2] - pts
        inc_obj = self.incidence if inc is None else inc
        n, known = inc_obj.normals(pts)
        side = np.sign(n[:, 0] * v[:, 0] + n[:, 1] * v[:, 1])
        side[side == 0] = 1.0
        face = np.where(known[:, None], n * side[:, None], v)
        ang = np.arctan2(face[:, 1], face[:, 0])
        b = self.face_bins
        return np.floor(ang / (2 * math.pi) * b + 0.5).astype(int) % b

    def _face_observe(self, points, viewer, seen_face=None, inc=None):
        pts = np.atleast_2d(np.asarray(points, float))[:, :2]
        keys = np.floor(pts / self.visibility.cell_size).astype(int)
        if viewer is None:
            bits = np.full(len(pts), (1 << self.face_bins) - 1, dtype=np.int64)
        else:
            bits = np.left_shift(1, self._face_sector(pts, viewer, inc=inc)).astype(np.int64)
        rows = np.unique(np.c_[keys, bits], axis=0)
        sf = self.seen_face if seen_face is None else seen_face
        for kx, ky, bit in rows.tolist():
            sf[(kx, ky)] = sf.get((kx, ky), 0) | bit

    def _face_novel(self, points, viewer, seen_face=None, inc=None):
        pts = np.atleast_2d(np.asarray(points, float))[:, :2]
        if not len(pts):
            return np.zeros(0, bool)
        b = self.face_bins
        sec = self._face_sector(pts, viewer, inc=inc)
        tol = [(1 << ((k - 1) % b)) | (1 << k) | (1 << ((k + 1) % b)) for k in range(b)]
        keys = np.floor(pts / self.visibility.cell_size).astype(int).tolist()
        sf = self.seen_face if seen_face is None else seen_face
        ex = self.view_exhausted
        out = np.ones(len(pts), bool)
        strict = getattr(self, "face_strict_neighbors", False)
        exact_self = getattr(self, "face_exact_self", False)
        for i, ((x, y), k) in enumerate(zip(keys, sec.tolist())):
            if (x, y) in ex:
                out[i] = False
                continue
            exact = 1 << k
            m = exact if exact_self else tol[k]
            if strict or exact_self:
                if (sf.get((x, y), 0) & m) or any(
                    sf.get((x + dx, y + dy), 0) & exact
                    for dx in (-1, 0, 1) for dy in (-1, 0, 1) if dx or dy
                ):
                    out[i] = False
            elif any(sf.get((x + dx, y + dy), 0) & m for dx in (-1, 0, 1) for dy in (-1, 0, 1)):
                out[i] = False
        return out

    def _install_face_seen(self, vis=None, seen_face=None, inc=None):
        vis = self.visibility if vis is None else vis
        surfaces_before, novel_before = vis.surfaces, vis.novel_mask
        last_attr = "_face_last_t1" if seen_face is not None else "_face_last"

        def surfaces_face(grid, res, origin, robot):
            angles, pts = surfaces_before(grid, res, origin, robot)
            setattr(self, last_attr, (pts, (float(robot[0]), float(robot[1]))))
            return angles, pts

        def novel_face(points):
            last = getattr(self, last_attr, None)
            if self.face_bins <= 0 or last is None or points is not last[0]:
                return novel_before(points)      # off, or points not from surfaces(): v13 cell rule
            return self._face_novel(points, last[1], seen_face=seen_face, inc=inc)

        vis.surfaces = surfaces_face
        vis.novel_mask = novel_face

    def seen_min_distance(self, size=0.19, margin_px=6.0):
        """Camera distance from which markers centred anywhere in `seen_heights` are fully in frame."""
        if getattr(self,"size_agnostic",False):
            size = self.size_max
        elif self.face_views:
            return self._band(1.)[0]
        if self.incidence.min_edge_px <= 0 or self.seen_min_param == 0:
            return 0.0
        if self.seen_min_param > 0:
            return self.seen_min_param
        k = self.camera_k
        if k is None or not self.camera_height_px:
            return math.inf  # cannot mark surfaces readable without calibration
        fy, cy = float(k[1, 1]), float(k[1, 2])
        img_h = float(self.camera_height_px)
        tan_up, tan_down = (cy - margin_px) / fy, (img_h - cy - margin_px) / fy
        lo, hi = self.seen_heights
        top = max(hi + 0.55 * size - CAM_Z, 0.0)
        bottom = max(CAM_Z - (lo - 0.55 * size), 0.0)
        return max(top / tan_up, bottom / tan_down)

    def _novel_min_distance(self):
        explicit = float(getattr(self, "novel_min_distance", -1.0))
        if explicit >= 0.0:
            return explicit
        dmin = self.seen_min_distance()
        if getattr(self, "face_views", False) or float(getattr(self, "seen_min_param", -1.0)) >= 0.0:
            return dmin
        return max(1.71, dmin)

    def scan_half_fov(self):
        if self.scan_fov_param > 0:
            return math.radians(self.scan_fov_param)
        if self.scan_fov_param == 0 or self.camera_k is None:
            return math.radians(38.0)                              # v13
        fx, cx = float(self.camera_k[0, 0]), float(self.camera_k[0, 2])
        width = float(self.camera_width_px or 2 * cx)
        return max(math.atan(min(cx, width - cx) / fx) - math.radians(4.0), math.radians(10.0))

    def event(self, event, **kwargs):
        if getattr(self, "_arrival_relook", None) and event == "scan_skipped":
            self._arrival_relook.discard()
        if getattr(self, "_region_guard", None) and event == "navigate" and self._region_guard.dispatching:
            self._region_guard.deferred_event = kwargs
            return
        if getattr(self, "_far_bearings", None) and event in ("inspection", "target_confirmed", "marker_pull"):
            self._far_bearings.discard(kwargs.get("id"))
        if (event == 'scan' and getattr(self, 'scan_policy', None) == 'sector'
                and (getattr(self, 'perimeter_initial', False) or not self.sweep_initial)):
            return  # actual commands logged by send(), not the legacy request
        if getattr(self, "toohigh_near_only", False) and event == "navigate":
            # v13 emits this before sending. Preserve marker_pull -> navigate
            # order, and emit neither for a withdrawn proposal.
            dispatch = getattr(self, "_l1_dispatch", None)
            if dispatch is not None:
                dispatch["navigate"] = kwargs
                return
        if getattr(self, "stale_far_retrace", False) and event in ("inspection", "marker_pull"):
            # Count dispatched pursuits at the current accepted timestamp.
            mid = kwargs["id"]
            self._stale[mid] = self._stale.get(mid, 0) + 1
        if event == 'inspection':
            # The native planner emits this immediately before sending its approach.
            self._inspection_id = kwargs['id']
            if getattr(self, "_k3", None):
                # A new inspection supersedes even a request for the same ID.
                self._k3.new_inspection()
        if event == 'mac_view_requested':
            self._reset_idle_evidence()
        if event == 'scan_skipped' and self.idle_escapes == 1:
            if kwargs.get('novel_rays') == 0:
                self._idle_zero_scan_at = self.now()
            else:
                self._reset_idle_evidence()
        if event == 'scan_skipped' and hasattr(self,'plan'):
            self.plan.update(scan_sectors=[], scan_skipped=True)
            if getattr(self, "_arrival_relook", None):
                self._arrival_relook.scan_generation += 1
            self._publish_plan()
        if event == "scan_skipped" and getattr(self, "strike_limit", 0) > 0:
            try:
                self._strike_at = np.asarray(self.robot(), float).copy()
            except TransformException:
                pass
        super().event(event, **kwargs)
        if getattr(self, "_arrival_relook", None) and event == "navigate" and getattr(self, "cancel_requested", False):
            self._arrival_relook.cancel_dispatch()
        if getattr(self, "_arrival_relook", None) and event == "navigate":
            # send() runs next. It may not overwrite a request made while this record was written.
            self._arrival_relook.after_navigate_log(self, kwargs.get("kind"))

    def _evaluate_strikes(self, grid_info=None):
        """Cells the planner still offers from the last scan pose were not deliverable from there."""
        at, self._strike_at = self._strike_at, None
        if at is None or self.strike_limit <= 0 or self.finished or (grid_info is None and self.map_msg is None):
            return
        grid, res, origin = grid_info if grid_info is not None else self.grid_info()
        _, pts = self.visibility.surfaces(grid, res, origin, at)
        if not len(pts):
            return
        pts = pts[self.visibility.novel_mask(pts)]
        if not len(pts):
            return
        if getattr(self, "strike_occlusion_guard_enabled", False):
            max_r = float(getattr(self, "strike_max_range_m", 2.15))
            d_at = np.linalg.norm(pts[:, :2] - np.asarray(at, float)[:2], axis=1)
            pts = pts[d_at <= max_r]
            if len(pts) and getattr(getattr(self, "incidence", None), "cos_min", 0.0) > 0.0 and self.incidence.min_edge_px > 0:
                pts = pts[self.incidence.keep(pts[:, :2], at)]
            if not len(pts):
                return
            min_sep_rad = math.radians(max(0.0, float(getattr(self, "strike_min_bearing_sep_deg", 25.0))))
            bearings = np.arctan2(float(at[1]) - pts[:, 1], float(at[0]) - pts[:, 0])
            keys_arr = np.floor(pts[:, :2] / self.visibility.cell_size).astype(int)
            seen_this_scan = {}
            for (kx, ky), b in zip(keys_arr.tolist(), bearings.tolist()):
                seen_this_scan.setdefault((kx, ky), b)
            strike_bearings = getattr(self, "view_strike_bearings", None)
            if strike_bearings is None:
                strike_bearings = {}
                self.view_strike_bearings = strike_bearings
            new = 0
            counted = 0
            for k, b in seen_this_scan.items():
                prev_b = strike_bearings.setdefault(k, [])
                if min_sep_rad > 0.0 and any(abs(math.remainder(b - pb, 2 * math.pi)) < min_sep_rad for pb in prev_b):
                    continue
                prev_b.append(b)
                n = len(prev_b)
                self.view_strikes[k] = n
                counted += 1
                if n >= self.strike_limit and k not in self.view_exhausted:
                    self.view_exhausted.add(k)
                    new += 1
            if counted:
                self.event("view_strikes", x=round(float(at[0]), 2), y=round(float(at[1]), 2), unseen_cells=counted,
                           exhausted_new=new, exhausted_total=len(self.view_exhausted))
            return
        keys = set(map(tuple, np.floor(pts[:, :2] / self.visibility.cell_size).astype(int).tolist()))
        new = 0
        for k in keys:
            n = self.view_strikes.get(k, 0) + 1
            self.view_strikes[k] = n
            if n >= self.strike_limit and k not in self.view_exhausted:
                self.view_exhausted.add(k)
                new += 1
        if keys:
            self.event("view_strikes", x=round(float(at[0]), 2), y=round(float(at[1]), 2), unseen_cells=len(keys),
                       exhausted_new=new, exhausted_total=len(self.view_exhausted))

    # --- local costmap at scan aborts ------------------------------------------------------------
    def _on_local_costmap(self, msg):
        self.local_costmap = msg
        if getattr(self, "_nflb_direct_turn", None) is not None:
            cm_fn = getattr(self, "_nflb_local_costmap_state", None)
            if callable(cm_fn) and cm_fn(self.now()) == "lethal":
                self.sweep_queue.clear()
                self._stop_nflb_direct_turn(aborted=True)
                self.event("nflb_fast_turn_aborted", reason="local_costmap_lethal")

    def _save_scan_abort(self, pose=None):
        """Save the local costmap around the robot when a scan (Nav2 Spin) aborts."""
        self.abort_snapshots += 1
        n = self.abort_snapshots
        rec = {"n": n}
        try:
            pose = pose if pose is not None else self._pose()
        except TransformException:
            pose = None
        if pose is not None:
            rec.update(x=round(float(pose[0]), 3), y=round(float(pose[1]), 3), yaw=round(float(pose[2]), 3))
            if self.map_msg is not None:
                grid, res, origin = self.grid_info()
                a, b = self._clearance_parts(np.array([pose[:2]], float), grid, res, origin)
                rec.update(map_clearance_m=round(float(a[0]), 2),
                           virtual_clearance_m=round(float(b[0]), 2) if np.isfinite(b[0]) else None)
        msg = self.local_costmap
        if msg is not None and pose is not None:
            info, frame = msg.info, msg.header.frame_id
            rx, ry, ryaw = pose
            if frame and frame != "map":
                try:
                    tr = self.tf.lookup_transform(frame, "base_link", rclpy.time.Time()).transform
                    rx, ry, ryaw = tr.translation.x, tr.translation.y, _yaw_from_quat(tr.rotation)
                except TransformException:
                    frame = None
            if frame:
                data = np.asarray(msg.data, np.int16).reshape(info.height, info.width)
                res, ox, oy = float(info.resolution), float(info.origin.position.x), float(info.origin.position.y)
                rows, cols = np.nonzero(data >= 99)                 # 99 inscribed, 100 lethal
                if len(rows):
                    cx, cy = ox + (cols + 0.5) * res, oy + (rows + 0.5) * res
                    d = np.hypot(cx - rx, cy - ry)
                    i = int(np.argmin(d))
                    bearing = (math.atan2(cy[i] - ry, cx[i] - rx) - ryaw + math.pi) % (2 * math.pi) - math.pi
                    rec.update(costmap_min_m=round(float(d[i]), 3), costmap_bearing_deg=round(math.degrees(bearing)),
                               costmap_cells_within_0_35=int((d < 0.35).sum()))
                name = f"scan_abort_{n:02d}.npz"
                try:
                    np.savez_compressed(self.out / name, costmap=data.astype(np.int8), resolution=res,
                                        origin=np.array([ox, oy]), frame=frame, robot=np.array([rx, ry, ryaw]),
                                        map_pose=np.asarray(pose, float))
                    rec["file"] = name
                except (OSError, AttributeError):
                    pass
        self.event("scan_abort_costmap", **rec)
        return rec

    def target_view(self, track):
        """v13 view with the standoff raised so a raised marker stays inside the real image.

        v13 frames with a 30 deg upper half-FOV; the robot's camera has 20.8 deg, so for desk-mounted
        markers (centre 0.64-0.76 m) its 1.3 m viewpoint cut off the top of the marker. Markers whose
        required distance exceeds the 1.75 m cap cannot be confirmed (needs a view <= 1.9 m); they
        are logged once as marker_too_high.
        """
        if getattr(self, "stale_far_retrace", False):
            self._retrace_view = self._retrace_goal = None
        if getattr(self, "track_dead_far_reseed", False) or getattr(self, "toohigh_near_only", False):
            mid = next((k for k, v in self.tracks.items() if v is track), None)
            if self._height_pending(mid, track, inspection=True):
                # v13 continues to the next ID on both busy and idle probes.
                raise TransformException("waiting for marker size and range evidence")
        position, normal, standoff, bearing = super().target_view(track)
        if not self.real_framing and not self.size_agnostic:
            if getattr(self, "stale_far_retrace", False):
                return self._retrace_target(track, position, normal, standoff, bearing)
            return position, normal, standoff, bearing
        size = float(np.median(track["sizes"])) if track["sizes"] else (self.size_max if self.size_agnostic else 0.0)
        new, too_high = framed_standoff(standoff, float(position[2]), size, self.camera_k, self.camera_height_px)
        cap_on = bool(getattr(self, "approach_confirm_range_cap", False))
        min_d = self._approach_min_distance(float(position[2]), size) if cap_on else 0.65
        if cap_on and min_d > 0.65:
            new = min(max(new, min_d), MAX_STANDOFF)
        if self.size_agnostic:
            if self.camera_k is None or not self.camera_height_px: raise TransformException('waiting for camera_info')
            smallest = size if track['sizes'] else self.size_min
            far = self.camera_k[0,0]*smallest/22. - .0596 - .10
            near = framing_distance(float(position[2]),size,self.camera_k,self.camera_height_px)
            if near > min(MAX_STANDOFF,far): raise TransformException('no readable confirmation band')
            new = min(new,far)
        mid = next((k for k, v in self.tracks.items() if v is track), None)     # v13 tracks carry no id
        if too_high and mid not in self._too_high_logged:
            self._too_high_logged.add(mid)
            self.event("marker_too_high", id=mid, height_m=round(float(position[2]), 3), size_m=round(size, 3))
        need = framing_distance(float(position[2]), size, self.camera_k, self.camera_height_px)
        if need is not None and need > MAX_STANDOFF + 0.15 and len(track["points"]) >= 5:
            if getattr(self, "toohigh_near_only", False):
                evidence = self._l1_evidence(mid, track, need, float(position[2]))
                if self._l1_relax(evidence, "skip"):
                    # Preserve the track without letting an inspection probe cancel a goal.
                    if not self._l1_idle():
                        raise TransformException("marker above the confirmable height")
                    if cap_on:
                        self._record_target_framing(position[:2], new, min_d, float(position[2]), size)
                    if getattr(self, "stale_far_retrace", False):
                        return self._retrace_target(track, position, normal, new, bearing)
                    return position, normal, new, bearing
            # Clearly too high (centre ~>0.9 m for 0.19 m): v13 catches TransformException and
            # moves on to the next candidate, so this skips the inspection.
            if mid not in self.too_high_skip:
                self.too_high_skip.add(mid)
                self.event("marker_skipped_too_high", id=mid, height_m=round(float(position[2]), 3),
                           need_m=round(need, 2))
            raise TransformException("marker above the confirmable height")
        if cap_on:
            self._record_target_framing(position[:2], new, min_d, float(position[2]), size)
        if getattr(self, "stale_far_retrace", False):
            return self._retrace_target(track, position, normal, new, bearing)
        return position, normal, new, bearing

    def _retrace_target(self, track, position, normal, standoff, bearing):
        # Keep the original framing and bearing intact for fallback. v13 uses
        # the returned target for yaw as well as for planning the approach.
        ordinary = position, normal, standoff, bearing
        mid = next((k for k, v in self.tracks.items() if v is track), None)
        if (mid is None or track.get("confirmed") or mid in self._retraced
                or self._stale.get(mid, 0) < self.stale_far_attempts
                or not self._far_track(track, self.track_far_m)
                or track.get("last_obs_robot_xy") is None or getattr(self, "map_msg", None) is None
                or not track.get("stamps") or track["stamps"][-1] == track.get("_seed_stamp")):
            return ordinary
        cam = np.asarray(track["last_obs_robot_xy"], dtype=float)
        u = position[:2] - cam
        r = float(np.linalg.norm(u))
        if not math.isfinite(r) or r <= 1e-9:
            return ordinary
        u = u / r
        info = self.grid_info()
        hit = first_occupied_along(*info, cam, u, .5, r) if info is not None else None
        if hit is None:
            return ordinary
        # Keep the preflight cache local to this one target_view -> approach
        # pair, and never reuse LiDAR-only entries on an augmented grid.
        cache = {}
        if self.goal is None and not self.pending:
            wall = np.array([*(cam + hit * u), position[2]])
            direction = np.array([-u[0], -u[1], 0.])
            distance = max(standoff, self.stale_far_standoff_m)
            self.event("p3_retrace", id=mid, state="hit", standoff_m=float(distance))
            # Mirror v13's retry constraints before choosing which target to return.
            opts = {}
            if getattr(self, "approach_bearing_cycle", False) and track.get("approach_views"):
                opts["avoid_points"] = track["approach_views"]
            if (getattr(self, "approach_retry_cap_enabled", False)
                    and self._approach_candidate_state(mid, track, self.now(), mutate=False)[1]):
                opts["strict_view_angle_rad"] = math.radians(float(getattr(self, "approach_retry_min_angle_deg", 30.)))
                opts["view_angle_points"] = track.get("hyp_approach_views") or track["approach_views"]
            if getattr(self, "approach_confirm_range_cap", False):
                size = self._approach_track_size(track)
                if size > 0.:
                    opts.update(target_z=float(position[2]), target_size=size)
                self._record_target_framing(wall[:2], distance, *self._lookup_target_framing(position[:2], standoff))
            robot = self.robot()
            xy = self._retrace_approach(cache, *info, robot, wall[:2], direction[:2], distance, bearing, **opts)
            if xy is not None:
                self._retrace_view = (wall, direction, mid, ordinary, cache)
                return wall, direction, distance, bearing
            self.event("p3_retrace", id=mid, state="rejected_or_blocked")
            # Evaluate the fallback now. v13 consumes the checked cache entry
            # with its actual retry arguments and rechecks the live zones.
            self._retrace_approach(cache, *info, robot, position[:2], normal, standoff, bearing, **opts)
        # Busy reachability and idle fallback apply identical obstacle checks.
        self._retrace_view = (position, normal, None, ordinary, cache)
        return ordinary

    def _retrace_approach(self, cache, grid, res, origin, *args, **kwargs):
        if self.raised is not None:
            grid = self.raised.augment(grid, res, origin, key=self.map_version)
            cache = {}  # raised obstacles may change independently of map_version
        previous, version = self.approach_cache, self._approach_cache_version
        self.approach_cache = cache
        try:
            xy = super().approach(grid, res, origin, *args, **kwargs)
        finally:
            self.approach_cache, self._approach_cache_version = previous, version
        if xy is None or self.blocked.blocks(xy) or not self._allowed(xy)[0]:
            return None
        return xy

    def approach(self, *args, **kwargs):
        """v13 marker viewpoint, rejected only when it lies behind a glass/mirror or bump wall line
        (a viewpoint there would also make v13 cancel a useful frontier goal for nothing).

        Blocked zones do not apply: they are guesses about exploration goals, and v13 returns a
        single best viewpoint, so rejecting it cancels the inspection. Demo-condition SIL start A:
        a bump zone (r 1.96 m) centred 0.48 m from ID 42 hid every viewpoint; 42 was seen 60
        times and never inspected."""
        if getattr(self, "stale_far_retrace", False):
            view = getattr(self, "_retrace_view", None)
            self._retrace_view = self._retrace_goal = None
            matched = (view is not None and len(args) > 5 and args[5] is view[1]
                       and np.shares_memory(args[4], view[0]))
            # Only a P3 wall has a 3-D normal. A copy still gets safety checks,
            # but only the exact target and normal can authorize attribution.
            wall = len(args) > 5 and np.shape(args[5]) == (3,)
            if matched or wall:
                grid, res, origin, robot, target, normal, *rest = args
                cache = view[4] if matched else {}
                xy = self._retrace_approach(cache, grid, res, origin, robot, target,
                                            normal[:2] if wall else normal, *rest, **kwargs)
                if matched and wall:
                    if xy is None:
                        # A zone can change after target_view. Restore v13's yaw
                        # target too, using only our own temporary wall array.
                        self.event("p3_retrace", id=view[2], state="rejected_or_blocked")
                        p, n, s, b = view[3]
                        view[0][:2] = p[:2]
                        return self._retrace_approach(cache, grid, res, origin, robot, p[:2], n, s, b, **kwargs)
                    self._retrace_goal = (xy, view[2])
                return xy
        xy = super().approach(*args, **kwargs)
        if xy is not None and not self._allowed(xy)[0]:
            return None
        return xy

    def _retrace_result(self, xy, sent, proposal=None):
        if (proposal is not None and xy is proposal[0]
                and getattr(self, "_inspection_id", None) == proposal[1]):
            if sent:
                self._retraced.add(proposal[1])
            self.event("p3_retrace", id=proposal[1], state="sent" if sent else "rejected_or_blocked")

    def navigate(self, xy, yaw, kind, *, near_terminal=True, preserve_viewpoint=False, position_only=False):
        if (getattr(self, "_region_guard", None) and not self._region_guard.dispatching
                and kind == "explore" and self._region_guard.proposed == tuple(xy)):
            # Run the unchanged dispatch path once, under proposal ownership
            # until _wrap_send has either handed off the request or vetoed it.
            with self._region_guard.dispatch(self, xy) as eligible:
                if eligible:
                    self.navigate(xy, yaw, kind, near_terminal=near_terminal,
                                  preserve_viewpoint=True, position_only=position_only)
            if eligible and not self._region_guard.sent:
                self._publish_plan()
            return
        if getattr(self, "_k3", None):
            k3_choice, self._k3.decision = self._k3.decision, None
        if getattr(self, "stale_far_retrace", False):
            # Take the proposal once, before any early return or synchronous error.
            proposal = getattr(self, "_retrace_goal", None)
            self._retrace_view = self._retrace_goal = None
        if getattr(self, "toohigh_near_only", False):
            relaxed = getattr(self, "_l1_proposal", None)
            if (kind != "explore" or relaxed is None or self.pull_choice is None
                    or self.pull_choice[1] is not relaxed[0] or not np.allclose(xy, relaxed[0])):
                relaxed = None
            else:
                # v13 appended this proposal to visited before calling navigate.
                # A withdrawn L1 choice must not restart the idle recovery clock.
                eviction = getattr(self, "_l1_eviction", None)
                self._l1_eviction = None
                if eviction is not None and eviction[0] is not relaxed:
                    eviction = None
                visited = eviction[1] if eviction is not None else getattr(self, "visited", None)
                previous = {k: getattr(self, k, None) for k in (
                    "goal_xy", "goal_start_xy", "last_nav", "_idle_zero_scan_at")}
                pairs = tuple(getattr(self, "_idle_pairs", ()))

                def withdraw():
                    self.pull_choice = None
                    if visited and self.visited is visited and (visited[-1] is xy or visited[-1] is relaxed[0]):
                        visited.pop()
                        if eviction is not None:
                            if callable(getattr(visited, "appendleft", None)):
                                visited.appendleft(eviction[2])
                            else:
                                visited.insert(0, eviction[2])
                    for key, value in previous.items():
                        setattr(self, key, value)
                    if hasattr(self, "_idle_pairs"):
                        self._idle_pairs.clear()
                        self._idle_pairs.extend(pairs)

                if not self._l1_idle() or not self._l1_live(relaxed[1]):
                    withdraw()
                    return
        escape = getattr(self, 'bumper_escape', None)
        if escape and escape.hits:
            if not escape.allowed(xy)[0]:
                self.event('bumper_reentry_skipped', kind=kind, xy=list(map(float, xy)))
                if getattr(self, "toohigh_near_only", False) and relaxed is not None:
                    withdraw()
                if getattr(self, "stale_far_retrace", False) and kind == "approach":
                    self._retrace_result(xy, sent=False, proposal=proposal)
                if getattr(self, "_k3", None) and kind == "approach":
                    self._k3.approach_unsent(self)
                return
            # Keep the validated departure point; resume view detours once away.
            preserve_viewpoint = True
        preserve_viewpoint = preserve_viewpoint or position_only
        self._reset_idle_evidence()  # a real choice ends the streak even if dispatch later fails
        transit = getattr(self, 'transit', None)
        if transit is not None:
            transit.plain_leg = False
        if self._strike_at is not None:
            self._evaluate_strikes()          # robot is still at the pose of the last scan
        if (self.fast_escape and not self._allowed(xy)[0]) or (kind == "structure_view" and self.blocked.blocks(xy)) or \
                (kind in ("structure_view", "approach") and not self._allowed(xy)[0]):
            # v13 queues structure views / marker approach points without the candidate filters;
            # SIL start A drove into the mirror for a structure view behind it.
            self.event("goal_skipped", kind=kind, x=float(xy[0]), y=float(xy[1]))
            if getattr(self, "toohigh_near_only", False) and relaxed is not None:
                withdraw()
            if getattr(self, "stale_far_retrace", False) and kind == "approach":
                self._retrace_result(xy, sent=False, proposal=proposal)
            if getattr(self, "_k3", None) and kind == "approach":
                self._k3.approach_unsent(self)
            return
        self.goal_xy = (float(xy[0]), float(xy[1]))
        if getattr(self, "_gv_active", None) is not None:
            self._finish_gv_episode()
        self._frontier_cleared_preempt_handle = None
        self._weave_continuation = False
        self.prog_best, self.prog_t, self.prog_cancelled = None, None, False
        self._prog_hist = deque()
        self.last_nav = self.now()
        checked = self.tiers.consume(self.goal_xy) if getattr(self, "tiers", None) else False
        try:
            self.goal_start_xy = self._pose()[:2]
        except TransformException:
            self.goal_start_xy = None
        leg, self.perimeter_choice = self.perimeter_choice, None
        route = self.surface_route
        if route is not None:
            view, route.choice = route.choice, None
            if kind == "explore" and view is not None and self.goal_xy == view.xy:
                self._undo_visited()
                if getattr(self, 'corner_route', None) is not None:
                    try:
                        valid = route.valid(self,view)
                    except TransformException:
                        valid = False
                    if not valid:
                        self.event('corner_probe_skipped', reason='dispatch_recheck')
                        return
                self.sweep_queue.clear()
                self.face_goal = False
                route.dispatch(view, self.now())
                self.plan.update(goal=dict(x=view.xy[0], y=view.xy[1], yaw=view.yaw, kind="surface_route"),
                                 waypoints=[(*view.xy, view.yaw)], scan_sectors=[], scan_skipped=False)
                self._publish_plan()
                self.event("surface_route_goal", x=view.xy[0], y=view.xy[1], yaw=view.yaw,
                           target=view.target, normal=view.normal, band=view.band, region=view.region,
                           path_m=view.path_m, predicted_s=view.seconds, score=view.score)
                super().navigate(view.xy, view.yaw, "coverage")
                return
        if kind == "explore" and leg is not None and self.goal_xy == leg.xy:
            self._undo_visited()
            self.perimeter_goal = leg
            self.sweep_queue.clear()
            self.face_goal = False
            self.plan.update(goal=dict(x=leg.xy[0], y=leg.xy[1], yaw=leg.yaw, kind="perimeter"),
                             waypoints=[(*leg.xy, leg.yaw)], scan_sectors=[], scan_skipped=False)
            self._publish_plan()
            self.event("perimeter_goal", lap=self.perimeter.lap, role=leg.role, feature=leg.feature,
                       x=leg.xy[0], y=leg.xy[1], yaw=leg.yaw, standoff_m=round(leg.standoff_m, 3),
                       direction={-1: "cw", 0: None, 1: "ccw"}[self.perimeter.direction])
            # Base coverage results and marker pre-emption use this Nav2 action kind.
            super().navigate(leg.xy, leg.yaw, "coverage")
            return
        clb, self.compact_lookback_choice = getattr(self, "compact_lookback_choice", None), None
        if kind == "explore" and clb is not None and np.allclose(clb.xy, xy):
            self._undo_visited()
            if getattr(self, "_region_guard", None) and self._region_guard.reserved(clb.xy):
                self.event("compact_lookback_skipped", mode="head_on_view", reason="reserved_region",
                           x=round(float(clb.xy[0]), 2), y=round(float(clb.xy[1]), 2))
                return
            if self.blocked.blocks(clb.xy) or self._temp_blocked(clb.xy, self.now()):
                self.event("compact_lookback_skipped", mode="head_on_view", reason="blocked_zone",
                           x=round(float(clb.xy[0]), 2), y=round(float(clb.xy[1]), 2))
                return
            self.sweep_queue.clear()
            self.face_goal = False
            self.plan.update(goal=dict(x=clb.xy[0], y=clb.xy[1], yaw=clb.yaw, kind="compact_lookback"),
                             waypoints=[(*clb.xy, clb.yaw)], scan_sectors=[], scan_skipped=False)
            self._publish_plan()
            self.event("compact_lookback", mode="head_on_view",
                       x=round(float(clb.xy[0]), 2), y=round(float(clb.xy[1]), 2),
                       yaw=round(float(clb.yaw), 3),
                       face_x=round(float(clb.face_xy[0]), 2), face_y=round(float(clb.face_xy[1]), 2),
                       face_bin=int(clb.face_bin), dist_m=round(float(clb.dist_m), 2),
                       detour_m=round(float(clb.detour_m), 2),
                       incidence_deg=round(float(clb.incidence_deg), 1),
                       unseen_cells=int(clb.unseen_cells), nav_count=int(self._compact_lookback_nav_count))
            prev_fut = getattr(self, "_req_future", None)
            prev_goal = getattr(self, "goal", None)
            super().navigate(clb.xy, clb.yaw, "coverage")
            req_fut = getattr(self, "_req_future", None)
            cur_goal = getattr(self, "goal", None)
            if req_fut is not prev_fut or cur_goal is not prev_goal:
                self._compact_lookback_nav_req = dict(
                    prop=clb,
                    req_future=req_fut if req_fut is not prev_fut else None,
                    handle=cur_goal if cur_goal is not prev_goal else None,
                    res_future=None,
                )
                self.compact_lookback_goal = clb
            else:
                self._compact_lookback_nav_req = None
                self.compact_lookback_goal = None
            return
        if kind == "explore" and self.pull_choice is not None and np.allclose(self.pull_choice[1], xy):
            mid, goal, left, before = self.pull_choice
            self.pull_choice = None
            track = self.tracks[mid]
            target = self.point_estimate(track)  # Demo tracks are already in map coordinates.
            yaw = math.atan2(target[1] - xy[1], target[0] - xy[0])
            if getattr(self, "toohigh_near_only", False) and relaxed is not None:
                # Stage the display until the Nav2 request clears the final check.
                if not self._l1_idle() or not self._l1_live(relaxed[1]):
                    withdraw()
                    return
                previous_plan = self.plan.copy()
                dispatch = self._l1_dispatch = dict(eta=relaxed[1], sent=False, previous=previous)
                propagating = False
                try:
                    self.plan.update(goal=dict(x=float(xy[0]), y=float(xy[1]), yaw=yaw, kind="marker_priority", id=mid),
                                     waypoints=[(*self.goal_xy, yaw)], scan_sectors=[], scan_skipped=False)
                    self._publish_plan()
                    if not self._l1_idle() or not self._l1_live(relaxed[1]):
                        return
                    # v13 clears the previous approach bindings before planning.
                    previous.update({k: getattr(self, k, None) for k in (
                        "_approach_hypothesis", "_approach_goal_xy", "_approach_confirm_cancelled_handle",
                        "_approach_confirm_cancelled_pending", "_approach_confirm_cancelled_req",
                        "_approach_confirm_cancelled_seq", "_approach_confirm_cancelled_id")})
                    super().navigate(xy, yaw, "coverage")
                except BaseException as exc:
                    # Only consume this proposal's withdrawal, never a client error.
                    if exc is not dispatch.get("expired"):
                        propagating = True
                        raise
                finally:
                    self._l1_dispatch = None
                    if not dispatch["sent"]:
                        withdraw()
                        self.plan.clear()
                        self.plan.update(previous_plan)
                        try:
                            self._publish_plan()
                        except Exception as exc:
                            if not propagating:
                                raise
                            try:
                                self.get_logger().warning(f"L1 plan restoration failed: {type(exc).__name__}")
                            except Exception:
                                pass  # A logging failure must not mask the original error either.
                    else:
                        n = self.pulls.dispatched(mid, xy)
                        self.event("marker_pull", id=mid, x=self.goal_xy[0], y=self.goal_xy[1],
                                   marker_dist_before=round(before, 2), marker_dist_after=round(left, 2), pull=n)
                        if "navigate" in dispatch:
                            self.event("navigate", **dispatch["navigate"])
                return
            n = self.pulls.dispatched(mid, xy)
            self.event("marker_pull", id=mid, x=self.goal_xy[0], y=self.goal_xy[1], marker_dist_before=round(before, 2),
                       marker_dist_after=round(left, 2), pull=n)
            self.plan.update(goal=dict(x=float(xy[0]), y=float(xy[1]), yaw=yaw, kind="marker_priority", id=mid),
                             waypoints=[(*self.goal_xy, yaw)], scan_sectors=[], scan_skipped=False)
            self._publish_plan()
            super().navigate(xy, yaw, "coverage")
            return
        nflb_pose, self._nflb_choice = getattr(self, "_nflb_choice", None), None
        if kind == "explore" and nflb_pose is not None and np.allclose(nflb_pose.xy, xy):
            self._undo_visited()
            if getattr(self, "_region_guard", None) and self._region_guard.reserved(nflb_pose.xy):
                if getattr(self, "_nflb", None) is not None:
                    self._nflb.mark_pose_failed(nflb_pose.xy)
                self.event("nflb_skipped", reason="reserved_region",
                           x=round(float(nflb_pose.xy[0]), 2), y=round(float(nflb_pose.xy[1]), 2))
                return
            if self.blocked.blocks(nflb_pose.xy) or self._temp_blocked(nflb_pose.xy, self.now()):
                if getattr(self, "_nflb", None) is not None:
                    self._nflb.mark_pose_failed(nflb_pose.xy)
                self.event("nflb_skipped", reason="blocked_zone",
                           x=round(float(nflb_pose.xy[0]), 2), y=round(float(nflb_pose.xy[1]), 2))
                return
            # Re-validate continuous goal coordinates against current occupied-cell rectangles
            # (>= 0.34 m edge distance) and raised cells (> 0.35 m metric distance) at dispatch.
            if self.map_msg is not None:
                from nflb_sweep import _known_free_mask, continuous_min_rect_clearance_m

                g_now, r_now, o_now = self.grid_info()
                raised = getattr(self, "raised", None)
                scene_now = raised.augment(g_now, r_now, o_now, key=self.map_version) if raised is not None else g_now
                nflb_mgr = getattr(self, "_nflb", None)
                min_edge = max(0.34, float(getattr(nflb_mgr, "min_view_clr_m", 0.34) or 0.34))
                raised_r = max(0.35, float(getattr(self, "nflb_raised_cancel_radius_m", 0.35) or 0.35))
                gxy_arr = np.asarray(nflb_pose.xy, dtype=np.float64).reshape(1, 2)
                rect_d = float(
                    continuous_min_rect_clearance_m(
                        gxy_arr, _known_free_mask(scene_now), r_now, o_now,
                        search_radius_m=min_edge + float(r_now),
                    )[0]
                )
                near_raised = bool(self._raised_near_metric(gxy_arr, raised_r)[0])
                if rect_d < min_edge - 1e-9 or near_raised:
                    if nflb_mgr is not None:
                        nflb_mgr.mark_pose_failed(nflb_pose.xy)
                    self._add_temp_goal_block(nflb_pose.xy, self.now())
                    self.event("nflb_skipped", reason=("raised_obstacle" if near_raised else "clearance_edge"),
                               x=round(float(nflb_pose.xy[0]), 2), y=round(float(nflb_pose.xy[1]), 2),
                               rect_clr_m=round(rect_d, 4))
                    return
            self.sweep_queue.clear()
            self._nflb_sweep_active = False
            self._nflb_arrival_pending = None
            self._nflb_precomp = None
            if callable(getattr(self, "_cancel_nflb_dwell_timer", None)):
                self._cancel_nflb_dwell_timer()
            if callable(getattr(self, "_stop_nflb_direct_turn", None)):
                self._stop_nflb_direct_turn(aborted=True)
            self.face_goal = False
            self.plan.update(goal=dict(x=nflb_pose.xy[0], y=nflb_pose.xy[1], yaw=nflb_pose.yaw, kind="nflb"),
                             waypoints=[(*nflb_pose.xy, nflb_pose.yaw)], scan_sectors=[], scan_skipped=False)
            self._publish_plan()
            self._nflb_dispatched = int(getattr(self, "_nflb_dispatched", 0)) + 1
            self.event("nflb_goal",
                       x=round(float(nflb_pose.xy[0]), 2), y=round(float(nflb_pose.xy[1]), 2),
                       yaw=round(float(nflb_pose.yaw), 3), tier=int(nflb_pose.tier),
                       patches=int(nflb_pose.patch_count), path_m=round(float(nflb_pose.path_m), 2),
                       tour_left=len(self._nflb.tour) if getattr(self, "_nflb", None) is not None else 0,
                       dispatched=self._nflb_dispatched)
            prev_fut = getattr(self, "_req_future", None)
            prev_goal = getattr(self, "goal", None)
            self._nflb_raised_preempt_handle = None
            nflb_bt = self._resolve_nflb_bt() if callable(getattr(self, "_resolve_nflb_bt", None)) else ""
            nav_kw = {}
            if nflb_bt:
                nav_kw["behavior_tree"] = nflb_bt
            if (bool(getattr(self, "nflb_still_gated_dwell_enabled", False))
                    and math.isfinite(float(nflb_pose.path_m)) and float(nflb_pose.path_m) >= 0.0):
                eff_pm = float(nflb_pose.path_m)
                try:
                    rx_p, ry_p = self._pose()[:2]
                    eff_pm = max(eff_pm, math.hypot(float(nflb_pose.xy[0]) - float(rx_p), float(nflb_pose.xy[1]) - float(ry_p)))
                except (TransformException, AttributeError, ValueError, TypeError):
                    pass
                nav_kw["path_m"] = eff_pm
            if getattr(self, "_k3", None):
                self._k3.dispatch(super().navigate, nflb_pose, self._nflb_dispatched, k3_choice, nav_kw)
            elif nav_kw:
                super().navigate(nflb_pose.xy, nflb_pose.yaw, "coverage", **nav_kw)
            else:
                super().navigate(nflb_pose.xy, nflb_pose.yaw, "coverage")
            req_fut = getattr(self, "_req_future", None)
            cur_goal = getattr(self, "goal", None)
            if req_fut is not prev_fut or cur_goal is not prev_goal:
                self._nflb_nav_req = dict(
                    pose=nflb_pose,
                    req_future=req_fut if req_fut is not prev_fut else None,
                    handle=cur_goal if cur_goal is not prev_goal else None,
                    res_future=None,
                    seq=int(getattr(self, "_goal_seq", 0)),
                )
                self._nflb_goal = nflb_pose
            else:
                self._nflb_nav_req = None
                self._nflb_goal = None
            return
        look, self.furniture_choice = self.furniture_choice, None
        furniture = kind == "explore" and look is not None and tuple(map(float, xy)) == look.xy
        if furniture:
            self._undo_visited()   # the end identity owns deduplication, independent of exploration cells
            self.furniture_goal = look
            if self.batch is None:
                look.record.attempted = True
            yaw, kind = look.yaw, "coverage"
            end = look.record.end
            if end.sensor == "depth_edge": self.furniture_ends.edge_dispatches += 1
            self.event("furniture_end_look", end_id=look.record.id, phase=look.phase,
                       x=end.xy[0], y=end.xy[1], height_m=end.height, sensor=end.sensor,
                       goal_x=look.xy[0], goal_y=look.xy[1], angle_deg=look.angle,
                       path_m=round(look.path_m, 2), extra_sec=round(look.extra_sec, 2),
                       travel_sec=round(look.travel_sec, 2))
        if kind == "approach" and hasattr(self, "_tsp_prev_tour"):
            self._tsp_prev_tour = []
        frontier_streak_bumped = False
        gv_dispatched = False
        prev_gv_consec = None
        if kind == "explore":
            local, self.local_choice = self.local_choice, None
            glob, self.global_choice = self.global_choice, None
            if glob is not None and np.allclose(glob[0], xy):
                self.frontier_streak = 0
                self._frontier_streak_req = None
                if not bool(getattr(self, "global_view_cooldown_from_completion", False)):
                    self._last_global_t = self.now()
                gv_dispatched = True
                kind = "coverage"
                self.event("global_view", x=self.goal_xy[0], y=self.goal_xy[1], path_m=round(glob[1], 2),
                           unseen_cells=glob[2])
            elif local is not None and np.allclose(local[0], xy):
                self.local_streak += 1
                kind = "coverage"
                self.event("local_view", x=self.goal_xy[0], y=self.goal_xy[1], path_m=round(local[1], 2),
                           unseen_cells=local[2], streak=self.local_streak)
            else:
                self.local_streak = 0
                self.frontier_streak += 1
                prev_gv_consec = int(getattr(self, "_gv_consecutive", 0))
                self._gv_consecutive = 0
                frontier_streak_bumped = True
        self._arrival_scan_kind = None
        if getattr(self, "_arrival_relook", None):
            self._arrival_relook.before_navigation(self, kind)
        self.sweep_queue.clear()
        stops = []
        near_seq = None
        if getattr(self, "_far_bearings", None):
            terminal_selected = False
        self.face_goal = False
        picked = self._face_choices.pop(tuple(xy),None) if not preserve_viewpoint and self.face_coverage and not furniture and kind in ('coverage','explore') else None
        if picked:
            self._fc_stats['dispatched'] += 1
            yaw,count,patch = picked
            self.face_goal = True
            self.event('face_coverage', x=float(xy[0]), y=float(xy[1]), yaw=yaw, cells=count, area_m2=count*.15*.70, surface=list(patch))
        if (not preserve_viewpoint and not checked and not picked and not furniture and self.face_views and kind in NAV_KINDS and self.goal_start_xy is not None
                and self.raised is not None and self.camera_k is not None and self.map_msg is not None):
            proposal = self._face_detour(xy)
            if proposal is not None:
                xy, yaw, face, angle = proposal
                self.face_goal = True
                self.goal_xy = tuple(map(float, xy))
                kind = 'coverage'
                if frontier_streak_bumped:
                    self._rollback_frontier_streak(prev_gv_consec=prev_gv_consec)
                    if prev_gv_consec is not None:
                        self._gv_consecutive = prev_gv_consec
                    frontier_streak_bumped = False
                self.event('face_view', x=float(face[0]), y=float(face[1]), angle=angle)
        if not preserve_viewpoint and not (furniture or self.face_goal) and kind in NAV_KINDS and self.goal_start_xy is not None and self.map_msg is not None:
            if self.scan_policy == 'sector' or self.weave:
                grid = self.grid_info()
                half = min(self.scan_half_fov(), math.radians(28))
                if self.scan_policy == 'sector' and kind != 'explore':
                    terminal_input = yaw
                    terminal_rays = self._novel(grid, xy)
                    hs = sweep.headings(terminal_rays, yaw, half)
                    if getattr(self, "scan_order_optimal", False) and len(hs) >= 2:
                        hs = sweep.order_headings(hs[:self._scan_sector_limit()], yaw)
                    yaw = hs[0] if hs else yaw
                    if getattr(self, "_far_bearings", None):
                        terminal_selected = bool(hs)
                drive_by = getattr(self, 'drive_by_mode', 'off') != 'off'
                if self.weave and not drive_by and not checked:
                    stops = sweep.weave(self.goal_start_xy, xy, self.weave_deg,
                        lambda pts: self._weave_safe(grid, pts),
                        lambda x,y,h: int(np.sum(np.abs(sweep.wrap(self._novel(grid, (x,y))-h)) <= half)))
                if near_terminal and not drive_by and self.near_sector is not None and self.scan_policy == 'sector' and kind == 'coverage' and not stops:
                    hs, near_seq = self.near_sector.choose(self, grid, xy, terminal_input, half, terminal_rays, hs, 'terminal')
                    yaw = hs[0] if hs else terminal_input
                    if getattr(self, "_far_bearings", None) and hs:
                        terminal_selected = True
        if (getattr(self, "_far_bearings", None) and (frontier_streak_bumped or gv_dispatched)
                and not (terminal_selected or preserve_viewpoint or checked or stops or near_seq is not None
                         or furniture or self.face_goal or picked)):
            yaw = self._far_bearings.yaw(self, xy, yaw)
        self.plan.update(goal=dict(x=float(xy[0]), y=float(xy[1]), yaw=float(yaw), kind=kind),
                         waypoints=stops+[(float(xy[0]), float(xy[1]), float(yaw))], scan_sectors=[], scan_skipped=False)
        if getattr(self, "_arrival_relook", None):
            self._arrival_relook.navigation_plan(self, kind)
        self._publish_plan()
        if stops:
            route = self.plan['waypoints']
            self.sweep_queue = [(kind, p) for p in route[1:]]
            xy, yaw = route[0][:2], route[0][2]
            self.goal_xy = xy
            self.event('weave_leg', stops=stops)
        if transit is not None:
            transit.plain_leg = not preserve_viewpoint and kind in ('explore', 'coverage') and not (checked or furniture or self.face_goal)
        checked_blocks_transit = checked and not getattr(self, 'transit_allow_checked', False)
        drive_by_transit = (
            getattr(self, 'drive_by_mode', 'off') != 'off'
            and kind == 'coverage'
            and not (checked_blocks_transit or preserve_viewpoint or stops or self.face_goal or furniture)
        )
        plain_frontier = (kind == 'explore'
                          and not (checked_blocks_transit or preserve_viewpoint or stops or self.face_goal or furniture))
        prev_req_fut = getattr(self, "_req_future", None)
        prev_goal = getattr(self, "goal", None)
        if self.transit_tree and (position_only or plain_frontier or drive_by_transit):
            super().navigate(xy, yaw, kind, behavior_tree=self.transit_tree)
        elif near_seq is None:
            super().navigate(xy, yaw, kind)
        else:
            self.near_sector.dispatch = near_seq
            try:
                super().navigate(xy, yaw, kind)
            finally:
                self.near_sector.dispatch = None
        if getattr(self, "stale_far_retrace", False) and kind == "approach":
            # Autopilot.navigate has now returned from send_goal_async. This is
            # dispatch, not Nav2 acceptance. Early returns and previews cost nothing.
            self._retrace_result(xy, sent=True, proposal=proposal)
        if gv_dispatched:
            req_fut = getattr(self, "_req_future", None)
            cur_goal = getattr(self, "goal", None)
            new_req_fut = req_fut if req_fut is not prev_req_fut else None
            new_goal = cur_goal if cur_goal is not prev_goal else None
            if new_req_fut is not None or new_goal is not None:
                self._gv_consecutive = int(getattr(self, "_gv_consecutive", 0)) + 1
                self._gv_guard_frontier_rejects = 0
                self._gv_active = dict(
                    phase="nav",
                    req_future=new_req_fut,
                    handle=new_goal,
                    res_future=None,
                )
            else:
                if bool(getattr(self, "global_view_cooldown_from_completion", False)):
                    self._last_global_t = float(self.now())
                self._gv_active = None
        if frontier_streak_bumped:
            req_fut = getattr(self, "_req_future", None)
            cur_goal = getattr(self, "goal", None)
            new_req_fut = req_fut if req_fut is not prev_req_fut else None
            new_goal = cur_goal if cur_goal is not prev_goal else None
            if new_req_fut is not None or new_goal is not None:
                seq = int(getattr(self, "_frontier_streak_seq", 0)) + 1
                self._frontier_streak_seq = seq
                self._frontier_streak_req = dict(
                    seq=seq,
                    req_future=new_req_fut,
                    handle=new_goal,
                    res_future=None,
                    prev_gv_consec=prev_gv_consec,
                    goal_xy=self.goal_xy,
                )
            else:
                self._frontier_streak_req = None
                self._rollback_frontier_streak(prev_gv_consec=prev_gv_consec)
                if prev_gv_consec is not None:
                    self._gv_consecutive = prev_gv_consec

    def _band(self, cosine):
        k = self.camera_k
        intr = () if k is None else (k[0,0], k[1,1], k[1,2], self.camera_height_px or 2*k[1,2])
        return decode_band(.64, self.size_min, self.size_max, cosine, *intr)

    def _face_detour(self, destination):
        grid, res, origin = self.grid_info()
        scene = self.raised.augment(grid, res, origin, key=self.map_version)
        self.incidence.update(scene, res, origin, key=(self.map_version,self.raised.version))
        robot = np.asarray(self.goal_start_xy)
        faces = self.raised.world_cells()
        if not len(faces):
            return None
        faces = faces[np.linalg.norm(faces-robot,axis=1)<3.5]
        _, idx = np.unique(np.floor(faces/.35),axis=0,return_index=True)
        faces = faces[idx]
        normals, known = self.incidence.normals(faces)
        def clear(x, face):
            line = np.linspace(x,face,max(3,int(math.dist(x,face)/(.5*res))))
            line = line[np.linalg.norm(line-face,axis=1)>.14]
            r,c = _cells(line,res,origin)
            return ((r>=0)&(c>=0)&(r<scene.shape[0])&(c<scene.shape[1])).all() and ((scene[r,c]>=0)&(scene[r,c]<65)).all()
        path = np.linspace(robot,destination,12)
        direction = np.asarray(destination)-robot
        best, cost = None, 2.4
        now = self.now()
        for f,n in zip(faces[known],normals[known]):
            key = tuple(np.floor(f/.5))
            if now-self.face_visits.get(key,-1e5)<120 or not self._face_novel([f],robot)[0]:
                continue
            delta = f-path
            dist = np.linalg.norm(delta, axis=1)
            cos = np.abs(delta @ n)/np.maximum(dist,1e-6)
            ahead = delta @ direction > .85*dist*np.linalg.norm(direction)
            if any(a and c>.90 and self._band(c)[0]<=d<=self._band(c)[1] and clear(p,f)
                   for p,d,c,a in zip(path,dist,cos,ahead)):
                continue
            for xy,yaw,angle in face_viewpoints(f,n,robot,self._band,clear):
                travel = math.dist(robot,xy)
                score = travel+.35*math.dist(xy,destination)+abs(angle)/180
                if score>=cost or not self._weave_safe((grid,res,origin),np.linspace(robot,xy,2+int(travel/.05))):
                    continue
                best,cost = (xy,yaw,f,angle),score
        if best is not None:
            self.face_visits[tuple(np.floor(best[2]/.5))]=now
        return best

    def _publish_plan(self):
        if os.environ.get('TB4_DASH_TELEMETRY') != '0' and self.plan_pub.get_subscription_count():
            self.plan_pub.publish(String(data=json.dumps(self.plan)))

    def _novel(self, grid, xy):
        angles, pts = self.visibility.surfaces(*grid, np.asarray(xy))
        if not len(pts):
            return np.array([])
        ok = self.visibility.novel_mask(pts) & (np.linalg.norm(pts[:,:2]-xy, axis=1) >= self._novel_min_distance())
        return angles[ok]

    def _weave_safe(self, grid, pts):
        return self._weave_path_block(grid, pts) is None

    def _weave_path_block(self, grid, pts):
        """First sample that failed each existing weave gate, for replay diagnostics."""
        m = self.sweep_cost
        if m is None or m.header.frame_id != 'map':
            return {'layer': 'global_costmap', 'cause': 'missing_or_wrong_frame'}
        i, o = m.info, m.info.origin
        cost = np.asarray(m.data).reshape(i.height, i.width)
        cost_origin = (o.position.x, o.position.y, _yaw_from_quat(o.orientation))
        for layer, raster, res, origin, limit in [
            ('map', *grid, 25), ('global_costmap', cost, i.resolution, cost_origin, 65)
        ]:
            r, c = _cells(pts, res, origin)
            inside = (r >= 0) & (r < raster.shape[0]) & (c >= 0) & (c < raster.shape[1])
            if not inside.all():
                index = int(np.flatnonzero(~inside)[0])
                return {'layer': layer, 'cause': 'outside', 'point': list(map(float, pts[index]))}
            values = raster[r, c]
            blocked = (values < 0) | (values >= limit)
            if blocked.any():
                index = int(np.flatnonzero(blocked)[0])
                return {'layer': layer, 'cost': int(values[index]), 'point': list(map(float, pts[index]))}
        mask = self._goal_mask(pts, *grid, max(.32, self.scan_clearance),
                               max(.32, self.virtual_clearance), soft=True)
        if not mask.all():
            index = int(np.flatnonzero(~mask)[0])
            return {'layer': 'goal_mask', 'cause': 'restriction_or_clearance', 'point': list(map(float, pts[index]))}
        return None

    # --- bumps and virtual obstacles ------------------------------------------
    def _on_wired_hazard(self, msg):
        stamp = msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec
        # Both stamps come from Create 3. Wall-clock offsets on the operator VM
        # must not turn an old contact into a fresh one (or hide a live one).
        since_odom = time.monotonic() - self.odom_wall
        robot_now = getattr(self, '_odom_source_s', 0.) + since_odom
        if (stamp <= getattr(self, '_last_wired_bump_ns', 0) or stamp < getattr(self, '_last_clear_ns', 0)
                or not 0 <= since_odom <= .5
                or not -.15 <= robot_now - stamp / 1e9 <= .75):
            return
        if any(int(d.type) == 0 for d in msg.detections):
            self._backup_limited_at = self.now() if hasattr(self, 'now') else time.monotonic()
        if not any(int(d.type) == 1 for d in msg.detections):
            self._last_clear_ns = stamp
            self._pressed_sectors = frozenset()
            return
        self._last_wired_bump_ns = stamp
        self._on_hazard(msg)

    def _on_hazard(self, msg):
        if self.started is None or self.finished or not self.virtual:
            return
        now = self.now()
        if any(int(d.type) == 0 for d in msg.detections):
            self._backup_limited_at = now
        sectors = frozenset(d.header.frame_id for d in msg.detections if int(d.type) == 1)
        escape = getattr(self, 'bumper_escape', None)
        if escape:
            if now >= self.started + self.limit:
                return
            held = sectors == self._pressed_sectors and now - self._bumper_seen <= .75
            self._pressed_sectors, self._bumper_seen = sectors, now
            if not sectors or held:
                return
        elif not sectors or now - self.last_bump < 1.5:
            return
        if escape:
            self._stop_bumper_action('contact')
            self.sweep_queue.clear()
            self._priority_marker = None
            self.step_left = 0.
            if self.step_timer is not None:
                self._next_step()
        if self.batch is not None and self.furniture_goal is not None:
            self.batch.failure(self,self.furniture_goal,"contact")
            if not self.cancel_requested:
                self.cancel()
        try:
            pose = self._pose()
        except TransformException:
            if escape:
                self._unlocated_bump = msg
            return
        self._unlocated_bump = None
        self.last_bump = now
        self._record_bump(msg, pose, now)

    def _record_bump(self, msg, pose, now):
        escape = getattr(self, 'bumper_escape', None)
        x, y, yaw = pose
        pose_source = 'latest'
        if escape and (msg.header.stamp.sec or msg.header.stamp.nanosec):
            try:
                tr = self.tf.lookup_transform('map', 'base_link', rclpy.time.Time.from_msg(msg.header.stamp)).transform
                x, y, yaw = tr.translation.x, tr.translation.y, _yaw_from_quat(tr.rotation)
                pose_source = 'contact_stamp'
            except TransformException:
                pass
        bearing = contact_bearing(msg.detections) if escape else 0.
        contact_yaw = yaw + bearing
        front = None
        try:
            front = json.loads(self.guard_state_raw).get("front") if getattr(self, "guard_state_raw", None) else None
        except (TypeError, ValueError):
            front = None
        if escape and time.monotonic() - getattr(self, "_guard_at", -math.inf) > 1.5:
            front = None
        c, s_ = math.cos(contact_yaw), math.sin(contact_yaw)
        hit = (x + 0.22 * c, y + 0.22 * s_)
        self._last_bump_hit = hit
        if escape:
            escape.update(pose)
            radius = escape.record(hit)
        # LiDAR said the way ahead was open: treat it as a planar invisible wall (mirror/glass).
        open_front = front is None or front > .6
        if escape:
            # A missing or forward-only range does not establish a glass wall at the side.
            open_front = front is not None and front > .6 and abs(bearing) < .10
        half = .6 if open_front else .15
        if self.fast_escape and front is not None and front > 0.6 and open_front:
            if all(math.dist(hit, p) > 0.10 for p in self.blocked.contacts):
                self.blocked.contacts.append(hit)
        seg = [(hit[0] - k * s_, hit[1] + k * c) for k in np.arange(-half, half + 1e-6, 0.05)]
        self.bumps.append(seg)
        self.event("bump", x=hit[0], y=hit[1], lidar_front=front, wall_half_m=half,
                   bearing_deg=round(math.degrees(bearing), 1), pose_source=pose_source,
                   exclusion_m=radius if escape else None)
        if half > 0.3 and self.bump_walls is not None:
            wall = self.bump_walls.add(hit, contact_yaw, occupied=self._occupied, trail=list(self.trail.points),
                                       solid=lambda p: self._occupied(p, outside=False))
            if wall is not None:
                self.event("bump_wall", p0=[round(float(v), 2) for v in wall["p0"]],
                           p1=[round(float(v), 2) for v in wall["p1"]], length_m=round(wall["length"], 2),
                           members=wall["members"])
        if (open_front and self.goal_xy is not None and self.rec is None
                and (not escape or ((self.goal or self.pending) and self.action_kind in (*NAV_KINDS, 'approach')))):
            gx, gy = self.goal_xy
            if math.hypot(gx - x, gy - y) <= 2.0 and (gx - x) * c + (gy - y) * s_ > 0.3:  # nearby goal beyond invisible wall
                r = self.blocked.add(self.goal_xy, "bumped", self.action_kind or "explore",
                                     trail=list(self.trail.points))
                if r:
                    self.event("blocked_zone", x=gx, y=gy, reason="bumped", kind=self.action_kind, radius_m=r)
                    self._publish_blocked()
        self._publish_virtual()
        if self.retrace_enabled and self.rec is None and self.bump_recoveries < 8:
            self._start_recovery("bump", pose, now)

    def _bumper_pressed(self, now):
        return bool(self._pressed_sectors) and now - self._bumper_seen <= .75

    def _stop_bumper_action(self, reason):
        self._send_recovery()
        if self.goal or self.pending:
            self._bumper_cancel_hold = True
            if not self.cancel_requested:
                self.cancel()
        if self.rec is not None:
            self.rec['contact_interrupt'] = reason

    def _check_bumper_path(self, msg):
        escape = self.bumper_escape
        if (not escape.hits or self.finished or self.cancel_requested or not (self.goal or self.pending)
                or self.goal_xy is None or self.action_kind not in (*NAV_KINDS, 'approach', 'recovery')
                or msg.header.frame_id != 'map' or not msg.poses):
            return
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if stamp < self.action_start or not 0 <= self.now() - stamp <= 1.5:
            return
        points = [(p.pose.position.x, p.pose.position.y) for p in msg.poses]
        if math.dist(points[-1], self.goal_xy) > .5:
            return
        try:
            escape.update(self._pose())
        except TransformException:
            return
        if escape.hits and escape.path_conflict(points):
            escape.rejected_goals.add(tuple(self.goal_xy))
            self._stop_bumper_action('path')
            self.sweep_queue.clear()
            self.event('bumper_path_cancelled', kind=self.action_kind, xy=list(self.goal_xy))

    def _surface_route_late_skip(self, view, now):
        """Fix O (flag-gated): skip late-phase outline/surface_route legs with zero expected match."""
        if not bool(getattr(self, "surface_route_skip_late_zero_match", False)):
            return False
        started = getattr(self, "started", None)
        if started is None:
            return False
        late_after = float(getattr(self, "surface_route_late_after_s", 360.0))
        if (float(now) - float(started)) < late_after:
            return False
        score = float(getattr(view, "score", 0.0) or 0.0)
        if score <= 0.0:
            return True
        if int(getattr(self, "face_bins", 0) or 0) > 0:
            face_novel = getattr(self, "_face_novel", None)
            target = getattr(view, "target", None)
            xy = getattr(view, "xy", None)
            if callable(face_novel) and target is not None and xy is not None:
                try:
                    if not bool(face_novel(np.asarray([target[:2]], float), (float(xy[0]), float(xy[1])))[0]):
                        return True
                except Exception:
                    pass
        return False

    def _on_nav_plan(self, msg):
        """Fix D (flag-gated): align explore action_timeout with Nav2's actual planned path length (sim time)."""
        if (not bool(getattr(self, "nav_timeout_from_plan", False))
                or self.finished or self.cancel_requested or not (self.goal or self.pending)
                or self.action_kind != "explore" or self.goal_xy is None
                or msg.header.frame_id != "map" or len(msg.poses) < 2):
            return
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        now = float(self.now())
        if stamp < float(self.action_start) - 0.5 or not (-0.5 <= now - stamp <= 2.0):
            return
        pts = [(float(p.pose.position.x), float(p.pose.position.y)) for p in msg.poses]
        if math.dist(pts[-1], self.goal_xy) > 0.6:
            return
        plan_len = sum(math.hypot(x2 - x1, y2 - y1) for (x1, y1), (x2, y2) in zip(pts, pts[1:]))
        speed = max(0.10, float(getattr(self, "nav_timeout_speed_mps", 0.20)))
        min_s = float(getattr(self, "nav_timeout_min_s", 45.0))
        max_s = float(getattr(self, "nav_timeout_plan_max_s", 120.0))
        if self.started is not None:
            rem = max(min_s, float(self.started) + float(self.limit) - float(self.action_start))
            max_s = min(max_s, rem)
        planned_timeout = float(np.clip(14.0 + plan_len / speed, min_s, max(min_s, max_s)))
        prev = float(getattr(self, "action_timeout", min_s))
        if planned_timeout > prev:
            self.action_timeout = planned_timeout
            if planned_timeout - prev > 1.0:
                self.event(
                    "nav_timeout_plan_adjusted",
                    kind=self.action_kind,
                    plan_length_m=round(plan_len, 2),
                    prev_timeout_s=round(prev, 1),
                    new_timeout_s=round(planned_timeout, 1),
                )

    def _trim_virtual_near_robot(self, pose, near=0.40, radius=0.45):
        """Goals abort at once and a bump-derived virtual wall passes next to the robot: drop the bump /
        bump-wall points within `radius` of it (the wall stays elsewhere; emulated zone/glass walls are
        never trimmed). SIL 2026-11-18: two mirror bumps 8.8 m apart were joined into one wall 0.25 m from
        where the robot stood; 84 goals aborted at once and backing up moved it 0.05-0.3 m (0/3)."""
        xy = np.asarray(pose[:2], float)
        pts = [p[:2] for seg in self.bumps for p in seg]
        if self.bump_walls is not None:
            pts += [p[:2] for p in self.bump_walls.points()]
        if not pts:
            return 0
        d = np.hypot(*(np.asarray(pts, float) - xy).T)
        if float(d.min()) >= near:
            return 0
        far = lambda p: math.hypot(p[0] - xy[0], p[1] - xy[1]) >= radius  # noqa: E731
        before = len(pts)
        self.bumps = [[p for p in seg if far(p)] for seg in self.bumps]
        self.bumps = [seg for seg in self.bumps if seg]
        if self.bump_walls is not None:
            for w in self.bump_walls.walls:
                w["pts"] = [p for p in w["pts"] if far(p)]
        after = sum(len(seg) for seg in self.bumps) + (len(self.bump_walls.points()) if self.bump_walls else 0)
        self.virtual_trims = getattr(self, "virtual_trims", 0) + 1
        self.event("virtual_trim_near_robot", x=round(float(xy[0]), 2), y=round(float(xy[1]), 2),
                   nearest_m=round(float(d.min()), 2), removed=before - after)
        self._publish_virtual()
        return before - after

    def _publish_collision(self):
        try:
            xy = self._pose()[:2]
        except TransformException:
            self._collision.expire(self.now())
            pts = np.empty((0,3), np.float32)
            self._collision.published = 0
            self._collision.max_age = 0.
        else:
            pts = self._collision.snapshot(self.now(), xy, self._collision_radius)
        h = Header(frame_id='map', stamp=self.get_clock().now().to_msg())
        self._collision_pub.publish(point_cloud2.create_cloud_xyz32(h, pts))

    def _collision_stats(self):
        c = self._collision
        self.event('raised_costmap_stats', cells_published=c.published, added=c.added,
                   expired=c.expired, cleared=c.cleared, evicted=getattr(c, 'evicted', 0),
                   max_age_s=round(c.max_age, 3))

    def _virtual_timer_tick(self):
        """Existing 1 Hz steady timer: the virtual-obstacle publish first, then the v11a.13 F1r audit flush.
        Direct `_publish_virtual` calls (contact / obstacle cleanup) never do audit I/O."""
        self._publish_virtual()
        self._flush_nflb_f1_events()
        if getattr(self, "_k3", None):
            self._k3.flush(self.out)
        if getattr(self, "_mac_preview", None):
            self._mac_preview.tick(self)

    def _publish_virtual(self):
        if not self.virtual:
            return
        pts = [(float(p[0]), float(p[1]), 0.1) for seg in self.bumps for p in seg]
        escape = getattr(self, 'bumper_escape', None)
        if escape:
            pts += [(x, y, .1) for x, y in escape.hits]
        pts += [(float(p[0]), float(p[1]), 0.1) for p in self.room_ring_pts]
        if self.bump_walls is not None:
            pts += [(float(p[0]), float(p[1]), 0.1) for p in self.bump_walls.points()]
        h = Header()
        h.frame_id = "map"
        h.stamp = self.get_clock().now().to_msg()
        self.virtual_pub.publish(point_cloud2.create_cloud_xyz32(h, pts or [(0.0, 0.0, -5.0)]))

    def _occupied(self, xy, outside=True):
        """Live SLAM map: a solid obstacle (>= 3 occupied cells in the 3x3 block) or outside the map.

        Single occupied cells on a mirror/glass line (reflections, noise) must not stop a
        bump wall from extending: SIL start A stopped at one at 1.1 m and the robot hit the
        same mirror 2.7 m further along.
        """
        if self.map_msg is None:
            return outside
        grid, res, origin = self.grid_info()
        r, c = world_to_cell(np.asarray(xy, float), res, origin)
        if not (1 <= r < grid.shape[0] - 1 and 1 <= c < grid.shape[1] - 1):
            return outside
        return int((grid[r - 1:r + 2, c - 1:c + 2] >= 65).sum()) >= 3

    # --- no progress towards the goal / nothing to do ---------------------------
    def _watch_progress(self, pose, now):
        if (self.progress_timeout <= 0 or not (self.goal or self.pending) or self.action_kind not in NAV_KINDS
                or self.goal_xy is None or self.prog_cancelled):
            return
        hist = getattr(self, "_prog_hist", None)
        if hist is None:
            hist = self._prog_hist = deque()
        if self.prog_best is None:
            hist.clear()
        if not hist or now - hist[-1][0] >= 0.5:
            hist.append((now, float(pose[0]), float(pose[1])))
        while len(hist) > 1 and now - hist[1][0] >= 10.0:
            hist.popleft()
        d = math.dist(pose[:2], self.goal_xy)
        if self.prog_best is None or d < self.prog_best - self.progress_gain:
            self.prog_best, self.prog_t = d, now
            if (bool(getattr(self, "nav_timeout_from_plan", False))
                    and self.action_kind == "explore"
                    and (now - float(self.action_start)) >= float(self.action_timeout) - 2.0):
                max_s = float(getattr(self, "nav_timeout_plan_max_s", 120.0))
                if self.started is not None:
                    max_s = min(max_s, max(float(self.action_timeout), float(self.started) + float(self.limit) - float(self.action_start)))
                new_t = min(max_s, (now - float(self.action_start)) + 10.0)
                if new_t > float(self.action_timeout):
                    self.action_timeout = new_t
            return
        if (bool(getattr(self, "nav_timeout_from_plan", False))
                and self.action_kind == "explore"
                and (now - float(self.action_start)) >= float(self.action_timeout) - 2.0
                and self.prog_t is not None and (now - self.prog_t) <= min(6.0, 0.5 * self.progress_timeout)):
            net_disp_now = math.hypot(pose[0] - hist[0][1], pose[1] - hist[0][2]) if hist else 0.0
            if net_disp_now >= 0.40:
                max_s = float(getattr(self, "nav_timeout_plan_max_s", 120.0))
                if self.started is not None:
                    max_s = min(max_s, max(float(self.action_timeout), float(self.started) + float(self.limit) - float(self.action_start)))
                new_t = min(max_s, (now - float(self.action_start)) + 10.0)
                if new_t > float(self.action_timeout):
                    self.action_timeout = new_t
        if d > 0.6 and now - self.prog_t > self.progress_timeout:
            span = now - hist[0][0] if hist else 0.0
            net_disp = math.hypot(pose[0] - hist[0][1], pose[1] - hist[0][2]) if hist else 0.0
            recede_cap = float(getattr(self, "progress_strict_recede_m", 0.0))
            receding = recede_cap > 0.0 and d > self.prog_best + recede_cap
            if not receding and span >= 8.0 and net_disp >= 0.80 and now - self.action_start < 2.0 * self.progress_timeout:
                return
            moved = math.dist(pose[:2], self.goal_start_xy) if self.goal_start_xy else 0.0
            try:
                r = self.blocked.add(self.goal_xy, "no_progress", self.action_kind, trail=list(self.trail.points),
                                     progressed=moved >= 0.3, now=now)
            except TypeError:
                r = self.blocked.add(self.goal_xy, "no_progress", self.action_kind, trail=list(self.trail.points),
                                     progressed=moved >= 0.3)
            if callable(getattr(self, "_add_temp_goal_block", None)):
                self._add_temp_goal_block(self.goal_xy, now)
            self.no_progress += 1
            self.event("no_progress_cancel", x=self.goal_xy[0], y=self.goal_xy[1], kind=self.action_kind,
                       dist_m=round(d, 2), best_m=round(self.prog_best, 2), sec=round(now - self.action_start, 1),
                       moved_m=round(moved, 2), radius_m=r)
            if r:
                self._publish_blocked()
            self.stuck.failed()
            self.prog_cancelled = True
            self.cancel()

    def _reset_idle_evidence(self):
        self._idle_pairs.clear()
        self._idle_zero_scan_at = None

    def _idle_evidence_live(self, pose, now):
        wall = time.monotonic()
        if (self.goal or self.pending or self.rec or self.cancel_requested or self.step_timer is not None
                or self.sweep_queue or self.local_views or self.pending_structures or self.perimeter_guard_hold
                or self.furniture_dwell is not None or self.perimeter_dwell is not None or self._glance
                or (self.perimeter is not None and self.perimeter.active)
                or (self.batch is not None and self.batch.started is not None)
                or (self.weak_holder is not None and self.weak_holder.active)
                or (self.transit is not None and self.transit.look)
                or self._arrival_priority() or not self.retrace_enabled or self.recoveries >= self.max_recoveries
                or not 0 <= wall - self.odom_wall < .5 or not 0 <= wall - getattr(self, '_guard_at', -math.inf) < 1.5
                or not (self.odom_v <= .035 and abs(self.odom_w) <= .12) or not all(map(math.isfinite, pose))):
            return False
        if self._idle_pairs and not 0 <= now - self._idle_pairs[-1][0] <= 4.:
            return False
        return all(math.dist(pose[:2], old[:2]) <= .10
                   and abs(math.remainder(pose[2] - old[2], 2 * math.pi)) <= .12
                   for _, old in self._idle_pairs)

    @staticmethod
    def _start_obstacle_edt_m(grid, res, origin, xy, search_m=0.45):
        """Exact Euclidean distance (m) from `xy`'s map cell to the nearest occupied (`>= 65`) cell."""
        try:
            g = np.asarray(grid)
            res_f = float(res)
            if g.ndim != 2 or g.size == 0 or not (math.isfinite(res_f) and res_f > 0.0):
                return None
            r, c = world_to_cell((float(xy[0]), float(xy[1])), res_f, origin)
            h, w = g.shape
            if not (0 <= r < h and 0 <= c < w):
                return None
            if int(g[r, c]) >= 65:
                return 0.0
            pad = max(2, int(math.ceil(max(float(search_m), 0.35) / res_f)) + 2)
            r0, r1 = max(0, r - pad), min(h, r + pad + 1)
            c0, c1 = max(0, c - pad), min(w, c + pad + 1)
            occ = np.argwhere(g[r0:r1, c0:c1] >= 65)
            if not len(occ):
                return float("inf")
            dr = (occ[:, 0] + r0) - r
            dc = (occ[:, 1] + c0) - c
            return float(math.sqrt(float(np.min(dr * dr + dc * dc))) * res_f)
        except Exception:
            return None

    def _pinched_start_edt_m(self, pose):
        """Return obstacle EDT clearance (m) at `pose[:2]` on raised-augmented scene grid (or None)."""
        if pose is None or len(pose) < 2 or not all(map(math.isfinite, pose[:2])):
            return None
        try:
            grid, res, origin = self.grid_info()
        except Exception:
            return None
        raised = getattr(self, "raised", None)
        scene_g = raised.augment(grid, res, origin, key=getattr(self, "map_version", 0)) if raised is not None else grid
        thresh = float(getattr(self, "pinched_start_edt_m", 0.27))
        return self._start_obstacle_edt_m(scene_g, res, origin, pose[:2], search_m=max(0.45, thresh + 0.15))

    def _can_pinched_start_retrace(self, pose, now, *, edt_hint=None):
        """Return start EDT (m) if pinched-start immediate breadcrumb retrace should fire now, else None."""
        if not bool(getattr(self, "pinched_start_retrace_enabled", False)):
            return None
        if (not bool(getattr(self, "retrace_enabled", False))
                or self.goal or self.pending or self.rec or self.finished or self.cancel_requested
                or self.step_timer is not None or self.sweep_queue or self.local_views
                or self.pending_structures or self.perimeter_guard_hold
                or self.furniture_dwell is not None or self.perimeter_dwell is not None or self._glance
                or (self.perimeter is not None and self.perimeter.active)
                or (self.batch is not None and self.batch.started is not None)
                or (self.weak_holder is not None and self.weak_holder.active)
                or (self.transit is not None and self.transit.look)):
            return None
        if self.started is None or now - self.started >= self.limit:
            return None
        if self.recoveries >= self.max_recoveries or self.idle_escapes >= self.idle_max:
            return None
        if self.trail.length() < 0.3:
            return None
        if now - float(getattr(self, "_last_pinched_retrace_t", -1e9)) < 15.0:
            return None
        thresh = float(getattr(self, "pinched_start_edt_m", 0.27))
        edt_m = edt_hint if (edt_hint is not None and math.isfinite(float(edt_hint))) else self._pinched_start_edt_m(pose)
        if edt_m is not None and math.isfinite(float(edt_m)) and float(edt_m) < thresh:
            return float(edt_m)
        return None

    def _watch_idle(self, pose, now, *, empty_plan=False):
        # Only accelerate the already-budgeted second stage, after ordinary zone relaxation.
        # Each sample needs a distinct zero-ray skip followed by an exhausted ordinary planner.
        early = False
        if (self._idle_pairs or self._idle_zero_scan_at is not None) and not self._idle_evidence_live(pose, now):
            self._reset_idle_evidence()
        if empty_plan:
            scan = self._idle_zero_scan_at
            self._idle_zero_scan_at = None
            if (self.idle_escapes != 1 or scan is None or not 0 <= now - scan <= 4.
                    or self.last_nav is None or self.trail.length() < .3):
                self._idle_pairs.clear()
                return
            self._idle_pairs.append((now, tuple(pose)))
            early = (len(self._idle_pairs) == 3 and now - self._idle_pairs[0][0] >= 3.
                     and now - self.last_nav >= 8.)
            if not early:
                return
        if self.idle_sec <= 0 or self.idle_escapes >= self.idle_max:
            return
        if self.last_nav is None or self.goal or self.pending:
            self.last_nav = now
            return
        if not early and now - self.last_nav < self.idle_sec:
            return
        self._reset_idle_evidence()
        self.idle_escapes += 1
        self.last_nav = now
        n = self.idle_escapes
        pinch_thresh = float(getattr(self, "pinched_start_edt_m", 0.27))
        pinched_edt = (
            self._pinched_start_edt_m(pose)
            if (n == 1 and bool(getattr(self, "pinched_start_retrace_enabled", False))
                and now - float(getattr(self, "_last_pinched_retrace_t", -1e9)) >= 15.0)
            else None
        )
        pinched_now = (
            pinched_edt is not None
            and math.isfinite(pinched_edt)
            and pinched_edt < pinch_thresh
            and self.trail.length() >= 0.3
            and self.recoveries < self.max_recoveries
        )
        if ((n == 2 or pinched_now)
                and self.retrace_enabled
                and (self.trail.length() >= 0.3 or getattr(self, "recovery_escape_v2", False))):
            if pinched_now:
                self._last_pinched_retrace_t = now
                self.event("idle_escape", n=n, step="retrace", trigger="pinched_start",
                           start_edt_m=round(pinched_edt, 3))
            else:
                self.event("idle_escape", n=n, step="retrace",
                           **({"trigger": "repeated_empty_plans"} if early else {}))
            self._start_recovery("idle", pose, now)
            return
        keep = ("bumped", "stuck") if n == 1 else ("bumped",)
        preserve_s = float(getattr(self, "idle_relax_preserve_s", 0.0)) if n == 1 else 0.0
        zone_times = getattr(self.blocked, "zone_times", None)
        before = len(self.blocked.zones)
        kept_zones = []
        preserved_recent = 0
        for z in self.blocked.zones:
            if z[2] in keep:
                kept_zones.append(z)
            elif (preserve_s > 0.0 and z[2] in ("no_progress", "timeout")
                  and isinstance(zone_times, dict) and z in zone_times
                  and 0.0 <= now - float(zone_times[z]) < preserve_s):
                kept_zones.append(z)
                preserved_recent += 1
        self.blocked.zones[:] = kept_zones
        if hasattr(self, "_temp_goal_blocks"):
            self._temp_goal_blocks.clear()
        self.visited.clear()
        self.need_scan = self.force_scan = True
        self._publish_blocked()
        extra = dict(preserved_recent=preserved_recent) if preserved_recent else {}
        self.event("idle_escape", n=n, step="relax_zones", kept=list(keep),
                   dropped_zones=before - len(self.blocked.zones), **extra)

    # --- camera blur -----------------------------------------------------------
    def _robot_offline(self, after=ROBOT_OFFLINE_S):
        """True while no /odom has arrived for `after` s of responsive executor time (robot down or
        link lost); a stall in this node's own callbacks does not count (see odom_stale)."""
        offline, self.exec_resume = odom_stale(
            time.monotonic(), getattr(self, "odom_wall", -1.0), getattr(self, "exec_beat", -1.0),
            getattr(self, "exec_resume", -1.0), after)
        return offline

    def _exec_heartbeat(self):
        now = time.monotonic()
        beat = getattr(self, "exec_beat", -1.0)
        gap = now - beat
        tick0 = getattr(self, "_tick_beat0", None)
        burst_gap = (now - tick0) if (tick0 is not None and tick0 > 0) else gap
        if beat > 0 and (gap > EXEC_STALL_S or burst_gap > EXEC_STALL_S):
            self.exec_resume = now
            log_gap = max(gap, burst_gap)
            if (log_gap >= EXEC_STALL_EVENT_S and getattr(self, "started", None) is not None
                    and not getattr(self, "finished", False) and not getattr(self, "_tick_stall_logged", False)):
                self.event("executor_stall", gap_s=round(log_gap, 2))
                if tick0 is not None:
                    self._tick_stall_logged = True
        self.exec_beat = now

    def _update_odom_skew_state(self, stamp_s, now_ros, now_wall):
        """Track monotonic /odom header progression and smoothed cross-host clock offset.

        Independently bounds the cross-host offset to `|stamp - now_ros| <= 0.25 s` (covering
        real-robot Pi-vs-host skew of +66..+110 ms with margin without ever locking onto late
        batches or arbitrary offsets), requires strictly advancing header stamps AND strictly
        advancing host `now_ros` between consecutive samples, and enforces
        `|dt_stamp - dt_recv_ros| <= 0.15 s` and `|offset - smoothed_offset| <= 0.15 s`.
        """
        MAX_FIELD_OFFSET_S = 0.25
        if (stamp_s is None or now_ros is None or not math.isfinite(float(stamp_s))
                or float(stamp_s) <= 0.0 or not math.isfinite(float(now_ros))):
            self._odom_stream_consistent = False
            self._odom_cand_streak = 0
            return
        st_f = float(stamp_s)
        nr_f = float(now_ros)
        nw_f = float(now_wall)
        # Detect ANY host ROS clock rollback (against either last accepted sample or last seen
        # receipt time): clear lock, require >= 2 subsequent strictly-advancing samples on BOTH
        # host ROS and header before rearming (no first-packet shortcut), and NEVER mark the
        # triggering packet fresh.
        prev_recv_ros = getattr(self, "_odom_prev_recv_ros_t", None)
        last_seen_ros = getattr(self, "_odom_last_seen_recv_ros", None)
        rolled_back = (
            (prev_recv_ros is not None and (nr_f - float(prev_recv_ros)) < -1e-6)
            or (last_seen_ros is not None and (nr_f - float(last_seen_ros)) < -1e-6)
        )
        self._odom_last_seen_recv_ros = nr_f
        if rolled_back:
            self._odom_skew_offset_s = None
            self._odom_prev_stamp_s = None
            self._odom_prev_recv_ros_t = None
            self._odom_prev_recv_wall_t = None
            self._odom_ros_last_change_wall = None
            self._odom_ros_last_change_stamp = None
            self._odom_cand_stamp_s = None
            self._odom_cand_recv_ros_t = None
            self._odom_cand_streak = 0
            self._odom_post_reset_rearm = True
            self._odom_rearm_base_nr = nr_f
            self._odom_rearm_base_st = st_f
            self._odom_rearm_streak = 0
            self._odom_stream_consistent = False
            return
        off_now = st_f - nr_f
        # Independently bound real-field offset to +/-0.25 s (rejects late batches and arbitrary
        # future offsets such as -1 s, -4 s, or +2 s before any lock can form).
        if abs(off_now) > MAX_FIELD_OFFSET_S + 1e-9:
            self._odom_stream_consistent = False
            self._odom_cand_streak = 0
            self._odom_cand_stamp_s = None
            self._odom_cand_recv_ros_t = None
            if bool(getattr(self, "_odom_post_reset_rearm", False)):
                self._odom_rearm_streak = 0
                self._odom_rearm_base_nr = nr_f
                self._odom_rearm_base_st = st_f
            return

        # Post-reset/rollback rearm gate: NO first-packet shortcut; require at least 2 subsequent
        # samples with STRICTLY advancing host ROS AND header (and consistent progression) before
        # rearming.
        if bool(getattr(self, "_odom_post_reset_rearm", False)):
            base_nr = getattr(self, "_odom_rearm_base_nr", None)
            base_st = getattr(self, "_odom_rearm_base_st", None)
            if base_nr is not None and base_st is not None:
                r_dt_r = nr_f - float(base_nr)
                r_dt_s = st_f - float(base_st)
                base_off = float(base_st) - float(base_nr)
                base_off_valid = abs(base_off) <= MAX_FIELD_OFFSET_S + 1e-9
                if (r_dt_r > 1e-6 and r_dt_s > 1e-6
                        and abs(r_dt_s - r_dt_r) <= 0.15 + 1e-9
                        and (not base_off_valid or abs(off_now - base_off) <= 0.15 + 1e-9)):
                    streak = int(getattr(self, "_odom_rearm_streak", 0)) + 1
                    self._odom_rearm_base_nr = nr_f
                    self._odom_rearm_base_st = st_f
                    self._odom_rearm_streak = streak
                    if streak >= 2:
                        self._odom_skew_offset_s = (
                            0.5 * (base_off + off_now) if base_off_valid else off_now
                        )
                        self._odom_prev_stamp_s = st_f
                        self._odom_prev_recv_ros_t = nr_f
                        self._odom_prev_recv_wall_t = nw_f
                        self._odom_ros_last_change_wall = nw_f
                        self._odom_ros_last_change_stamp = st_f
                        self._odom_cand_stamp_s = None
                        self._odom_cand_recv_ros_t = None
                        self._odom_cand_streak = 0
                        self._odom_post_reset_rearm = False
                        self._odom_rearm_base_nr = None
                        self._odom_rearm_base_st = None
                        self._odom_rearm_streak = 0
                        self._odom_stream_consistent = True
                        return
                    self._odom_stream_consistent = False
                    return
            self._odom_rearm_base_nr = nr_f
            self._odom_rearm_base_st = st_f
            self._odom_rearm_streak = 0
            self._odom_stream_consistent = False
            return

        prev_stamp = getattr(self, "_odom_prev_stamp_s", None)
        prev_recv_ros = getattr(self, "_odom_prev_recv_ros_t", None)
        off_ema = getattr(self, "_odom_skew_offset_s", None)

        if prev_stamp is not None and prev_recv_ros is not None and off_ema is not None:
            dt_stamp = st_f - float(prev_stamp)
            dt_recv_ros = nr_f - float(prev_recv_ros)
            mono_ok = dt_stamp > 1e-6
            host_adv_ok = dt_recv_ros > 1e-6
            prog_ok = abs(dt_stamp - dt_recv_ros) <= 0.15 + 1e-9
            off_ok = abs(off_now - float(off_ema)) <= 0.15 + 1e-9
            if mono_ok and host_adv_ok and prog_ok and off_ok:
                self._odom_skew_offset_s = 0.85 * float(off_ema) + 0.15 * off_now
                self._odom_ros_last_change_wall = nw_f
                self._odom_ros_last_change_stamp = st_f
                self._odom_prev_stamp_s = st_f
                self._odom_prev_recv_ros_t = nr_f
                self._odom_prev_recv_wall_t = nw_f
                self._odom_cand_stamp_s = None
                self._odom_cand_recv_ros_t = None
                self._odom_cand_streak = 0
                self._odom_stream_consistent = True
                return
            # Inconsistent with locked stream (repeated/backward stamp, offset jump, or frozen host clock).
            self._odom_stream_consistent = False
            # Without real host-clock advancement, never advance candidates or re-lock.
            if not host_adv_ok or not mono_ok:
                self._odom_cand_stamp_s = None
                self._odom_cand_recv_ros_t = None
                self._odom_cand_streak = 0
                return
            # Track candidate only for a genuine sustained one-time clock step within +/-0.25 s
            # (requires 4 consistent intervals with strictly advancing stamps AND host clock).
            c_st = getattr(self, "_odom_cand_stamp_s", None)
            c_nr = getattr(self, "_odom_cand_recv_ros_t", None)
            if c_st is not None and c_nr is not None:
                c_dt_s = st_f - float(c_st)
                c_dt_r = nr_f - float(c_nr)
                c_off = float(c_st) - float(c_nr)
                if (c_dt_s > 1e-6 and c_dt_r > 1e-6
                        and abs(c_dt_s - c_dt_r) <= 0.15 + 1e-9
                        and abs(off_now - c_off) <= 0.15 + 1e-9):
                    streak = int(getattr(self, "_odom_cand_streak", 1)) + 1
                    self._odom_cand_stamp_s = st_f
                    self._odom_cand_recv_ros_t = nr_f
                    self._odom_cand_streak = streak
                    if streak >= 5:
                        self._odom_skew_offset_s = 0.5 * (c_off + off_now)
                        self._odom_prev_stamp_s = st_f
                        self._odom_prev_recv_ros_t = nr_f
                        self._odom_prev_recv_wall_t = nw_f
                        self._odom_ros_last_change_wall = nw_f
                        self._odom_ros_last_change_stamp = st_f
                        self._odom_cand_stamp_s = None
                        self._odom_cand_recv_ros_t = None
                        self._odom_cand_streak = 0
                        self._odom_stream_consistent = True
                    return
            self._odom_cand_stamp_s = st_f
            self._odom_cand_recv_ros_t = nr_f
            self._odom_cand_streak = 1
            return

        # Unlocked initial state (already guaranteed |off_now| <= 0.25 s):
        # (1) If within standard synced window [-0.20, +0.05], lock immediately (100% sim-neutral).
        if -0.20 - 1e-9 <= off_now <= 0.05 + 1e-9:
            self._odom_skew_offset_s = off_now
            self._odom_prev_stamp_s = st_f
            self._odom_prev_recv_ros_t = nr_f
            self._odom_prev_recv_wall_t = nw_f
            self._odom_ros_last_change_wall = nw_f
            self._odom_ros_last_change_stamp = st_f
            self._odom_cand_stamp_s = None
            self._odom_cand_recv_ros_t = None
            self._odom_cand_streak = 0
            self._odom_stream_consistent = True
            return

        # (2) Outside [-0.20, +0.05] but within [-0.25, +0.25] (e.g. Pi leading host by +66..+110 ms):
        # require a second strictly monotonic sample with strictly advancing host clock and
        # |dt_stamp - dt_receipt| <= 0.15 s to prove a genuine steady skewed stream.
        c_st = getattr(self, "_odom_cand_stamp_s", None)
        c_nr = getattr(self, "_odom_cand_recv_ros_t", None)
        if c_st is not None and c_nr is not None:
            c_dt_s = st_f - float(c_st)
            c_dt_r = nr_f - float(c_nr)
            c_off = float(c_st) - float(c_nr)
            if (c_dt_s > 1e-6 and c_dt_r > 1e-6
                    and abs(c_dt_s - c_dt_r) <= 0.15 + 1e-9
                    and abs(off_now - c_off) <= 0.15 + 1e-9):
                self._odom_skew_offset_s = 0.5 * (c_off + off_now)
                self._odom_prev_stamp_s = st_f
                self._odom_prev_recv_ros_t = nr_f
                self._odom_prev_recv_wall_t = nw_f
                self._odom_ros_last_change_wall = nw_f
                self._odom_ros_last_change_stamp = st_f
                self._odom_cand_stamp_s = None
                self._odom_cand_recv_ros_t = None
                self._odom_cand_streak = 0
                self._odom_stream_consistent = True
                return
        self._odom_cand_stamp_s = st_f
        self._odom_cand_recv_ros_t = nr_f
        self._odom_cand_streak = 1
        self._odom_stream_consistent = False

    def _on_odom(self, msg):
        twist = msg.twist.twist
        now_wall = time.monotonic()
        self.odom_w, self.odom_wall = float(twist.angular.z), now_wall
        self._robot_odom_w = self.odom_w
        self.odom_v = math.hypot(twist.linear.x, twist.linear.y)
        self._robot_still_for_fusion = bool(abs(self.odom_w) <= 0.18 and abs(self.odom_v) <= 0.14)
        self._odom_source_s = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        # Record the message's own raw ROS header stamp WITHOUT clamping or restamping to now().
        # Zero, negative, out-of-range nanosec, or malformed stamps are rejected (None) so
        # freshness in _nflb_fresh_odom_sample / _nflb_observe_camera never fabricates stamps.
        try:
            _sec = int(msg.header.stamp.sec)
            _nsec = int(msg.header.stamp.nanosec)
            if _sec >= 0 and 0 <= _nsec < 1_000_000_000 and (_sec > 0 or _nsec > 0):
                self.odom_ros_t = float(_sec) + float(_nsec) * 1e-9
            else:
                self.odom_ros_t = None
        except Exception:
            self.odom_ros_t = None
        try:
            now_ros_recv = float(self.now())
            if not math.isfinite(now_ros_recv):
                now_ros_recv = None
        except Exception:
            now_ros_recv = None
        self._odom_recv_ros_t = now_ros_recv
        self._update_odom_skew_state(self.odom_ros_t, now_ros_recv, now_wall)
        if (getattr(self, 'weak_holder', None) is not None or getattr(self, 'transit', None) is not None
                or self.furniture_end_looks or self.abeam_glance or self.surface_route is not None
                or getattr(self, 'adaptive_speed_limit', False)
                or getattr(self, 'drive_by_mode', 'off') != 'off'):
            if self.batch is not None and self.odom_v > .035:
                self.batch.speeds.append(self.odom_v)
            if abs(self.odom_w) > .12 or self.odom_v > .035:
                stamp = msg.header.stamp
                self.furniture_motion_stamp = stamp.sec + stamp.nanosec * 1e-9 or self.now()
        if getattr(self, "_nflb_arrival_pending", None) is not None:
            tick_arr = getattr(self, "_tick_nflb_arrival_settle", None)
            if callable(tick_arr):
                tick_arr(from_odom=True)
        dt_st = getattr(self, "_nflb_direct_turn", None)
        if dt_st is not None and dt_st.get("phase") == "dwelling":
            tick_dt = getattr(self, "_tick_nflb_direct_turn", None)
            if callable(tick_dt):
                tick_dt(from_odom=True)

    def _observe_raised(self, msg):
        """Depth points 0.30-1.00 m high up to raised_view_range into the raised layer (every 0.4 s)."""
        ts = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if self.raised is None or self.camera_k is None or self.finished:
            return
        raised_due = ts - self.last_raised_depth >= .4
        view_due = (self.furniture_ends is not None and self.started is not None and self.map_msg is not None
                    and ts - self.last_furniture_depth >= .2)
        if not (raised_due or view_due):
            return
        if raised_due:
            self.last_raised_depth = ts
        if view_due:
            self.last_furniture_depth = ts
        try:
            tr = self.tf.lookup_transform("map", msg.header.frame_id, rclpy.time.Time.from_msg(msg.header.stamp)).transform
        except TransformException:
            return
        depth = self.bridge.imgmsg_to_cv2(msg, desired_encoding="passthrough")
        if msg.encoding == "16UC1":
            depth = depth.astype(np.float32) * 0.001
        elif msg.encoding != "32FC1":
            return
        t, q = tr.translation, tr.rotation
        xyz, quaternion = (t.x, t.y, t.z), (q.x, q.y, q.z, q.w)
        from osp_tb4.core import depth_grid
        if not self.camera_height_px or not self.camera_width_px: return
        try:
            _,dk=depth_grid((self.camera_height_px,self.camera_width_px),depth.shape,self.camera_k)
        except ValueError:
            return
        if raised_due:
            stride = max(1, round(dk[0, 0] * .02356))  # fixed angular spacing
            row, col = np.mgrid[stride // 2:depth.shape[0]:stride, stride // 2:depth.shape[1]:stride]
            z = depth[row, col]
            valid = np.isfinite(z) & (z > 0.2) & (z < self.raised_range)
            k = dk
            pts = np.column_stack(((col[valid] - k[0, 2]) * z[valid] / k[0, 0],
                                   (row[valid] - k[1, 2]) * z[valid] / k[1, 1], z[valid]))
            mapped = transform_point(pts, xyz, quaternion)
            self.raised.add(mapped, camera_xy=xyz[:2])
            if self._collision is not None and abs(self.now()-ts) <= .5:
                axes = transform_point(np.eye(3), (0.,0.,0.), quaternion)
                try:
                    pin_robot = self._pose()[:2]
                except TransformException:
                    pin_robot = xyz[:2]
                self._collision.observe(ts, mapped, np.asarray(xyz), axes, depth, dk, self.raised_range, robot=pin_robot)
        if view_due:
            self._observe_furniture(ts, depth, xyz, quaternion, dk)

    def _observe_furniture(self, stamp, depth, xyz, quaternion, dk):
        now = self.now()
        if abs(now - stamp) > .5:
            return
        memory = self.furniture_ends
        still = (time.monotonic() - self.odom_wall < .5
                 and abs(self.odom_w) <= .12 and self.odom_v <= .035)
        if still and now - self.furniture_refresh_at >= 1.:
            memory.refresh(*self.grid_info(), self.raised, self.map_version)
            self.furniture_refresh_at = now
        if not memory.current and self.furniture_dwell is None:
            return
        travelling = self.furniture_goal.record if self.furniture_goal is not None else None
        dwelling = self.furniture_dwell[0] if self.furniture_dwell is not None else None
        if self.furniture_dwell is not None and stamp < self.furniture_dwell[1]:
            travelling, dwelling = dwelling, None   # a pre-arrival frame cannot count for the dwell
        axes = transform_point(np.eye(3), [0., 0., 0.], quaternion)
        for record in memory.observe(stamp, np.asarray(xyz), axes, depth, dk, still,
                                     last_motion=self.furniture_motion_stamp,
                                     travelling=travelling, dwelling=dwelling):
            end = record.end
            self.event("furniture_end_view_completed", end_id=record.id, source=record.completed,
                       x=end.xy[0], y=end.xy[1], height_m=end.height,
                       evidence_sec=round(record.last_stamp - record.first_stamp, 2))

    def observe_depth(self, msg):
        if os.environ.get("TB4_WIRED") == "1":
            stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            if self.now() - stamp > 0.5:
                self.depth_skipped_stale = getattr(self, "depth_skipped_stale", 0) + 1
                return
        fresh = time.monotonic() - self.odom_wall < 0.5
        if self.blur_w > 0 and fresh and abs(self.odom_w) > self.blur_w:
            self.depth_skipped_blur += 1
            return
        try:
            self._observe_raised(msg)
        except Exception as exc:  # noqa: BLE001 - the raised layer must never stop the depth/seen path
            self.get_logger().warn(f"raised layer skipped: {exc}", throttle_duration_sec=10.0)
        if getattr(self, 'corner_route', None) is not None:
            self._corner_depth_header = msg.header
        if self.surface_route is not None:
            stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            self._route_depth_still = (fresh and abs(self.odom_w) < .12 and self.odom_v < .035
                                       and stamp > self.furniture_motion_stamp + .15)
        transit = getattr(self, 'transit', None)
        monitor_depth = transit is not None or getattr(self, 'weak_holder', None) is not None
        if monitor_depth:
            stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            self._transit_stamp = stamp if fresh and 0 <= self.now() - stamp <= .5 else None
            self._transit_still = (abs(self.odom_w) < .12 and self.odom_v < .035
                                   and stamp > self.furniture_motion_stamp + .15)
        if (transit is not None or self.incidence.min_edge_px > 0 or self._faces is not None
                or self.surface_route is not None or getattr(self, "nflb_enabled", False)):
            self._seen_cam_xy = None
            if self.camera_k is not None:
                self.incidence.set_fx(float(self.camera_k[0, 0]))
            try:
                tr = self.tf.lookup_transform("map", msg.header.frame_id,
                                              rclpy.time.Time.from_msg(msg.header.stamp)).transform
                self._seen_cam_xy = (tr.translation.x, tr.translation.y)
                if (transit is not None or self._faces is not None or self.surface_route is not None
                        or getattr(self, "nflb_enabled", False)):
                    q = tr.rotation  # optical +Z projected into map XY
                    self._camera_yaw = math.atan2(2*(q.y*q.z-q.w*q.x),2*(q.x*q.z+q.w*q.y))
            except (TransformException, AttributeError):
                pass        # no camera position: observe_readable keeps the v13 rule for this frame
        if getattr(self, "nflb_enabled", False):
            self._nflb_observe_camera()
        if self.abeam_glance and self._glance and self._glance['phase']=='hold' and fresh and abs(self.odom_w)<.12 and self.odom_v<.035:
            stamp=(msg.header.stamp.sec,msg.header.stamp.nanosec)
            if stamp!=self._glance['stamp'] and stamp[0]+stamp[1]*1e-9>=self._glance['hold']:
                self._glance['frames']+=1;self._glance['stamp']=stamp
        planner_range = self.visibility.max_range
        still = fresh and abs(self.odom_w) < self.still_w
        moving = min(planner_range,self.moving_range) if self.seen_size_m else self.moving_range
        self.visibility.max_range = planner_range if still else moving
        # The inherited callback reads camera_k as its depth pinhole model.
        # ROS executes this node's callbacks serially; restore RGB calibration even on TF errors.
        rgb_k = self.camera_k
        try:
            if msg is not None and rgb_k is not None:
                from osp_tb4.core import depth_grid
                if not self.camera_height_px or not self.camera_width_px: return
                try:
                    _, self.camera_k = depth_grid((self.camera_height_px, self.camera_width_px),
                                                  (msg.height, msg.width), rgb_k)
                except ValueError:
                    return
            if getattr(self, "tiers", None):
                self.tiers.project(self, msg, still, super().observe_depth)
            super().observe_depth(msg)
        finally:
            self.camera_k = rgb_k
            if monitor_depth:
                self._transit_stamp = None
            self.visibility.max_range = planner_range

    def _next_step(self):
        if self.step_timer is not None:
            self.step_timer.cancel()
            self.destroy_timer(self.step_timer)
            self.step_timer = None
        cl_done = False
        if not self.finished and self.rec is None and self.step_left > 0.05:
            cl_done = self._full_scan_closed_loop_step()   # no-op unless a closed-loop full scan is running
        if self.finished or self.rec is not None or self.step_left <= 0.05:
            self._full_scan_cl = None
            self.step_left, self.pending = 0.0, False
            last = getattr(self, "_scan_step_future", None)
            self._scan_step_future = None
            if cl_done and last is not None:
                # v3.3b (Astra P2-6): the closed loop ended the scan one step early. Complete it exactly like the
                # normal last step: replay result() on the last step's (succeeded) Spin future with step_left 0,
                # so need_scan, observed, gv and strike bookkeeping are those of a normal scan end.
                self.result(last)
                return
            if self.rec is not None and getattr(self, "_gv_active", None) is not None and self._gv_active.get("phase") == "scan":
                self._finish_gv_episode()
            else:
                self._maybe_finish_gv_scan()
            return
        goal = Spin.Goal()
        step = min(self.scan_step, self.step_left)
        self.step_left -= step
        goal.target_yaw = float(self.step_sign * step)
        goal.time_allowance.sec = 25
        self._goal_seq = int(getattr(self, "_goal_seq", 0)) + 1
        self._active_goal_handle = None
        self._active_res_future = None
        super().send(self.spin, goal, "scan")      # Autopilot.send (no re-splitting)

    def _full_scan_closed_loop_begin(self, total_rad):
        """A stepped scan starts: arm the closed loop only for a FULL scan (>= 2 pi) with the parameter on."""
        self._full_scan_cl = None
        if not bool(getattr(self, "full_scan_closed_loop", False)) or abs(float(total_rad)) < 2 * math.pi - 0.05:
            return
        try:
            yaw = float(self._pose()[2])
        except TransformException:
            return                                   # no pose: the open-loop steps stay exactly as before
        if not math.isfinite(yaw):
            return
        trim = math.radians(float(getattr(self, "full_scan_trim_deg", 0.0) or 0.0))
        first = min(float(getattr(self, "scan_step", 1.05)), abs(float(total_rad)))
        self._full_scan_cl = dict(target=abs(float(total_rad)) - trim, total=abs(float(total_rad)), prev_yaw=yaw,
                                  turned=0.0, steps=1, commanded=first, last_cmd=first)

    # v3.3b (Astra P2-6): a measured step farther than this from the commanded step is a frozen / jumping yaw
    # (field overshoot ~5 deg = 0.09 rad), and the whole scan never commands more than 2 pi + this.
    FULL_SCAN_CL_TOL = 0.35

    def _full_scan_closed_loop_step(self):
        """Before the next full-scan step: set step_left from the measured yaw turned so far (not the sum of the
        commanded steps), so the per-step Spin overshoot does not accumulate into a re-sweep past the start.

        Returns True only when the closed loop itself ends the scan early (caller completes it like a normal end).
        An abnormal measured step (frozen, reversed or jumping yaw: |measured - commanded| > FULL_SCAN_CL_TOL)
        falls back to the old open-loop remainder for the rest of the scan; the total commanded turn is capped
        at the open-loop total + FULL_SCAN_CL_TOL."""
        st = getattr(self, "_full_scan_cl", None)
        if st is None:
            return False
        try:
            yaw = float(self._pose()[2])
        except TransformException:
            yaw = math.nan
        total = float(st.get("total", st["target"]))
        open_left = max(0.0, total - float(st.get("commanded", 0.0)))
        measured = (float(self.step_sign) * math.remainder(yaw - st["prev_yaw"], 2 * math.pi)
                    if math.isfinite(yaw) else math.nan)
        expected = float(st.get("last_cmd", self.scan_step))
        if not (math.isfinite(measured) and abs(measured - expected) <= self.FULL_SCAN_CL_TOL):
            # Lost pose or abnormal yaw: finish open loop, exactly the remaining commanded steps of the old path.
            self.event("full_scan_closed_loop_fallback", step=int(st["steps"]),
                       reason="no_pose" if not math.isfinite(yaw) else "abnormal_yaw",
                       measured_deg=round(math.degrees(measured), 1) if math.isfinite(measured) else None,
                       expected_deg=round(math.degrees(expected), 1), open_left_deg=round(math.degrees(open_left), 1))
            self._full_scan_cl = None
            self.step_left = open_left
            # v3.3c (Astra P2-6 2nd review): the open-loop remainder can already be <= 0.05 rad (closed-loop steps
            # commanded the whole 2 pi, e.g. 5 steps each 0.03 rad short + 1.05). The scan is then over: complete
            # it like a normal last step (caller replays result()), not as a silent stop with need_scan True.
            return open_left <= 0.05
        st["turned"] += measured
        st["prev_yaw"] = yaw
        cap = total + self.FULL_SCAN_CL_TOL - float(st.get("commanded", 0.0))   # cumulative, not per step
        remaining = min(st["target"] - st["turned"], cap)
        left = remaining if remaining >= 0.12 else 0.0                    # < 7 deg: inside the last dwell's FOV
        self.event("full_scan_closed_loop", step=int(st["steps"]), turned_deg=round(math.degrees(st["turned"]), 1),
                   open_left_deg=round(math.degrees(open_left), 1), left_deg=round(math.degrees(left), 1),
                   trim_deg=float(getattr(self, "full_scan_trim_deg", 0.0) or 0.0))
        st["steps"] += 1
        nxt = min(float(self.scan_step), left)
        st["commanded"] = float(st.get("commanded", 0.0)) + nxt
        st["last_cmd"] = nxt
        self.step_left = left
        return left <= 0.05

    def result(self, future):
        component = getattr(self, 'arrival_component', None)
        if component is not None and component.running and self.action_kind == 'frontier_arrival_component':
            # Only this spin's bound result may release its slot. It retires running before delegation.
            return
        if self._is_stale_result_future(future):
            return
        if getattr(self, "_arrival_relook", None):
            relook_result = self._arrival_relook.owned_result(self, future)
        cur_goal_for_bind = getattr(self, "goal", None)
        prev_active_handle = getattr(self, "_active_goal_handle", None)
        if (getattr(self, "_active_res_future", None) is future
                or (getattr(self, "_active_res_future", None) is None
                    and prev_active_handle is not None
                    and prev_active_handle is cur_goal_for_bind)):
            self._active_res_future = None
            self._active_goal_handle = None
        gv_cur = getattr(self, "_gv_active", None)
        if gv_cur is not None and gv_cur.get("phase") == "scan":
            srf = gv_cur.get("scan_res_future")
            sh = gv_cur.get("scan_handle")
            if (srf is not None and srf is future) or (srf is None and sh is not None and sh is cur_goal_for_bind):
                gv_cur["scan_req_future"] = None
                gv_cur["scan_handle"] = None
                gv_cur["scan_res_future"] = None
        if self.action_kind == "scan" and self.step_left > 0.05 and not self.finished:
            seq0 = getattr(self, "_goal_seq", None)
            step_cancelled = bool(
                getattr(self, "cancel_requested", False)
                or self._spin_cancel_has("_cancelled_spin_handles", cur_goal_for_bind)
                or self._spin_cancel_has("_cancelled_spin_handles", prev_active_handle)
                or self._spin_cancel_has("_cancelled_spin_futures", future)
                or (seq0 is not None and self._spin_cancel_has("_cancelled_spin_seqs", int(seq0), by_identity=False))
            )
            try:
                status = future.result().status
            except Exception:
                status = -1
            if status == 4 and not step_cancelled:
                # Hold still for scan_dwell s (sharp frames), then the next step.
                self.goal, self.pending = None, True
                self._scan_step_future = future       # replayed by _next_step if the closed loop ends early
                self.step_timer = self.create_timer(self.scan_dwell, self._next_step,
                                                    clock=Clock(clock_type=ClockType.STEADY_TIME))
                return
            self.step_left = 0.0
        try:
            reply = future.result()
            status = reply.status
            error_code = getattr(getattr(reply, 'result', None), 'error_code', None)
        except Exception:
            status, error_code = -1, None
        kind, elapsed = self.action_kind, self.now() - self.action_start
        active_goal_handle = getattr(self, "goal", None)
        confirm_cancel_h = getattr(self, "_approach_confirm_cancelled_handle", None)
        confirm_cancel_pending = bool(getattr(self, "_approach_confirm_cancelled_pending", False))
        confirm_cancel_seq = getattr(self, "_approach_confirm_cancelled_seq", None)
        confirm_cancel_id = getattr(self, "_approach_confirm_cancelled_id", None)
        cur_seq = getattr(self, "_goal_seq", None)
        seq_matches = (confirm_cancel_seq is None or cur_seq is None or confirm_cancel_seq == cur_seq)
        confirm_cancelled = (
            kind == "approach"
            and (
                (confirm_cancel_h is not None and active_goal_handle is confirm_cancel_h)
                or (confirm_cancel_pending and active_goal_handle is None and seq_matches)
            )
        )
        if confirm_cancelled or (
            kind == "approach"
            and not confirm_cancel_pending
            and (confirm_cancel_h is None or active_goal_handle is confirm_cancel_h)
        ):
            self._approach_confirm_cancelled_handle = None
            self._approach_confirm_cancelled_pending = False
            self._approach_confirm_cancelled_req = None
            self._approach_confirm_cancelled_seq = None
            self._approach_confirm_cancelled_id = None
        handoff = getattr(self, 'follow_path_handoff', None)
        if (handoff is not None and kind in (*NAV_KINDS, 'approach')
                and status != 4 and not self.finished and not confirm_cancelled):
            handoff.start()
            if handoff.pending:
                self._send_recovery()
        fs_matched = self._pop_frontier_streak_req(future, active_goal_handle, kind)
        fs_prev_gv_consec = getattr(self, "_last_popped_fs_gv_consec", None) if fs_matched else None
        gv_nav_matched = self._pop_gv_nav_req(future, active_goal_handle)
        preempt_handle = getattr(self, "_frontier_cleared_preempt_handle", None)
        preempt_matched = (
            preempt_handle is not None and active_goal_handle is preempt_handle and kind == "explore"
        )
        if preempt_matched or active_goal_handle is None:
            self._frontier_cleared_preempt_handle = None
        preempted_cleared = preempt_matched and status == 5
        nflb_raised_h = getattr(self, "_nflb_raised_preempt_handle", None)
        nflb_raised_matched = (
            nflb_raised_h is not None and active_goal_handle is nflb_raised_h and kind == "coverage"
        )
        if nflb_raised_matched or active_goal_handle is None:
            self._nflb_raised_preempt_handle = None
        reason = BlockedZones.is_failure(kind, status, elapsed, self.action_timeout)
        leg, self.perimeter_goal = self.perimeter_goal, None
        cancelled, initial_scan = self.cancel_requested, self.perimeter_scan
        ending_scan = initial_scan and not self.perimeter.active
        if leg is not None and cancelled and not self.perimeter.active:
            reason = None  # intentional phase handover, even when near the Nav2 deadline
        if preempted_cleared:
            reason = None  # intentional rolling frontier-cleared preemption, never a nav failure
        if nflb_raised_matched:
            reason = None  # intentional raised-obstacle preemption on NFLB pose, never a Nav2 stuck failure
        if confirm_cancelled:
            reason = None  # intentional post-confirm creep cancellation, never a nav failure
        if kind == "recovery" and self.rec is not None:
            self.rec["nav_status"] = status
        if self.prog_cancelled and kind in NAV_KINDS:
            reason = None          # already blocked by _watch_progress
        pose_ok = False
        try:
            pose_xy = self._pose()[:2]
            pose_ok = True
            moved_now = math.dist(pose_xy, self.goal_start_xy) if self.goal_start_xy else 1.0
            dist_to_goal = math.dist(pose_xy, self.goal_xy) if self.goal_xy is not None else 0.0
        except (TransformException, AttributeError):
            moved_now = 1.0
            dist_to_goal = 0.0
        moved_measured = pose_ok and self.goal_start_xy is not None
        no_frontier_progress = (moved_now < 0.5) if moved_measured else (elapsed < 2.0)
        if fs_matched and status != 4 and (preempted_cleared or cancelled or status == 5) and no_frontier_progress:
            self._rollback_frontier_streak(prev_gv_consec=fs_prev_gv_consec)
        offline = self._robot_offline()
        if offline or confirm_cancelled:
            # No odom from the robot (20261120_190613: the robot computer lost power at 8 % battery): every
            # goal aborts at once. That says nothing about the goal or the spot, so no zone and no recovery.
            reason, instant, open_spot_plan_fail = None, False, False
        else:
            spot_blocked = self._robot_spot_blocked(error_code, dist_to_goal=dist_to_goal)
            fast_abort = (
                kind in NAV_KINDS and status == 6 and not self.finished
                and elapsed < 10.0
                and (moved_now < 0.05 or (moved_now < 0.25 and dist_to_goal > 1.0 and spot_blocked))
            )
            open_spot_plan_fail = fast_abort and not spot_blocked
            instant = fast_abort and not open_spot_plan_fail
        marker_view = self.pulls.active
        if getattr(self, "pull_preempt_refund", False):
            preempted = (status == 5 and moved_measured and 0. <= elapsed < self.pull_preempt_s
                         and moved_now < self.pull_preempt_m)
            pull = self.pulls.finished(status, instant or offline, arrived_at=self.now(), preempted=preempted)
        else:
            pull = self.pulls.finished(status, instant or offline, arrived_at=self.now())
        if pull:
            self.event("marker_pull_result", outcome=pull, status=status, instant=instant, robot_offline=offline)
        if instant:
            # Aborted at once without moving: the robot's own spot is the problem (inside lethal
            # cost, e.g. next to a virtual wall), not the goal. No zone; back off after 2 in a row.
            reason = None
            self.instant_aborts += 1
            if self.goal_xy is not None and kind in ("explore", "coverage"):
                self._last_aborted_goal = (float(self.goal_xy[0]), float(self.goal_xy[1]), str(kind), float(self.now()))
            self.event("instant_abort", n=self.instant_aborts, x=self.goal_xy[0] if self.goal_xy else None,
                       y=self.goal_xy[1] if self.goal_xy else None)
            self._start_escape_on_block("instant_abort")
        elif status == 4 or moved_now >= 0.1 or open_spot_plan_fail:
            self.instant_aborts = 0
            if status == 4 and self.goal_xy is not None and kind in ("explore", "coverage"):
                self._last_reached_goal = (float(self.goal_xy[0]), float(self.goal_xy[1]), str(kind), float(self.now()))
        if reason and self.goal_xy is not None and not self.finished:
            if (getattr(self, "_region_guard", None) and marker_view is None
                    and (kind == "explore" or (kind == "coverage" and gv_cur is not None))):
                self._region_guard.failed(self.goal_xy, self.now(), self.failed_goal_cooldown_radius_m)
            if not open_spot_plan_fail:
                self.stuck.failed()
            try:
                moved = math.dist(self._pose()[:2], self.goal_start_xy) if self.goal_start_xy else 0.0
            except TransformException:
                moved = 0.0
            if reason == "nav2_aborted" and error_code in (104, 105, 106, 107) and dist_to_goal > 2.0:
                self._add_temp_goal_block(self.goal_xy, self.now())
                self.event("blocked_zone_skipped", x=self.goal_xy[0], y=self.goal_xy[1],
                           reason="controller_mid_transit", kind=kind, elapsed_sec=round(elapsed, 1),
                           moved_m=round(moved, 2), dist_to_goal_m=round(dist_to_goal, 2),
                           error_code=error_code, radius_m=None, open_spot_plan_fail=False)
            else:
                if self.fast_escape:
                    self.blocked.fail_region(self.goal_xy)
                try:
                    radius = self.blocked.add(self.goal_xy, reason, kind, trail=list(self.trail.points),
                                              progressed=moved >= 0.3, now=self.now())
                except TypeError:
                    radius = self.blocked.add(self.goal_xy, reason, kind, trail=list(self.trail.points),
                                              progressed=moved >= 0.3)
                extra = dict(radial=self.guard_radial) if open_spot_plan_fail else {}
                self.event("blocked_zone" if radius else "blocked_zone_skipped", x=self.goal_xy[0], y=self.goal_xy[1],
                           reason=reason, kind=kind, elapsed_sec=round(elapsed, 1), moved_m=round(moved, 2),
                           radius_m=radius, open_spot_plan_fail=open_spot_plan_fail, **extra)
                if radius:
                    self._publish_blocked()
                else:
                    self._add_temp_goal_block(self.goal_xy, self.now())
        field_mode = getattr(self, 'visits', None) is not None
        inspection_id = getattr(self, '_inspection_id', None) if kind == 'approach' else None
        if inspection_id is None and confirm_cancelled:
            inspection_id = confirm_cancel_id
        self._inspection_id = None
        track_hold = (field_mode and inspection_id is not None and not self.marker_reacquire
                      and ((status == 4 and not cancelled) or confirm_cancelled)
                      and not self.finished and self.rec is None)
        if track_hold:
            previous_hold, previously_forced = self.observe_until, self.force_scan
        spin_goal_cancelled = bool(
            kind == "scan"
            and (
                cancelled
                or self._spin_cancel_has("_cancelled_spin_handles", active_goal_handle)
                or self._spin_cancel_has("_cancelled_spin_handles", prev_active_handle)
                or self._spin_cancel_has("_cancelled_spin_futures", future)
                or (cur_seq is not None and self._spin_cancel_has("_cancelled_spin_seqs", int(cur_seq), by_identity=False))
            )
        )
        if kind == "scan":
            self._spin_cancel_discard("_cancelled_spin_handles", active_goal_handle)
            self._spin_cancel_discard("_cancelled_spin_handles", prev_active_handle)
            self._spin_cancel_discard("_cancelled_spin_futures", future)
            if cur_seq is not None:
                self._spin_cancel_discard("_cancelled_spin_seqs", int(cur_seq), by_identity=False)
        if getattr(self, "_arrival_relook", None):
            self._arrival_relook.completed(self, relook_result, status, cancelled or confirm_cancelled or spin_goal_cancelled)
        _prev_obs_len = len(getattr(self, "observed", ()))
        _suppress_base_scan_obs = bool(
            kind == "scan"
            and (
                spin_goal_cancelled
                or (
                    status == 4
                    and bool(getattr(self, "nflb_settled_arrival_enabled", False))
                )
            )
        )
        _was_still_gated_scan = bool(
            kind == "scan"
            and status == 4
            and not spin_goal_cancelled
            and bool(getattr(self, "nflb_settled_arrival_enabled", False))
            and not self.finished
            and self.rec is None
            and self.started is not None
            and (self.now() - self.started) < self.limit
        )
        super().result(future)
        if _suppress_base_scan_obs and len(self.observed) > _prev_obs_len:
            del self.observed[_prev_obs_len:]
        if preempted_cleared and not self.finished and self.rec is None:
            if not self.force_scan:
                self.need_scan = False
            if self.goal_xy is not None and hasattr(self, "visited"):
                if not self.visited or math.dist(self.visited[-1], self.goal_xy) > 0.05:
                    self.visited.append(np.asarray(self.goal_xy[:2], float))
        if track_hold:
            # The base approach requests two seconds and a forced sweep. Only
            # retire its own hold, and only when the same marker is confirmed.
            self._inspection_done_at = self.now()
            self._inspection_still_since = (
                self._inspection_done_at if bool(getattr(self, '_robot_still_for_fusion', True)) else None
            )
            self._inspection_wait = (
                inspection_id, self.observe_until, previous_hold, previously_forced, float(self.observe_until)
            )
            self.observe_until = max(self.observe_until, previous_hold)
            self._release_confirmed_inspection()
        if marker_view is not None and status == 4 and not cancelled and not self.finished and self.rec is None:
            mid = marker_view[0]
            self.need_scan = self.force_scan
            if not self.tracks[mid]["confirmed"]:
                self.observe_until = max(self.observe_until, self.now() + 2.)
                self.event("marker_priority_dwell", id=mid, seconds=2.)
                if getattr(self, "run_meta_diagnostics_enabled", False) is True and kind != "approach":
                    from autopilot_package import run_policy
                    run_policy.reject_summary(self, mid, "arrival")
        transit = getattr(self, 'transit', None)
        if transit is not None:
            transit.result(self, kind, status, cancelled)
        if getattr(self, 'weak_holder', None) is not None:
            self.weak_holder.result(kind, status, cancelled)
        if getattr(self, 'marker_hints', None) is not None:
            self.marker_hints.result(kind, status, cancelled)
        memory = getattr(self, 'visits', None)
        if memory is not None and kind in ('scan', 'arrival_face') and status == 4 and not cancelled:
            try:
                memory.remember_view(self._pose(), self.now())
            except TransformException:
                pass
        route_view = self._surface_route_result(status, cancelled)
        if (field_mode and status == 6 and not cancelled and not self.finished and not offline
                and self.rec is None and not self.force_scan and self.need_scan
                and kind in ('explore', 'coverage') and marker_view is None
                and not route_view and leg is None and self.furniture_goal is None
                and self._blocked_scan_at_current_pose()):
            # The base result schedules an arrival scan even if travel failed.
            self.need_scan = False
            self.event('scan_deferred', reason='travel_aborted_no_turn_space', kind=kind, moved_m=round(moved_now, 2))
        if route_view and status == 4 and not cancelled and not self.finished and self.rec is None:
            from surface_route import DWELL_S
            dwell_s = min(DWELL_S, float(getattr(self.surface_route, "dwell_cap_s", DWELL_S)))
            self.observe_until = max(self.observe_until, self.now()+dwell_s)
            self.need_scan = self.force_scan
        if kind == 'arrival_face':
            clb_turn_req = self._pop_compact_lookback_result(
                future, active_goal_handle, "turn_in_place", return_req=True,
            )
            if clb_turn_req is not None:
                clb_turn = clb_turn_req["prop"] if isinstance(clb_turn_req, dict) else clb_turn_req
                turn_cancel_cause = (
                    clb_turn_req.get("cancel_cause") if isinstance(clb_turn_req, dict) else None
                )
                if status == 4 and not cancelled:
                    self._compact_lookback_turn_count = int(getattr(self, "_compact_lookback_turn_count", 0)) + 1
                    close_cd = float(getattr(self, "compact_lookback_close_miss_cooldown_s", 0.0) or 0.0)
                    close_miss = False
                    if close_cd > 0.0 and float(getattr(clb_turn, "dist_m", 1.0)) < 0.80 - 1e-6:
                        start_t = float(clb_turn_req.get("start_t", -math.inf)) if isinstance(clb_turn_req, dict) else -math.inf
                        pre_tracks = clb_turn_req.get("pre_tracks") if isinstance(clb_turn_req, dict) else None
                        saw_marker = False
                        for mid, tr in (getattr(self, "tracks", None) or {}).items():
                            if not isinstance(tr, dict):
                                continue
                            stamps = tr.get("stamps") or ()
                            if stamps and float(stamps[-1]) >= start_t:
                                saw_marker = True
                                break
                            if pre_tracks is not None and len(tr.get("points") or ()) > int(pre_tracks.get(mid, 0)):
                                saw_marker = True
                                break
                        close_miss = not saw_marker
                    if close_miss:
                        cd_map = getattr(self, "_compact_lookback_turn_cooldown", None)
                        if cd_map is None:
                            cd_map = {}
                            self._compact_lookback_turn_cooldown = cd_map
                        cd_map[clb_turn.done_key] = float(self.now()) + close_cd
                    else:
                        self._compact_lookback_done.add(clb_turn.done_key)
                elif not cancelled and status != 5:
                    self._compact_lookback_failed.add(clb_turn.done_key)
                elif (bool(getattr(self, "compact_lookback_retire_failed_turn", False))
                      and not getattr(self, "finished", False)
                      and turn_cancel_cause != "marker_priority"):
                    cd_s = float(getattr(self, "compact_lookback_turn_cooldown_s", 0.0) or 0.0)
                    if cd_s > 0.0:
                        cd_map = getattr(self, "_compact_lookback_turn_cooldown", None)
                        if cd_map is None:
                            cd_map = {}
                            self._compact_lookback_turn_cooldown = cd_map
                        cd_map[clb_turn.done_key] = float(self.now()) + cd_s
                    else:
                        self._compact_lookback_failed.add(clb_turn.done_key)
                self.event("compact_lookback_result", mode="turn_in_place", status=status, cancelled=cancelled,
                           cancel_cause=turn_cancel_cause,
                           face_bin=int(clb_turn.face_bin), turn_count=int(getattr(self, "_compact_lookback_turn_count", 0)))
            if (field_mode and status == 6 and not cancelled and not self.finished
                    and self.rec is None and not self.force_scan and self.need_scan
                    and error_code == Spin.Result.COLLISION_AHEAD):
                self.need_scan = False
                self.event('scan_deferred', reason='turn_collision', kind=kind)
            dwell = max(DWELL_MIN,self.scan_dwell) if status == 4 and not self._arrival_priority() else 0.
            self.observe_until = max(self.observe_until,self.now()+dwell)
            if getattr(self, 'visits', None) is not None and dwell > 0 and not cancelled:
                self.need_scan = self.force_scan
                self.event('scan_replaced_by_arrival_view')
            self.event('arrival_face_result',status=status,seconds=elapsed,dwell_s=dwell)
        if kind == "scan":
            self.perimeter_scan = False
        if leg is not None:
            self._perimeter_result(leg, status, cancelled, reason)
        look, self.furniture_goal = self.furniture_goal, None
        if look is not None and kind == "coverage":
            cancelled = cancelled if self.batch is not None else self.cancel_requested
            if self.batch is not None:
                if status == 4 and not cancelled:
                    self.batch.arrived(self,look)
                else:
                    self.batch.failure(self,look,reason or f"nav_status_{status}")
            self.event("furniture_end_result", end_id=look.record.id, status=status, cancelled=cancelled)
            now = self.now()
            if (status == 4 and not cancelled and not self.finished and self.rec is None
                    and now - self.started < self.limit):
                dwell = max(DWELL_MIN, self.scan_dwell)
                self.furniture_dwell = (look.record, now, now + dwell)
                look.record.first_stamp = look.record.last_stamp = -math.inf
                self.observe_until = max(self.observe_until, now + dwell)
                self.need_scan = self.force_scan
                self.event("furniture_end_dwell", end_id=look.record.id, phase="start", requested_sec=dwell)
        clb_goal = self._pop_compact_lookback_result(future, active_goal_handle, "head_on_view")
        if clb_goal is not None:
            if status == 4 and not cancelled and kind == "coverage":
                self._compact_lookback_done.add(clb_goal.done_key)
                self._compact_lookback_nav_count = int(getattr(self, "_compact_lookback_nav_count", 0)) + 1
            elif not cancelled and status != 5:
                # Failed nav attempt: do NOT burn the completed-attempt cap; block the failed face & spot.
                self._compact_lookback_failed.add(clb_goal.done_key)
                self._add_temp_goal_block(clb_goal.xy, self.now())
            self.event("compact_lookback_result", mode="head_on_view", status=status, cancelled=cancelled,
                       face_bin=int(clb_goal.face_bin), x=round(float(clb_goal.xy[0]), 2),
                       y=round(float(clb_goal.xy[1]), 2),
                       nav_count=int(getattr(self, "_compact_lookback_nav_count", 0)))
            if (kind == "coverage" and status == 4 and not cancelled and not self.finished and self.rec is None
                    and self.started is not None and self.now() - self.started < self.limit):
                self.observe_until = max(self.observe_until, self.now() + max(1.0, self.scan_dwell))
                self.need_scan = self.force_scan
        nflb_goal = self._pop_nflb_result(future, active_goal_handle)
        if nflb_goal is not None:
            nflb_mgr = getattr(self, "_nflb", None)
            if status == 4 and not cancelled and kind == "coverage":
                c2_settle_on = bool(getattr(self, "nflb_settled_arrival_enabled", False))
                if nflb_mgr is not None and not c2_settle_on:
                    nflb_mgr.mark_pose_completed(nflb_goal)
                self.event("nflb_result", status=status, cancelled=False, tier=int(nflb_goal.tier),
                           x=round(float(nflb_goal.xy[0]), 2), y=round(float(nflb_goal.xy[1]), 2),
                           tour_left=len(nflb_mgr.tour) if nflb_mgr is not None else 0)
                if (not self.finished and self.rec is None and self.started is not None
                        and self.now() - self.started < self.limit):
                    now_arr = float(self.now())
                    prev_obs_until = float(getattr(self, "observe_until", 0.0))
                    self.need_scan = self.force_scan
                    self._nflb_precomp = None
                    if c2_settle_on:
                        hard_cap_until = now_arr + 2.0
                        self.observe_until = max(prev_obs_until, hard_cap_until)
                        brake = getattr(self, "_brake_velocity", None)
                        if callable(brake):
                            brake()
                        if getattr(self, "recovery_pub", None) is not None and callable(getattr(self, "_send_recovery", None)):
                            try:
                                self._send_recovery(0.0, 0.0)
                            except Exception:
                                pass
                        self.sweep_queue.clear()
                        self._nflb_sweep_active = False
                        self._nflb_arrival_pending = dict(
                            kind="arrival",
                            pose=nflb_goal,
                            arrived_at=now_arr,
                            prev_observe_until=prev_obs_until,
                            hard_cap_until=hard_cap_until,
                            dwell_epoch_t=now_arr,
                            headings_computed=False,
                            settled_at=None,
                            still_start_t=None,
                            still_last_t=None,
                            still_window_s=0.0,
                            is_last_heading=False,
                        )
                        tick_arr = getattr(self, "_tick_nflb_arrival_settle", None)
                        if callable(tick_arr):
                            tick_arr(from_odom=False)
                    else:
                        cap_until = now_arr + max(DWELL_MIN, float(self.scan_dwell))
                        self.observe_until = max(prev_obs_until, cap_until)
                        self._nflb_arrival_pending = None
                        compute_h = getattr(self, "_compute_nflb_arrival_headings", None)
                        if callable(compute_h):
                            compute_h(nflb_goal)
                        if bool(getattr(self, "nflb_still_gated_dwell_enabled", False)):
                            sched_fn = getattr(self, "_schedule_nflb_dwell_dispatch", None)
                            if callable(sched_fn):
                                sched_fn(max(0.01, self.observe_until - now_arr))
            elif nflb_raised_matched:
                self.event("nflb_result", status=status, cancelled=True, failed=True,
                           reason="raised_obstacle", tier=int(nflb_goal.tier),
                           x=round(float(nflb_goal.xy[0]), 2), y=round(float(nflb_goal.xy[1]), 2))
            elif (not cancelled) or bool(getattr(self, "prog_cancelled", False)):
                if nflb_mgr is not None:
                    nflb_mgr.mark_pose_failed(nflb_goal.xy)
                self._add_temp_goal_block(nflb_goal.xy, self.now())
                self.event("nflb_result", status=status, cancelled=cancelled, failed=True,
                           tier=int(nflb_goal.tier),
                           x=round(float(nflb_goal.xy[0]), 2), y=round(float(nflb_goal.xy[1]), 2))
            else:
                self.event("nflb_result", status=status, cancelled=True, preempted=True,
                           tier=int(nflb_goal.tier),
                           x=round(float(nflb_goal.xy[0]), 2), y=round(float(nflb_goal.xy[1]), 2))
        if self.face_goal and status == 4 and kind == 'coverage':
            self.observe_until = max(self.observe_until, self.now()+max(1., self.scan_dwell))
        if (kind in ('coverage', 'explore') and status == 4
                and not cancelled and leg is None and look is None and clb_goal is None and nflb_goal is None
                and not self.face_goal and not route_view and marker_view is None):
            if getattr(self, "compact_lookback_enabled", False):
                self._compact_lookback_leg_start = self.goal_start_xy
                self._compact_lookback_pending_turn = True
                self._compact_lookback_nav_checked = False
            if kind == 'coverage' and hasattr(self, '_visited_global_hubs'):
                try:
                    self._visited_global_hubs.append(np.asarray(self._pose()[:2], float))
                except (TransformException, AttributeError):
                    if getattr(self, 'goal_xy', None) is not None:
                        self._visited_global_hubs.append(np.asarray(self.goal_xy[:2], float))
            self._handle_drive_by_arrival(kind)
            if kind == 'explore' and getattr(self, 'arrival_component', None) is not None:
                self.arrival_component.plain = True
        self.face_goal = False
        if status != 4 or self.cancel_requested or spin_goal_cancelled:
            self.sweep_queue.clear()
            self._nflb_sweep_active = False
        elif self.sweep_queue or (kind == 'scan' and self.scan_policy == 'sector'):
            self.observe_until = max(self.observe_until, self.now()+self.scan_dwell)
        if kind == "scan" and status == 4 and not spin_goal_cancelled:
            self._scan_abort_count = 0
            self._scan_abort_pose = None
            if _was_still_gated_scan:
                now_sc = float(self.now())
                prev_obs_sc = float(getattr(self, "observe_until", 0.0))
                hard_cap_sc = now_sc + 2.0
                self.observe_until = max(prev_obs_sc, hard_cap_sc)
                self._send_nflb_zero_brake()
                self._nflb_arrival_pending = dict(
                    kind="scan_heading",
                    pose=None,
                    arrived_at=now_sc,
                    prev_observe_until=prev_obs_sc,
                    hard_cap_until=hard_cap_sc,
                    dwell_epoch_t=now_sc,
                    headings_computed=True,
                    settled_at=now_sc,
                    still_start_t=None,
                    still_last_t=None,
                    still_window_s=0.0,
                    is_last_heading=(not bool(self.sweep_queue)),
                    small_angle=False,
                )
                tick_arr = getattr(self, "_tick_nflb_arrival_settle", None)
                if callable(tick_arr):
                    tick_arr(from_odom=False)
            elif getattr(self, "_nflb_sweep_active", False):
                if not self.sweep_queue:
                    self._nflb_sweep_active = False
                if bool(getattr(self, "nflb_still_gated_dwell_enabled", False)):
                    sched_fn = getattr(self, "_schedule_nflb_dwell_dispatch", None)
                    if callable(sched_fn):
                        sched_fn(max(0.01, float(self.observe_until) - float(self.now())))
        if kind == "scan" and not self.sweep_queue and status == 4 and not spin_goal_cancelled and not _was_still_gated_scan and self.strike_limit > 0 and not self.finished:
            try:
                self._strike_at = np.asarray(self.robot(), float).copy()
            except TransformException:
                pass
        if kind == "scan" and status == 6 and not self.finished:
            self._save_scan_abort()
            self._start_escape_on_block("scan_abort")
        if kind == "scan" and status == 6 and not cancelled and not ending_scan and not self.finished and self.rec is None:
            try:
                here = np.asarray(self._pose()[:2], dtype=float)
            except TransformException:
                here = None
            if here is not None:
                self._reset_scan_abort_if_far(here)
                prev_abort = getattr(self, "_scan_abort_pose", None)
                if prev_abort is not None and math.dist(here, prev_abort) <= 0.40:
                    self._scan_abort_count = int(getattr(self, "_scan_abort_count", 0)) + 1
                else:
                    self._scan_abort_pose = here.copy()
                    self._scan_abort_count = 1
            if not (self.goal or self.pending):
                repositioned = (
                    self.scan_repositions < self.repos_max
                    and int(getattr(self, "_scan_abort_count", 0)) < 2
                    and bool(self._scan_reposition())
                )
                if not repositioned and here is not None:
                    self._mark_scan_abort_unrecoverable(here)
        if gv_nav_matched:
            if (not cancelled and not self.finished and self.rec is None
                    and (self.need_scan or bool(self.sweep_queue) or self.goal is not None or self.pending)):
                self._gv_active = dict(
                    phase="scan",
                    scan_req_future=getattr(self, "_req_future", None) if self.pending else None,
                    scan_handle=getattr(self, "goal", None),
                    scan_res_future=getattr(self, "_active_res_future", None) if self.goal is not None else None,
                )
            else:
                self._gv_active = dict(phase="done")
                self._finish_gv_episode()
        else:
            self._maybe_finish_gv_scan()

    def _blocked_scan_at_current_pose(self):
        grid = getattr(self, 'local_costmap', None)
        if grid is None or self.reposition_turn_radius <= 0:
            return False
        stamp = grid.header.stamp
        if not 0 <= self.now() - (stamp.sec + stamp.nanosec * 1e-9) <= 1.5:
            return False
        info = grid.info
        q = info.origin.orientation
        if (not grid.header.frame_id or info.width < 1 or info.height < 1
                or not math.isfinite(info.resolution) or info.resolution <= 0
                or info.width * info.height != len(grid.data)
                or not all(map(math.isfinite, (info.origin.position.x, info.origin.position.y,
                                               q.x, q.y, q.z, q.w)))
                or abs(q.x) + abs(q.y) > .001 or abs(math.hypot(q.z, q.w) - 1.) > .001):
            return False
        try:
            x, y = self._pose()[:2]
            if grid.header.frame_id != 'map':
                tr = self.tf.lookup_transform(
                    grid.header.frame_id, 'map', rclpy.time.Time.from_msg(stamp)).transform
                t, rot = tr.translation, tr.rotation
                pt = transform_point([x, y, 0.0], [t.x, t.y, t.z], [rot.x, rot.y, rot.z, rot.w])
                x, y = float(pt[0]), float(pt[1])
        except (TransformException, ValueError, TypeError, AttributeError):
            return False
        if getattr(self, "_arrival_relook", None) and not (math.isfinite(x) and math.isfinite(y)):
            return False  # the relook requires a validated full-disk transform
        origin = (info.origin.position.x, info.origin.position.y, 2.0 * math.atan2(q.z, q.w))
        row, col = world_to_cell((x, y), info.resolution, origin)
        if not (0 <= row < info.height and 0 <= col < info.width):
            return False
        return int(grid.data[row * info.width + col]) >= 99

    def _robot_spot_blocked(self, error_code=None, dist_to_goal=None):
        """Return True when planner failure reflects a blocked start pose rather than an unreachable goal."""
        if error_code in (205, 209):  # nav2_msgs ComputePathToPose START_OCCUPIED (205) / legacy 209
            return True
        if error_code in (104, 106) and (dist_to_goal is None or dist_to_goal > 1.0):
            return True
        escape = getattr(self, 'bumper_escape', None)
        if escape is not None and getattr(escape, 'hits', None):
            return True
        radial = getattr(self, 'guard_radial', None)
        guard_at = getattr(self, '_guard_at', -math.inf)
        has_guard = (
            isinstance(radial, (int, float))
            and math.isfinite(radial)
            and isinstance(guard_at, (int, float))
            and 0.0 <= time.monotonic() - guard_at <= 5.0
        )
        if has_guard and radial < 0.35:
            return True
        has_costmap = False
        grid = getattr(self, 'local_costmap', None)
        if grid is not None:
            stamp = grid.header.stamp
            info = grid.info
            q = info.origin.orientation
            if (0.0 <= self.now() - (stamp.sec + stamp.nanosec * 1e-9) <= 2.0
                    and grid.header.frame_id and info.width >= 1 and info.height >= 1
                    and math.isfinite(info.resolution) and info.resolution > 0
                    and info.width * info.height == len(grid.data)
                    and all(map(math.isfinite, (info.origin.position.x, info.origin.position.y, q.x, q.y, q.z, q.w)))
                    and abs(q.x) + abs(q.y) <= .001 and abs(math.hypot(q.z, q.w) - 1.) <= .001):
                try:
                    x, y = self._pose()[:2]
                    if grid.header.frame_id != 'map':
                        tr = self.tf.lookup_transform(
                            grid.header.frame_id, 'map', rclpy.time.Time.from_msg(stamp)).transform
                        t, rot = tr.translation, tr.rotation
                        pt = transform_point([x, y, 0.0], [t.x, t.y, t.z], [rot.x, rot.y, rot.z, rot.w])
                        x, y = float(pt[0]), float(pt[1])
                    origin = (info.origin.position.x, info.origin.position.y, 2.0 * math.atan2(q.z, q.w))
                    row, col = world_to_cell((x, y), info.resolution, origin)
                    if 0 <= row < info.height and 0 <= col < info.width:
                        has_costmap = True
                        r_cells = max(1, int(round(0.25 / info.resolution)))
                        for rr in range(max(0, row - r_cells), min(info.height, row + r_cells + 1)):
                            dr = rr - row
                            for cc in range(max(0, col - r_cells), min(info.width, col + r_cells + 1)):
                                if dr * dr + (cc - col) * (cc - col) <= r_cells * r_cells:
                                    if int(grid.data[rr * info.width + cc]) >= 99:
                                        return True
                except (TransformException, ValueError, TypeError, AttributeError):
                    pass
        if not has_guard and not has_costmap:
            return True
        return False

    def _release_confirmed_inspection(self):
        wait = getattr(self, '_inspection_wait', None)
        if wait is None:
            return
        if len(wait) >= 5:
            mid, deadline, previous_hold, previously_forced, base_deadline = wait[:5]
            base_deadline = float(base_deadline)
        else:
            mid, deadline, previous_hold, previously_forced = wait
            base_deadline = float(deadline)
        now = self.now()
        if self.observe_until != deadline:
            self._inspection_wait = None
            self._inspection_still_since = None
        elif self.tracks.get(mid, {}).get('confirmed'):
            t1_cancel = bool(getattr(self, 'cancel_approach_on_confirm', False))
            still_hold = (
                float(getattr(self, 'cancel_approach_still_hold_s', 0.5))
                if t1_cancel
                else float(getattr(self, 'still_close_hold_s', 0.0))
            )
            tr = self.tracks.get(mid, {})
            started = getattr(self, 'started', None)
            has_budget = (self.limit - (now - started) > 3.5) if started is not None else True
            close_m = float(getattr(self, 'close_range_fusion_m', 0.0))
            eff_close_lim = (
                max(close_m + 0.35, float(getattr(self, 'cancel_approach_max_dist_m', 1.70)) + 0.05)
                if t1_cancel
                else close_m + 0.35
            )
            if (still_hold > 0.0 and close_m > 0.0 and has_budget
                    and len(tr.get('still_close_points') or ()) < 4
                    and min(float(tr.get('closest', math.inf)), float(tr.get('quality_closest', math.inf))) <= eff_close_lim):
                done_at = float(getattr(self, '_inspection_done_at', now))
                if t1_cancel:
                    still_now = bool(getattr(self, '_robot_still_for_fusion', True))
                    # Keep absolute cap immutable across still->moving->still transitions (never overwrite
                    # base_deadline with an earlier tentative still_deadline).
                    abs_cap = min(base_deadline, done_at + max(1.0, still_hold + 0.5))
                    if not still_now:
                        self._inspection_still_since = None
                        if now < abs_cap:
                            brake = getattr(self, '_brake_velocity', None)
                            if callable(brake):
                                brake()
                            self.observe_until = abs_cap
                            self._inspection_wait = (mid, abs_cap, previous_hold, previously_forced, base_deadline)
                            return
                    else:
                        if getattr(self, '_inspection_still_since', None) is None:
                            self._inspection_still_since = now
                        eligible = float(self._inspection_still_since) + still_hold
                        still_deadline = min(eligible, abs_cap)
                        if now < still_deadline:
                            self.observe_until = still_deadline
                            self._inspection_wait = (
                                mid, still_deadline, previous_hold, previously_forced, base_deadline
                            )
                            return
                else:
                    still_deadline = min(base_deadline, done_at + still_hold)
                    if now < still_deadline:
                        self.observe_until = still_deadline
                        self._inspection_wait = (mid, still_deadline, previous_hold, previously_forced, base_deadline)
                        return
            self.observe_until = max(now, previous_hold)
            self.force_scan = previously_forced
            self.need_scan = previously_forced
            self._inspection_wait = None
            self._inspection_still_since = None
            self.event('inspection_complete', id=mid, remaining_hold_s=round(max(0., deadline-now), 3))
        elif now >= deadline:
            self._inspection_wait = None
            self._inspection_still_since = None

    def _surface_route_result(self, status, cancelled=False):
        route = getattr(self, "surface_route", None)
        if route is None or route.active is None:
            return False
        view, route.active = route.active, None
        if getattr(self, 'corner_route', None) is not None:
            route.result(self,view,status,cancelled)
        self.event("surface_route_result", target=view.target, goal=view.xy, band=view.band,
                   status=status, cancelled=cancelled)
        return True

    def _scan_sector_limit(self, kind=None):
        """Return sector count limit for arrival scans (coverage can override scan_max_sectors)."""
        base = max(1, int(getattr(self, 'scan_max_sectors', 1)))
        cov = max(0, int(getattr(self, 'coverage_scan_max_sectors', 0)))
        if cov > 0:
            eff = kind if kind is not None else (getattr(self, '_arrival_scan_kind', None) or getattr(self, 'action_kind', None))
            if eff == 'coverage':
                return cov
        return base

    def _handle_drive_by_arrival(self, kind):
        mode = getattr(self, 'drive_by_mode', 'off')
        if mode == 'off':
            self._arrival_scan_kind = kind
            if getattr(self, 'arrival_enabled', False):
                self._arrival_turn()
            return
        if mode == 'pure' or (kind == 'explore' and not getattr(self, 'drive_by_explore_scan', False)):
            self.need_scan = self.force_scan
            self._arrival_scan_kind = kind if self.need_scan else None
            return
        # Adaptive drive-by on coverage views: only stop to turn if enough novel rays lie outside forward FOV.
        should_scan = False
        if self.map_msg is not None:
            try:
                x, y, yaw = self._pose()
                grid = self.grid_info()
                rays = self._novel(grid, (x, y))
                ns = getattr(self, "near_sector", None)
                if (kind == "coverage" or bool(getattr(self, "near_sector_explore_arrival", False))) and ns is not None and isinstance(getattr(ns, "enabled", None), bool) and ns.enabled and hasattr(self, "incidence") and ns._calibrated(self):
                    cutoff = self._novel_min_distance()
                    if math.isfinite(cutoff) and cutoff > 0.60:
                        near_rays, _ = ns._rays(self, grid, (x, y), cutoff)
                        if len(near_rays):
                            rays = np.concatenate([rays, near_rays]) if len(rays) else near_rays
                if len(rays):
                    min_rays = int(getattr(self, 'drive_by_scan_min_rays', 14))
                    if kind == 'coverage':
                        cov_min = int(getattr(self, 'coverage_drive_by_min_rays', -1))
                        if cov_min >= 0:
                            min_rays = cov_min
                    elif kind == 'explore':
                        exp_min = int(getattr(self, 'explore_drive_by_min_rays', -1))
                        if exp_min >= 0:
                            min_rays = exp_min
                    if min_rays == 0:
                        should_scan = len(rays) > 0
                    else:
                        half = min(self.scan_half_fov(), math.radians(28))
                        outside = np.abs(sweep.wrap(rays - yaw)) > half
                        should_scan = int(np.count_nonzero(outside)) >= min_rays
            except TransformException:
                should_scan = False
        if not should_scan:
            self.need_scan = self.force_scan
            self._arrival_scan_kind = kind if self.need_scan else None
            return
        self._arrival_scan_kind = kind
        skip_face = kind == 'coverage' and bool(getattr(self, 'coverage_skip_arrival_face', False))
        if getattr(self, 'arrival_enabled', False) and not skip_face:
            self._arrival_turn()

    def _arrival_priority(self):
        now = self.now()
        return (self.finished or self.rec is not None or self.force_scan or self.started is None
                or now+self.arrival_budget+max(DWELL_MIN,self.scan_dwell) >= self.started+self.limit
                or sum(t['confirmed'] for t in self.tracks.values()) >= self.target_count
                or any(not t['confirmed'] and t['stamps'] and now-t['stamps'][-1]<2 for t in self.tracks.values())
                or self._perimeter_focus_ready(now))

    def _arrival_turn(self):
        if (self.goal or self.pending or self.camera_k is None or self.map_msg is None
                or not self.spin.server_is_ready() or self._arrival_priority()): return
        from arrival_face import select
        try: choice = select(self,self._pose())
        except TransformException: return
        if choice is None: return
        delta,target,count = choice
        overhead_s = max(0.0, float(getattr(self, 'arrival_turn_overhead_s', 0.0) or 0.0))
        est_turn_s = (abs(delta) / self.scan_w + overhead_s) if self.scan_w > 0 else math.inf
        if est_turn_s > self.arrival_budget + 1e-9:
            self.event(
                'arrival_face_skipped',
                reason='exceeds_budget',
                turn_deg=math.degrees(delta),
                target=target,
                unseen_cells=count,
                est_seconds=round(est_turn_s, 3),
                budget_s=float(self.arrival_budget),
                overhead_s=overhead_s,
            )
            return
        goal = Spin.Goal(); goal.target_yaw = delta
        goal.time_allowance.sec = int(self.arrival_budget)
        goal.time_allowance.nanosec = int((self.arrival_budget-int(self.arrival_budget))*1e9)
        self.event('arrival_face',turn_deg=math.degrees(delta),target=target,unseen_cells=count,
                   seconds=abs(delta)/self.scan_w)
        super().send(self.spin,goal,'arrival_face',self.arrival_budget)

    def _compact_lookback_active(self, *, for_turn: bool = False):
        """Return True when M2 compact-obstacle look-back is eligible to run."""
        if not getattr(self, "compact_lookback_enabled", False):
            return False
        if self.finished or self.rec is not None or self.started is None:
            return False
        tracks = getattr(self, "tracks", None) or {}
        confirmed = sum(1 for t in tracks.values() if isinstance(t, dict) and t.get("confirmed"))
        missing = int(getattr(self, "target_count", 3)) - confirmed
        if missing <= 0:
            return False
        if for_turn:
            max_turns = int(getattr(self, "compact_lookback_max_turns", 12))
            if max_turns >= 0 and int(getattr(self, "_compact_lookback_turn_count", 0)) >= max_turns:
                return False
            if getattr(self, "compact_lookback_turn_all_phases", False):
                return True
            return (not getattr(self, "compact_lookback_only_last_marker", True)) or (missing <= 1)
        if int(getattr(self, "_compact_lookback_nav_count", 0)) >= int(getattr(self, "compact_lookback_max_nav", 3)):
            return False
        nav_after_s = float(getattr(self, "compact_lookback_nav_after_s", 0.0) or 0.0)
        nav_after_conf = int(getattr(self, "compact_lookback_nav_after_confirmed", 0) or 0)
        if nav_after_s > 0.0 or nav_after_conf > 0:
            elapsed = max(0.0, float(self.now()) - float(self.started))
            gate_mode = str(getattr(self, "compact_lookback_nav_gate_mode", "or") or "or").strip().lower()
            if gate_mode == "and":
                time_ok = (nav_after_s <= 0.0) or (elapsed >= nav_after_s)
                conf_ok = (nav_after_conf <= 0) or (confirmed >= nav_after_conf)
                if not (time_ok and conf_ok):
                    return False
            else:
                time_ok = nav_after_s > 0.0 and elapsed >= nav_after_s
                conf_ok = nav_after_conf > 0 and confirmed >= nav_after_conf
                if not (time_ok or conf_ok):
                    return False
        if getattr(self, "compact_lookback_only_last_marker", True) and missing > 1:
            return False
        return True

    def _compact_lookback_excluded_keys(self):
        done = getattr(self, "_compact_lookback_done", None) or set()
        failed = getattr(self, "_compact_lookback_failed", None) or set()
        cd_map = getattr(self, "_compact_lookback_turn_cooldown", None)
        if cd_map:
            now = float(self.now())
            expired = [k for k, exp in cd_map.items() if now >= float(exp)]
            for k in expired:
                cd_map.pop(k, None)
            if cd_map:
                return list(done | failed | set(cd_map.keys()))
        return list(done | failed)

    def _has_marker_preemption(self, now=None):
        """Return True iff an unconfirmed marker track or perimeter focus is actively preempting."""
        now = self.now() if now is None else float(now)
        tracks = getattr(self, "tracks", None) or {}
        if any(not t.get("confirmed") and t.get("stamps") and now - t["stamps"][-1] < 2
               and not v13._check_confirmed_alias(self, mid)
               for mid, t in tracks.items() if isinstance(t, dict)):
            return True
        fn = getattr(self, "_perimeter_focus_ready", None)
        return bool(fn(now)) if callable(fn) else False

    def _mark_compact_lookback_turn_cancel(self, cause):
        """Record cancel cause on the bound M2 turn request/handle at cancel-request time."""
        if getattr(self, "_arrival_relook", None) and cause == "ordinary":
            # cancel() also passes here between the navigate log and the parent's flag reset.
            self._arrival_relook.cancel_dispatch()
        req = getattr(self, "_compact_lookback_turn_req", None)
        if req is None or req.get("cancel_cause") is not None:
            return
        if getattr(self, "action_kind", None) != "arrival_face":
            return
        hd = req.get("handle")
        cur = getattr(self, "goal", None)
        if hd is not None and cur is not None and hd is not cur:
            return
        req["cancel_cause"] = str(cause)

    def _spin_cancel_mark(self, attr, val, *, by_identity=True):
        if val is None:
            return
        bag = getattr(self, attr, None)
        if not isinstance(bag, list):
            bag = []
            setattr(self, attr, bag)
        if by_identity:
            if any(x is val for x in bag):
                return
        elif val in bag:
            return
        if len(bag) >= 64:
            del bag[:-32]
        bag.append(val)

    def _spin_cancel_has(self, attr, val, *, by_identity=True):
        if val is None:
            return False
        bag = getattr(self, attr, None)
        if not bag:
            return False
        if by_identity:
            return any(x is val for x in bag)
        return val in bag

    def _spin_cancel_discard(self, attr, val, *, by_identity=True):
        if val is None:
            return
        bag = getattr(self, attr, None)
        if not isinstance(bag, list) or not bag:
            return
        if by_identity:
            bag[:] = [x for x in bag if x is not val]
        else:
            bag[:] = [x for x in bag if x != val]

    def cancel(self):
        self._mark_compact_lookback_turn_cancel("ordinary")
        if getattr(self, "action_kind", None) == "scan":
            self._spin_cancel_mark("_cancelled_spin_handles", getattr(self, "goal", None))
            self._spin_cancel_mark("_cancelled_spin_handles", getattr(self, "_active_goal_handle", None))
            self._spin_cancel_mark("_cancelled_spin_futures", getattr(self, "_active_res_future", None))
            self._spin_cancel_mark("_cancelled_spin_req_futures", getattr(self, "_req_future", None))
            cur_s = getattr(self, "_goal_seq", None)
            if cur_s is not None:
                self._spin_cancel_mark("_cancelled_spin_seqs", int(cur_s), by_identity=False)
        self._nflb_arrival_pending = None
        if callable(getattr(self, "_cancel_nflb_dwell_timer", None)):
            self._cancel_nflb_dwell_timer()
        if callable(getattr(self, "_stop_nflb_direct_turn", None)):
            self._stop_nflb_direct_turn(aborted=True)
        super().cancel()

    def _pop_compact_lookback_result(self, future, active_goal_handle, mode, return_req=False):
        """Return and clear the bound M2 proposal (or full req) iff `future`/`active_goal_handle` belongs to it."""
        if mode == "turn_in_place":
            req = getattr(self, "_compact_lookback_turn_req", None)
            if req is None:
                return None
            rf = req.get("res_future")
            hd = req.get("handle")
            matched = (rf is not None and rf is future) or (
                rf is None and hd is not None and hd is active_goal_handle
            )
            if not matched:
                return None
            self._compact_lookback_turn_req = None
            self._compact_lookback_turn_goal = None
            return req if return_req else req["prop"]
        req = getattr(self, "_compact_lookback_nav_req", None)
        if req is None:
            return None
        rf = req.get("res_future")
        hd = req.get("handle")
        matched = (rf is not None and rf is future) or (
            rf is None and hd is not None and hd is active_goal_handle
        )
        if not matched:
            return None
        self._compact_lookback_nav_req = None
        self.compact_lookback_goal = None
        return req if return_req else req["prop"]

    def _nflb_ensure(self):
        mgr = getattr(self, "_nflb", None)
        if mgr is None and bool(getattr(self, "nflb_enabled", False)):
            from nflb_sweep import NflbSweepPlanner
            vis = getattr(self, "visibility", None)
            mgr = NflbSweepPlanner(
                cell_size=float(getattr(vis, "cell_size", 0.15)),
                face_bins=max(4, int(getattr(self, "face_bins", 8) or 8)),
                patch_size_m=float(getattr(self, "nflb_patch_size_m", 0.50)),
                max_range_m=float(getattr(self, "nflb_max_range_m", 4.30)),
                max_incidence_deg=float(getattr(self, "nflb_max_incidence_deg", 60.0)),
                marker_size_m=float(getattr(self, "nflb_marker_size_m", 0.10)),
                min_edge_px=float(getattr(self, "nflb_min_edge_px", 22.0)),
                tour_commit_enabled=bool(getattr(self, "nflb_tour_commit_enabled", False)),
                full_replan_min_s=float(getattr(self, "nflb_full_replan_min_s", 90.0)),
                full_replan_growth_frac=float(getattr(self, "nflb_full_replan_growth_frac", 0.30)),
                min_new_patches_replan=int(getattr(self, "nflb_min_new_patches_replan", 6)),
                replan_stable_checks=int(getattr(self, "nflb_replan_stable_checks", 2)),
                budget_aware=bool(getattr(self, "nflb_budget_aware", False)),
                stop_fixed_s=float(getattr(self, "nflb_stop_fixed_s", 7.5)),
                travel_s_per_m=float(getattr(self, "nflb_travel_s_per_m", 6.5)),
                budget_reserve_s=float(getattr(self, "nflb_budget_reserve_s", 10.0)),
                patch_weighting_enabled=bool(getattr(self, "nflb_patch_weighting_enabled", False)),
                heading_set_cover_enabled=bool(getattr(self, "nflb_heading_set_cover_enabled", False)),
                obs_vfov_envelope_enabled=bool(getattr(self, "nflb_obs_vfov_envelope_enabled", False)),
                obs_marker_z_min_m=float(getattr(self, "nflb_obs_marker_z_min_m", 0.05)),
                obs_marker_z_max_m=float(getattr(self, "nflb_obs_marker_z_max_m", 0.40)),
                obs_min_range_m=float(getattr(self, "nflb_obs_min_range_m", 0.25)),
                obs_max_incidence_deg=float(getattr(self, "nflb_obs_max_incidence_deg", 60.0)),
                tier2_in_tail_enabled=bool(getattr(self, "nflb_tier2_in_tail_enabled", False)),
                latency_order_enabled=bool(getattr(self, "nflb_latency_order_enabled", False)),
                prefix_cliff_guard_enabled=bool(getattr(self, "nflb_prefix_cliff_guard_enabled", False)),
                t1_strict_stage3=bool(getattr(self, "nflb_t1_strict_stage3", False)),
                latency_first_orienteering=bool(getattr(self, "nflb_latency_first_orienteering", False)),
                lfo_alpha=float(getattr(self, "nflb_lfo_alpha", 1.0)),
                verify_weak_seen_enabled=bool(getattr(self, "nflb_verify_weak_seen_enabled", False)),
                t3_opportunistic_heading_enabled=bool(getattr(self, "nflb_t3_opportunistic_heading_enabled", False)),
                yaw_departure_opt_enabled=bool(getattr(self, "nflb_yaw_departure_opt_enabled", False)),
                near_nav_m=float(getattr(self, "nflb_near_nav_m", 0.55)),
                promote_recessed_walls=bool(getattr(self, "nflb_promote_recessed_walls", False)),
                near_nav_occ_max_m=(
                    None
                    if (abs(float(getattr(self, "nflb_near_nav_occ_max_m", 0.55)) - 0.55) <= 1e-9
                        and abs(float(getattr(self, "nflb_near_nav_unk_max_m", 0.55)) - 0.55) <= 1e-9
                        and abs(float(getattr(self, "nflb_near_nav_m", 0.55)) - 0.55) > 1e-9)
                    else float(getattr(self, "nflb_near_nav_occ_max_m", 0.55))
                ),
                near_nav_unk_max_m=(
                    None
                    if (abs(float(getattr(self, "nflb_near_nav_occ_max_m", 0.55)) - 0.55) <= 1e-9
                        and abs(float(getattr(self, "nflb_near_nav_unk_max_m", 0.55)) - 0.55) <= 1e-9
                        and abs(float(getattr(self, "nflb_near_nav_m", 0.55)) - 0.55) > 1e-9)
                    else float(getattr(self, "nflb_near_nav_unk_max_m", 0.55))
                ),
                recessed_pocket_promote_enabled=bool(getattr(self, "nflb_recessed_pocket_promote_enabled", False)),
                recessed_pocket_dn_thresh_m=float(getattr(self, "nflb_recessed_pocket_dn_thresh_m", 0.50)),
                last_call_enabled=bool(getattr(self, "nflb_last_call_enabled", False)),
                last_call_remaining_s=float(getattr(self, "nflb_last_call_remaining_s", 120.0)),
                last_call_margin_s=float(getattr(self, "nflb_last_call_margin_s", 15.0)),
                latency_order_deterministic_enabled=bool(getattr(self, "nflb_latency_order_deterministic_enabled", False)),
                latency_order_units_per_ms=float(getattr(self, "nflb_latency_order_units_per_ms", 16000.0)),
                latency_order_safety_wall_ms=float(getattr(self, "nflb_latency_order_safety_wall_ms", 250.0)),
                replan_continuity_enabled=bool(getattr(self, "nflb_replan_continuity_enabled", False)),
                near_stop_merge_enabled=bool(getattr(self, "nflb_near_stop_merge_enabled", False)),
                turn_aware_leg_cost_enabled=bool(getattr(self, "nflb_turn_aware_leg_cost_enabled", False)),
                turn_cost_s_per_rad=float(getattr(self, "nflb_turn_cost_s_per_rad", 1.6)),
            )
            self._nflb = mgr
        return mgr

    def _resolve_nflb_bt(self):
        """C1: Return the NFLB-only Nav2 behavior tree XML path when `nflb_goal_checker_enabled` is ON."""
        if not bool(getattr(self, "nflb_goal_checker_enabled", False)):
            return ""
        from pathlib import Path as _Path
        explicit = str(getattr(self, "nflb_tree", "") or "").strip()
        if explicit:
            return explicit
        transit_tree = str(getattr(self, "transit_tree", "") or "").strip()
        if transit_tree:
            cand = _Path(transit_tree).with_name("navigate_nflb.xml")
            if cand.is_file():
                return str(cand)
        out = getattr(self, "out", None)
        if out is not None:
            cand_out = _Path(out) / "navigate_nflb.xml"
            if cand_out.is_file():
                return str(cand_out)
        return ""

    def _nflb_fresh_odom_sample(self, now_ros):
        """Return `(fresh, abs_w, abs_v, stamp_s)` requiring fresh, consistent odom evidence.

        When `nflb_odom_skew_tolerant_enabled=False`, enforces the strict single-clock window
        `[now - 0.20 s, now + 0.05 s]` and `wall_age <= 0.50 s`.
        When `nflb_odom_skew_tolerant_enabled=True` (v11a.12.4 real-robot hardening), independently
        bounds `|stamp - recv_ros| <= 0.25 s` and `|smoothed_offset| <= 0.25 s` (covering real
        Pi-vs-host skew of +66..+110 ms with margin), bounds source age to
        `stamp >= now_ros - 0.25 s - max(0, -offset)` and `aligned_age <= 0.25 s`, bounds host
        receipt age (`wall_age <= 0.50 s`, `ros_recv_age <= 0.25 s`), and requires strictly
        advancing header + host ROS clock progression.
        """
        MAX_FIELD_OFFSET_S = 0.25
        odom_ros_t = getattr(self, "odom_ros_t", None)
        odom_wall = float(getattr(self, "odom_wall", -1.0))
        raw_w = getattr(self, "odom_w", None)
        raw_v = getattr(self, "odom_v", None)
        if (odom_ros_t is None or raw_w is None or raw_v is None or odom_wall <= 0.0
                or not math.isfinite(float(odom_ros_t)) or float(odom_ros_t) <= 0.0
                or not math.isfinite(float(raw_w)) or not math.isfinite(float(raw_v))
                or now_ros is None or not math.isfinite(float(now_ros))):
            return False, math.inf, math.inf, None
        wall_age = time.monotonic() - odom_wall
        stamp_s = float(odom_ros_t)
        now_f = float(now_ros)
        if not bool(getattr(self, "nflb_odom_skew_tolerant_enabled", False)):
            if (now_f - 0.20) <= stamp_s <= (now_f + 0.05) and 0.0 <= wall_age <= 0.50:
                return True, abs(float(raw_w)), abs(float(raw_v)), stamp_s
            return False, math.inf, math.inf, None
        if not (0.0 <= wall_age <= 0.50):
            return False, math.inf, math.inf, None
        if not bool(getattr(self, "_odom_stream_consistent", False)):
            return False, math.inf, math.inf, None
        recv_ros_t = getattr(self, "_odom_recv_ros_t", None)
        off_s = getattr(self, "_odom_skew_offset_s", None)
        if (recv_ros_t is None or off_s is None
                or not (math.isfinite(float(recv_ros_t)) and math.isfinite(float(off_s)))):
            return False, math.inf, math.inf, None
        off_f = float(off_s)
        recv_f = float(recv_ros_t)
        if abs(off_f) > MAX_FIELD_OFFSET_S + 1e-9 or abs(stamp_s - recv_f) > MAX_FIELD_OFFSET_S + 1e-9:
            return False, math.inf, math.inf, None
        ros_recv_age = now_f - recv_f
        # Liveness at observation time: reject host ROS rollback since last odom, ROS receipt
        # age > 0.25 s, OR frozen host ROS clock (no now_ros progress while wall moved > 0.20 s).
        if not (-1e-6 <= ros_recv_age <= 0.25 + 1e-9):
            return False, math.inf, math.inf, None
        if ros_recv_age <= 1e-6 and wall_age > 0.20 + 1e-9:
            return False, math.inf, math.inf, None
        # Bound BOTH skew-aligned age (<= 0.25 s) AND raw source age (now_ros - stamp <= 0.30 s)
        # so even the maximum negative calibrated offset (-0.25 s) cannot reach ~0.50 s real staleness.
        aligned_age = now_f - (stamp_s - off_f)
        if not (-0.15 <= aligned_age <= 0.25 + 1e-9):
            return False, math.inf, math.inf, None
        raw_age = now_f - stamp_s
        if raw_age > 0.30 + 1e-9 or stamp_s > (now_f + MAX_FIELD_OFFSET_S + 1e-9):
            return False, math.inf, math.inf, None
        return True, abs(float(raw_w)), abs(float(raw_v)), stamp_s

    def _nflb_fresh_odom_motion(self, now_ros):
        """Return `(fresh, abs_w, abs_v)` requiring positive fresh unclamped ROS-stamp odom."""
        fresh, abs_w, abs_v, _stamp = self._nflb_fresh_odom_sample(now_ros)
        return fresh, abs_w, abs_v

    def _nflb_local_costmap_state(self, now_ros):
        """Return `'lethal'`, `'stale'`, or `'clear'` for local costmap / safety guards around robot."""
        if callable(getattr(self, "_blocked_scan_at_current_pose", None)):
            try:
                if self._blocked_scan_at_current_pose():
                    return "lethal"
            except Exception:
                pass
        escape = getattr(self, "bumper_escape", None)
        if escape is not None and getattr(escape, "hits", None):
            return "lethal"
        radial = getattr(self, "guard_radial", None)
        guard_at = getattr(self, "_guard_at", -math.inf)
        if (isinstance(radial, (int, float)) and math.isfinite(radial)
                and isinstance(guard_at, (int, float))
                and 0.0 <= time.monotonic() - guard_at <= 5.0
                and radial < 0.35):
            return "lethal"
        grid = getattr(self, "local_costmap", None)
        if grid is None:
            return "stale"
        try:
            stamp = grid.header.stamp
            stamp_s = float(stamp.sec) + float(stamp.nanosec) * 1e-9
            age = float(now_ros) - stamp_s
            if stamp_s <= 0.0 or not (-0.05 <= age <= 1.5):
                return "stale"
            info = grid.info
            q = info.origin.orientation
            if (not grid.header.frame_id or info.width < 1 or info.height < 1
                    or not math.isfinite(info.resolution) or info.resolution <= 0
                    or info.width * info.height != len(grid.data)
                    or not all(map(math.isfinite, (info.origin.position.x, info.origin.position.y,
                                                   q.x, q.y, q.z, q.w)))
                    or abs(q.x) + abs(q.y) > 0.001 or abs(math.hypot(q.z, q.w) - 1.0) > 0.001):
                return "stale"
            x, y = self._pose()[:2]
            if grid.header.frame_id != "map":
                tr = self.tf.lookup_transform(
                    grid.header.frame_id, "map", rclpy.time.Time.from_msg(stamp)).transform
                t, rot = tr.translation, tr.rotation
                pt = transform_point([x, y, 0.0], [t.x, t.y, t.z], [rot.x, rot.y, rot.z, rot.w])
                x, y = float(pt[0]), float(pt[1])
            origin = (info.origin.position.x, info.origin.position.y, 2.0 * math.atan2(q.z, q.w))
            row, col = world_to_cell((x, y), info.resolution, origin)
            if not (0 <= row < info.height and 0 <= col < info.width):
                return "stale"
            if int(grid.data[row * info.width + col]) >= 99:
                return "lethal"
            r_m = float(getattr(self, "reposition_turn_radius", 0.245) or 0.245)
            if not math.isfinite(r_m) or r_m <= 0.0:
                r_m = 0.245
            r_cells = max(1, int(math.ceil(r_m / float(info.resolution))))
            for rr in range(max(0, row - r_cells), min(info.height, row + r_cells + 1)):
                dr = rr - row
                for cc in range(max(0, col - r_cells), min(info.width, col + r_cells + 1)):
                    if dr * dr + (cc - col) * (cc - col) <= r_cells * r_cells:
                        if int(grid.data[rr * info.width + cc]) >= 99:
                            return "lethal"
            return "clear"
        except Exception:
            return "stale"

    def _update_nflb_still_window(self, st, now_t):
        """Track a CONTINUOUS window of fresh odom samples with `|w| < 0.15` and `v < 0.03`.

        Checks BOTH header stamp progression (`dt_header`) and host-receipt ROS clock progression
        (`dt_recv`):
        - Any moving sample, stale sample, backward progression on either clock, or > 0.25 s gap
          on EITHER clock resets the window (unless bridged once below).
        - Elapsed time alone (frozen host clock or repeated stamp) never grows the window.
        - Stillness credit accrues strictly by `min(dt_header, dt_recv)`, never `max`.
        - When `nflb_stall_gap_tol_enabled=True`, a SINGLE gap where
          `0.25 < max(dt_header, dt_recv) <= 0.50 s` is bridged WITHOUT crediting any gap time
          IFF both endpoint samples are very still (`|w| < 0.05`, `v < 0.02`), raising this
          dwell's hard cap from 2.0 s to 3.0 s.
        """
        fresh, abs_w, abs_v, stamp_s = self._nflb_fresh_odom_sample(now_t)
        if not fresh or stamp_s is None or abs_w >= 0.15 or abs_v >= 0.03:
            # While waiting mid-gap (0.25..0.50 s since an ultra-still sample, no bad/moving/new
            # packet arrived yet), preserve bridge-endpoint state until >0.50 s or next packet,
            # while returning (False, ..., 0.0) so dwell can NEVER complete while not fresh.
            odom_wall = float(getattr(self, "odom_wall", -1.0))
            prev_raw = st.get("still_last_raw_stamp")
            prev_recv = st.get("still_last_recv_ros")
            prev_w = st.get("still_last_w")
            prev_v = st.get("still_last_v")
            waiting_bridge = (
                not fresh
                and bool(getattr(self, "nflb_stall_gap_tol_enabled", False))
                and not bool(st.get("still_gap_used", False))
                and bool(getattr(self, "_odom_stream_consistent", False))
                and prev_raw is not None and prev_recv is not None
                and getattr(self, "odom_ros_t", None) is not None
                and abs(float(self.odom_ros_t) - float(prev_raw)) <= 1e-9
                and prev_w is not None and prev_v is not None
                and float(prev_w) < 0.05 and float(prev_v) < 0.02
                and 0.0 <= (float(now_t) - float(prev_recv)) <= 0.50 + 1e-9
                and odom_wall > 0.0
                and 0.0 <= (time.monotonic() - odom_wall) <= 0.50 + 1e-9
            )
            if waiting_bridge:
                return False, abs_w, abs_v, 0.0
            st["still_start_t"] = None
            st["still_last_t"] = None
            st["still_last_raw_stamp"] = None
            st["still_last_recv_ros"] = None
            st["still_last_was_pre_epoch"] = False
            st["still_last_w"] = None
            st["still_last_v"] = None
            st["still_window_s"] = 0.0
            return fresh, abs_w, abs_v, 0.0
        epoch_t = float(st.get("dwell_epoch_t", now_t))
        off_s = (
            float(getattr(self, "_odom_skew_offset_s", 0.0) or 0.0)
            if bool(getattr(self, "nflb_odom_skew_tolerant_enabled", False))
            else 0.0
        )
        recv_ros_attr = getattr(self, "_odom_recv_ros_t", None)
        recv_t = (
            float(recv_ros_attr)
            if (recv_ros_attr is not None and math.isfinite(float(recv_ros_attr)))
            else float(now_t)
        )
        aligned_t = float(stamp_s) - off_s
        if aligned_t < epoch_t - 0.05 or recv_t < epoch_t - 0.05:
            st["still_start_t"] = None
            st["still_last_t"] = None
            st["still_last_raw_stamp"] = None
            st["still_last_recv_ros"] = None
            st["still_last_was_pre_epoch"] = False
            st["still_last_w"] = None
            st["still_last_v"] = None
            st["still_window_s"] = 0.0
            return False, abs_w, abs_v, 0.0
        eff_t = max(epoch_t, min(aligned_t, recv_t))
        prev_raw = st.get("still_last_raw_stamp")
        prev_recv = st.get("still_last_recv_ros")
        if prev_raw is None or prev_recv is None:
            st["still_start_t"] = eff_t
            st["still_last_t"] = eff_t
            st["still_last_raw_stamp"] = float(stamp_s)
            st["still_last_recv_ros"] = float(recv_t)
            st["still_last_was_pre_epoch"] = bool(aligned_t < epoch_t or recv_t < epoch_t)
            st["still_last_w"] = float(abs_w)
            st["still_last_v"] = float(abs_v)
            st["still_window_s"] = 0.0
        else:
            dt_header = float(stamp_s) - float(prev_raw)
            dt_recv = float(recv_t) - float(prev_recv)
            if dt_header < -1e-9 or dt_recv < -1e-9:
                st["still_start_t"] = None
                st["still_last_t"] = None
                st["still_last_raw_stamp"] = None
                st["still_last_recv_ros"] = None
                st["still_last_was_pre_epoch"] = False
                st["still_last_w"] = None
                st["still_last_v"] = None
                st["still_window_s"] = 0.0
            elif dt_header <= 1e-9 or dt_recv <= 1e-9:
                # Repeated identical sample or stationary host clock: never credit elapsed time.
                st["still_window_s"] = max(0.0, float(st.get("still_window_s", 0.0)))
            elif max(dt_header, dt_recv) <= 0.25 + 1e-9:
                dt_credit = min(dt_header, dt_recv)
                if st.get("still_last_was_pre_epoch", False):
                    credit = max(0.0, min(dt_credit, aligned_t - epoch_t, recv_t - epoch_t))
                else:
                    credit = max(0.0, dt_credit)
                st["still_window_s"] = max(0.0, float(st.get("still_window_s", 0.0))) + credit
                st["still_last_t"] = eff_t
                st["still_last_raw_stamp"] = float(stamp_s)
                st["still_last_recv_ros"] = float(recv_t)
                st["still_last_was_pre_epoch"] = bool(aligned_t < epoch_t or recv_t < epoch_t)
                st["still_last_w"] = float(abs_w)
                st["still_last_v"] = float(abs_v)
            else:
                dt_gap = max(dt_header, dt_recv)
                prev_w = st.get("still_last_w")
                prev_v = st.get("still_last_v")
                can_bridge = (
                    bool(getattr(self, "nflb_stall_gap_tol_enabled", False))
                    and not bool(st.get("still_gap_used", False))
                    and dt_gap <= 0.50 + 1e-9
                    and prev_w is not None and prev_v is not None
                    and float(prev_w) < 0.05 and float(prev_v) < 0.02
                    and float(abs_w) < 0.05 and float(abs_v) < 0.02
                )
                if can_bridge:
                    # Single tolerated executor-stall gap (BOTH clocks <= 0.50 s): resume window
                    # WITHOUT crediting gap duration, and raise this dwell's hard cap to 3.0 s.
                    st["still_gap_used"] = True
                    st["still_last_t"] = eff_t
                    st["still_last_raw_stamp"] = float(stamp_s)
                    st["still_last_recv_ros"] = float(recv_t)
                    st["still_last_was_pre_epoch"] = bool(aligned_t < epoch_t or recv_t < epoch_t)
                    st["still_last_w"] = float(abs_w)
                    st["still_last_v"] = float(abs_v)
                    base_cap_t = float(st.get("arrived_at", st.get("dwell_start_t", epoch_t)))
                    cur_cap = st.get("hard_cap_until")
                    new_cap = max(
                        float(cur_cap) if cur_cap is not None else (base_cap_t + 2.0),
                        base_cap_t + 3.0,
                    )
                    st["hard_cap_until"] = new_cap
                    self.observe_until = max(float(getattr(self, "observe_until", 0.0)), new_cap)
                else:
                    st["still_start_t"] = eff_t
                    st["still_last_t"] = eff_t
                    st["still_last_raw_stamp"] = float(stamp_s)
                    st["still_last_recv_ros"] = float(recv_t)
                    st["still_last_was_pre_epoch"] = bool(aligned_t < epoch_t or recv_t < epoch_t)
                    st["still_last_w"] = float(abs_w)
                    st["still_last_v"] = float(abs_v)
                    st["still_window_s"] = 0.0
        return fresh, abs_w, abs_v, float(st["still_window_s"])

    def _compute_nflb_arrival_headings(self, nflb_goal):
        """Compute and queue `arrival_scan_headings` from live settled `_pose()` (C2/C3b/C4)."""
        nflb_mgr = getattr(self, "_nflb", None)
        if nflb_mgr is None or self.map_msg is None:
            self._nflb_sweep_active = False
            return []
        try:
            rx, ry, ryaw = self._pose()
            g_arr, res_g, orig_g = self.grid_info()
            raised_z = (
                self.raised.z_min_grid(g_arr.shape, res_g, orig_g, key=self.map_version)
                if self.raised is not None and hasattr(self.raised, "z_min_grid") else None
            )
            if bool(getattr(self, "nflb_heading_set_cover_enabled", False)):
                scene_g = None
                mkey = (self.map_version, "raw")
            else:
                scene_g = (
                    self.raised.augment(g_arr, res_g, orig_g, key=self.map_version)
                    if self.raised is not None else g_arr
                )
                mkey = (self.map_version, self.raised.version if self.raised is not None else 0)
            eff_scan_w = float(getattr(self, "scan_w", 0.53) or 0.53)
            max_w_val = float(getattr(self, "max_w", eff_scan_w) or eff_scan_w)
            eff_scan_w = min(eff_scan_w, max_w_val)
            h_kw = dict(
                grid=g_arr, resolution=res_g, origin=orig_g,
                scene_grid=scene_g, raised_z_min=raised_z,
                camera_k=self.camera_k,
                width_px=self.camera_width_px, height_px=self.camera_height_px,
                map_key=mkey,
                scan_w=eff_scan_w,
            )
            if bool(getattr(self, "nflb_yaw_departure_opt_enabled", False)):
                nxt_fn = getattr(nflb_mgr, "next_tour_xy", None)
                if callable(nxt_fn):
                    h_kw["next_xy"] = nxt_fn(exclude_pose=nflb_goal)
            headings = nflb_mgr.arrival_scan_headings(
                nflb_goal, (rx, ry), ryaw, self.scan_half_fov(), **h_kw
            )
            n_arr = len(headings)
            l2_stop = None
            if bool(getattr(self, "nflb_near_stop_merge_enabled", False)):
                self._nflb_l2_merge = None
                ns_fn = getattr(nflb_mgr, "near_stop_merge_headings", None)
                if callable(ns_fn):
                    ns_h = ns_fn(
                        nflb_goal, (rx, ry), float(headings[-1]) if headings else float(ryaw),
                        self.scan_half_fov(), existing_headings=tuple(float(h) for h in headings), **h_kw
                    )
                    if ns_h:
                        l2_stop = self._nflb_l2_merged_stop(nflb_mgr, nflb_goal)
                        headings = list(headings) + [float(h) for h in ns_h]
                        self.event("nflb_near_stop_merge", arrival_headings=int(n_arr),
                                   **(getattr(nflb_mgr, "last_near_stop_merge", None) or {}))
            if headings:
                legs = [("scan", float(h)) for h in headings]
                self.sweep_queue.clear()
                self.sweep_queue.extend(legs)
                if getattr(self, "_arrival_relook", None):
                    self._arrival_relook.scan_generation += 1
                if l2_stop is not None:
                    self._nflb_l2_merge = dict(stop=l2_stop, legs=legs[n_arr:])
                self._nflb_sweep_active = True
                return list(headings)
            self._nflb_sweep_active = False
            return []
        except TransformException:
            self._nflb_sweep_active = False
            return []

    @staticmethod
    def _nflb_l2_merged_stop(mgr, goal):
        """The tour stop L2 (`near_stop_merge_headings`) merged: the first undone stop after `goal`."""
        g_xy = goal.xy if goal is not None else None
        for p_t in getattr(mgr, "tour", None) or ():
            if goal is not None and (
                p_t is goal
                or (g_xy is not None
                    and math.hypot(float(p_t.xy[0]) - float(g_xy[0]), float(p_t.xy[1]) - float(g_xy[1])) <= 1e-3)
            ):
                continue
            if mgr._is_pose_done(p_t):
                continue
            return p_t
        return None

    def _nflb_l2_merge_already_done(self):
        """L2 (`nflb_near_stop_merge_enabled`, sector-turn path): just before the first near-stop merge heading
        queued at this arrival runs, re-check the merged stop on the LIVE seen state. When the ordinary arrival
        observations (e.g. the first frames at the arrival yaw) or an earlier merge heading already completed it,
        the remaining merge headings (an extra small-turn dwell or a turn back) are dropped. Only the exact queue
        entries L2 appended at this arrival count (identity), so any other queue is never touched."""
        l2 = getattr(self, "_nflb_l2_merge", None)
        if (l2 is None or not bool(getattr(self, "nflb_near_stop_merge_enabled", False))
                or bool(getattr(self, "nflb_fast_scan_turn_enabled", False))):
            return False
        legs = l2["legs"]
        q = list(self.sweep_queue)
        if len(q) > len(legs):
            return False                                    # arrival headings still queued
        if not q or any(a is not b for a, b in zip(q, legs[len(legs) - len(q):])):
            self._nflb_l2_merge = None                      # queue finished or rebuilt
            return False
        mgr = getattr(self, "_nflb", None)
        stop = l2["stop"]
        if mgr is None or stop is None or not mgr._is_pose_done(stop):
            return False
        self._nflb_l2_merge = None
        self.event("nflb_near_stop_merge_skipped", headings=len(q),
                   next_x=round(float(stop.xy[0]), 2), next_y=round(float(stop.xy[1]), 2))
        return True

    def _cancel_nflb_dwell_timer(self):
        tmr = getattr(self, "_nflb_dwell_timer", None)
        self._nflb_dwell_timer = None
        if tmr is not None:
            try:
                tmr.cancel()
            except Exception:
                pass
            destroy_fn = getattr(self, "destroy_timer", None)
            if callable(destroy_fn):
                try:
                    destroy_fn(tmr)
                except Exception:
                    pass

    def _schedule_nflb_dwell_dispatch(self, delay_s):
        """C5: Arm a one-shot ROS timer to wake dispatch right at dwell expiry (no 5 Hz polling lag)."""
        if not bool(getattr(self, "nflb_still_gated_dwell_enabled", False)):
            return False
        self._cancel_nflb_dwell_timer()
        if getattr(self, "finished", False) or getattr(self, "rec", None) is not None:
            return False
        delay = float(delay_s)
        if not math.isfinite(delay):
            return False
        create_fn = getattr(self, "create_timer", None)
        if not callable(create_fn):
            return False
        period = max(0.005, delay)
        try:
            self._nflb_dwell_timer = create_fn(period, self._on_nflb_dwell_expired)
            return True
        except Exception:
            self._nflb_dwell_timer = None
            return False

    def _on_nflb_dwell_expired(self):
        self._cancel_nflb_dwell_timer()
        if getattr(self, "finished", False) or getattr(self, "rec", None) is not None:
            return
        if bool(getattr(self, "_in_tick", False)):
            return
        if getattr(self, "_nflb_arrival_pending", None) is not None:
            self._tick_nflb_arrival_settle(from_odom=False)
        if getattr(self, "_nflb_arrival_pending", None) is not None:
            return
        if getattr(self, "goal", None) is not None or bool(getattr(self, "pending", False)):
            return
        now_t = float(self.now())
        if now_t + 1e-3 < float(getattr(self, "observe_until", 0.0)):
            self._schedule_nflb_dwell_dispatch(float(self.observe_until) - now_t)
            return
        self.tick()

    def _send_nflb_zero_brake(self):
        brake = getattr(self, "_brake_velocity", None)
        if (getattr(self, "run_meta_diagnostics_enabled", False) is True
                and getattr(self, "_terminal_stopping", False)):
            # cancel() is retiring a direct turn. stop_once publishes this zero
            # after the stop latch. Keep the separate recovery brake below.
            brake = None
        if callable(brake):
            brake()
        if getattr(self, "recovery_pub", None) is not None and callable(getattr(self, "_send_recovery", None)):
            try:
                self._send_recovery(0.0, 0.0)
            except Exception:
                pass

    def _tick_nflb_arrival_settle(self, *, from_odom=False):
        """C2 + C5: Defer `arrival_scan_headings` until fresh stillness, then require a CONTINUOUS
        >= 0.50 s fresh stillness window (`|w| < 0.15, v < 0.03`) before crediting/releasing.
        Hard cap 2.0 s: if stillness is never reached, log and move on WITHOUT crediting observed.
        """
        st = getattr(self, "_nflb_arrival_pending", None)
        if st is None:
            return False
        now_t = float(self.now())
        if (getattr(self, "finished", False) or getattr(self, "rec", None) is not None
                or getattr(self, "goal", None) is not None or bool(getattr(self, "pending", False))
                or getattr(self, "started", None) is None or (now_t - float(self.started)) >= float(self.limit)):
            self._nflb_arrival_pending = None
            self._cancel_nflb_dwell_timer()
            return False

        kind = st.get("kind", "arrival")
        fresh, abs_w, abs_v, still_s = self._update_nflb_still_window(st, now_t)
        hard_cap = float(st.get("hard_cap_until", float(st["arrived_at"]) + 2.0))
        c5_on = bool(getattr(self, "nflb_still_gated_dwell_enabled", False))
        cap_hit = now_t >= hard_cap - 1e-6

        if not st.get("headings_computed", False):
            if fresh and abs_w < 0.15 and abs_v < 0.03:
                st["headings_computed"] = True
                st["settled_at"] = now_t
                headings = self._compute_nflb_arrival_headings(st["pose"])
                self.event(
                    "nflb_arrival_settled",
                    settle_s=round(max(0.0, now_t - float(st["arrived_at"])), 3),
                    abs_w=round(abs_w, 3),
                    abs_v=round(abs_v, 3),
                    fresh=True,
                    headings=len(headings),
                )
            elif cap_hit:
                nflb_mgr = getattr(self, "_nflb", None)
                pose = st.get("pose")
                if nflb_mgr is not None and pose is not None and getattr(nflb_mgr, "tour", None):
                    if math.hypot(nflb_mgr.tour[0].xy[0] - pose.xy[0], nflb_mgr.tour[0].xy[1] - pose.xy[1]) <= 0.15:
                        nflb_mgr.tour.pop(0)
                self.event(
                    "nflb_arrival_unsettled",
                    observed=False,
                    reason=("stale_odom" if not fresh else "still_moving"),
                    elapsed_s=round(max(0.0, now_t - float(st["arrived_at"])), 3),
                    abs_w=round(abs_w, 3) if math.isfinite(abs_w) else None,
                    abs_v=round(abs_v, 3) if math.isfinite(abs_v) else None,
                    still_window_s=round(still_s, 3),
                )
                self._nflb_arrival_pending = None
                self.sweep_queue.clear()
                self._nflb_sweep_active = False
                self.observe_until = max(float(st["prev_observe_until"]), now_t)
                if c5_on:
                    self._cancel_nflb_dwell_timer()
                return False
            else:
                self._send_nflb_zero_brake()
                if c5_on and getattr(self, "_nflb_dwell_timer", None) is None:
                    self._schedule_nflb_dwell_dispatch(max(0.02, hard_cap - now_t))
                return True

        req_dwell_s = max(0.50, float(getattr(self, "scan_dwell", 0.50)))
        elapsed_arr = now_t - float(st["arrived_at"])
        min_elapsed_s = req_dwell_s if (c5_on or kind == "scan_heading") else max(DWELL_MIN, req_dwell_s)
        still_ready = (
            bool(getattr(self, "nflb_settled_arrival_enabled", False))
            and fresh
            and still_s >= req_dwell_s - 1e-6
            and elapsed_arr >= min_elapsed_s - 1e-6
        )
        if still_ready:
            nflb_mgr = getattr(self, "_nflb", None)
            if kind == "arrival":
                if nflb_mgr is not None and st.get("pose") is not None:
                    nflb_mgr.mark_pose_completed(st["pose"])
                self.event(
                    "nflb_arrival_dwell_done",
                    observed=True,
                    elapsed_s=round(max(0.0, elapsed_arr), 3),
                    still_window_s=round(still_s, 3),
                )
            else:
                if st.get("is_last_heading", False):
                    self._nflb_sweep_active = False
                    try:
                        pos = self.robot().copy()
                        self.observed.append(pos)
                        if getattr(self, "strike_limit", 0) > 0 and not self.finished:
                            self._strike_at = np.asarray(pos, dtype=float).copy()
                    except (TransformException, AttributeError):
                        pass
                if callable(getattr(self, "_maybe_finish_gv_scan", None)):
                    self._maybe_finish_gv_scan()
                self.event(
                    "nflb_heading_dwell_done",
                    observed=True,
                    small_angle=bool(st.get("small_angle", False)),
                    elapsed_s=round(max(0.0, elapsed_arr), 3),
                    still_window_s=round(still_s, 3),
                )
            self._nflb_arrival_pending = None
            self.observe_until = max(float(st["prev_observe_until"]), now_t)
            if c5_on:
                if from_odom or bool(getattr(self, "_in_tick", False)):
                    self._schedule_nflb_dwell_dispatch(0.005)
                else:
                    self._cancel_nflb_dwell_timer()
            return False

        if cap_hit:
            extra_ev = {}
            if kind == "arrival":
                nflb_mgr = getattr(self, "_nflb", None)
                pose = st.get("pose")
                if nflb_mgr is not None and pose is not None and getattr(nflb_mgr, "tour", None):
                    if math.hypot(nflb_mgr.tour[0].xy[0] - pose.xy[0], nflb_mgr.tour[0].xy[1] - pose.xy[1]) <= 0.15:
                        nflb_mgr.tour.pop(0)
                self.sweep_queue.clear()
                self._nflb_sweep_active = False
                ev_name = "nflb_arrival_unsettled"
            else:
                if st.get("is_last_heading", False):
                    self._nflb_sweep_active = False
                if callable(getattr(self, "_maybe_finish_gv_scan", None)):
                    self._maybe_finish_gv_scan()
                ev_name = "nflb_heading_unsettled"
                extra_ev["small_angle"] = bool(st.get("small_angle", False))
            self.event(
                ev_name,
                observed=False,
                reason=("stale_odom" if not fresh else "still_moving"),
                elapsed_s=round(max(0.0, elapsed_arr), 3),
                abs_w=round(abs_w, 3) if math.isfinite(abs_w) else None,
                abs_v=round(abs_v, 3) if math.isfinite(abs_v) else None,
                still_window_s=round(still_s, 3),
                **extra_ev,
            )
            self._nflb_arrival_pending = None
            self.observe_until = max(float(st["prev_observe_until"]), now_t)
            if c5_on:
                if from_odom or bool(getattr(self, "_in_tick", False)):
                    self._schedule_nflb_dwell_dispatch(0.005)
                else:
                    self._cancel_nflb_dwell_timer()
            return False

        if not fresh or abs_w >= 0.15 or abs_v >= 0.03:
            self._send_nflb_zero_brake()
        if c5_on:
            rem_still = max(min_elapsed_s - elapsed_arr, req_dwell_s - still_s)
            rem_s = max(0.01, min(hard_cap - now_t, rem_still))
            if not from_odom or getattr(self, "_nflb_dwell_timer", None) is None:
                self._schedule_nflb_dwell_dispatch(rem_s)
        return True

    def _nflb_precomp_sig(self, now_t):
        raised = getattr(self, "raised", None)
        blocked_obj = getattr(self, "blocked", None)
        tiers = getattr(self, "tiers", None)
        mgr = getattr(self, "_nflb", None)
        tracks = getattr(self, "tracks", None) or {}
        conf_cnt = sum(1 for t in tracks.values() if isinstance(t, dict) and t.get("confirmed"))
        active_temp = tuple(sorted(
            (round(float(b[0]), 2), round(float(b[1]), 2), round(float(b[3]), 2))
            if len(b) >= 4 else (round(float(b[0]), 2), round(float(b[1]), 2), 0.0)
            for b in (getattr(self, "_temp_goal_blocks", ()) or ())
            if len(b) >= 3 and float(b[2]) > float(now_t)
        ))
        blocked_zones = getattr(blocked_obj, "zones", ()) or ()
        blocked_sig = tuple(sorted(
            (round(float(z[0]), 2), round(float(z[1]), 2), round(float(z[3]), 2))
            if (isinstance(z, (tuple, list)) and len(z) >= 4) else (str(z),)
            for z in blocked_zones
        ))
        bw = getattr(self, "bump_walls", None)
        bw_walls = getattr(bw, "walls", ()) or () if bw is not None else ()
        bw_sig = tuple(
            (
                round(float(w["p0"][0]), 3),
                round(float(w["p0"][1]), 3),
                round(float(w["p1"][0]), 3),
                round(float(w["p1"][1]), 3),
                round(float(w["n"][0]), 3),
                round(float(w["n"][1]), 3),
            )
            if isinstance(w, dict) and "p0" in w and "p1" in w and "n" in w
            else repr(w)
            for w in bw_walls
        )
        be = getattr(self, "bumper_escape", None)
        be_hits = len(getattr(be, "hits", ()) or ()) if be is not None else 0
        try:
            zone_wait = bool(self._zone_waiting()) if callable(getattr(self, "_zone_waiting", None)) else False
        except Exception:
            zone_wait = False
        return (
            int(getattr(self, "map_version", 0)),
            int(raised.version) if raised is not None else 0,
            len(raised.cells) if (raised is not None and getattr(raised, "cells", None)) else 0,
            blocked_sig,
            len(getattr(blocked_obj, "contacts", ()) or ()),
            len(getattr(blocked_obj, "failed_regions", ()) or ()),
            active_temp,
            bw_sig,
            be_hits,
            zone_wait,
            getattr(self, "room_reg", None) is not None,
            int(getattr(tiers, "tier", 0)) if tiers is not None else 0,
            len(tracks),
            conf_cnt,
            len(getattr(mgr, "failed_poses", ()) or ()) if mgr is not None else 0,
            len(getattr(mgr, "visited_poses", ()) or ()) if mgr is not None else 0,
            len(getattr(mgr, "seen_face_bins", ()) or ()) if mgr is not None else 0,
            len(getattr(mgr, "weak_seen_face_bins", ()) or ()) if mgr is not None else 0,
        )

    def _nflb_live_pose_valid(self, pose, grid, res, origin, robot, now_t, *, pre_cost_s=None):
        """Re-validate a cached NFLB pose against ALL live goal filters (BumpWalls, blocked/temp
        blocks, continuous clearance, raised obstacles, tiers.safe_hops, nav-graph reachability)
        AND live final affordability & O1 tier selection. Fails closed (returns False) on any
        ambiguity so the caller recomputes normally through full `next_pose`.
        """
        mgr = getattr(self, "_nflb", None)
        if mgr is None or pose is None or mgr._is_pose_done(pose):
            return False
        xy = (float(pose.xy[0]), float(pose.xy[1]))
        if self.blocked.blocks(xy):
            return False
        if getattr(self, "_region_guard", None) and self._region_guard.reserved(xy):
            return False
        temp_blocked = getattr(self, "_temp_blocked", None)
        if callable(temp_blocked) and temp_blocked(xy, float(now_t)):
            return False
        # Live _allowed check (BumpWalls, bumper_escape, fast_escape approach_mask, zone_waiting, room)
        allowed_fn = getattr(self, "_allowed", None)
        if callable(allowed_fn):
            try:
                if not bool(allowed_fn(xy)[0]):
                    return False
            except Exception:
                return False
        else:
            bw = getattr(self, "bump_walls", None)
            if bw is not None and getattr(bw, "walls", None):
                try:
                    if bool(bw.beyond(np.asarray([xy], dtype=float))[0]):
                        return False
                except Exception:
                    return False
        # Live clearance + raised + reachability + affordability on CURRENT raised-augmented scene_g
        if grid is None or res is None or origin is None:
            if getattr(self, "map_msg", None) is None:
                return False
            try:
                grid, res, origin = self.grid_info()
            except Exception:
                return False
        try:
            from scipy.sparse.csgraph import dijkstra as _cs_dijkstra
            from nflb_sweep import (
                _bordered_clearance_m,
                _build_nav_graph,
                _known_free_mask,
                _reachable_free_mask,
                _snap_robot_to_nav_graph,
                _snap_to_nav_graph,
                _world_to_rc,
                continuous_min_rect_clearance_m,
            )

            raised = getattr(self, "raised", None)
            scene_g = raised.augment(grid, res, origin, key=self.map_version) if raised is not None else grid
            scene_free = _known_free_mask(scene_g)
            arr = np.array([[xy[0], xy[1]]], dtype=np.float64)
            virt_clr = max(0.32, float(getattr(self, "virtual_clearance", 0.44) or 0.44))
            reach_clr = max(0.27, float(getattr(self, "tsp_clearance", 0.27) or 0.27))
            min_edge_clr = max(0.34, float(getattr(mgr, "min_view_clr_m", 0.34) or 0.34))
            raised_r = max(0.35, float(getattr(self, "nflb_raised_cancel_radius_m", 0.35) or 0.35))

            gm_fn = getattr(self, "_goal_mask", None)
            if callable(gm_fn):
                if not bool(gm_fn(arr, scene_g, res, origin, max(0.0, min_edge_clr - float(res)), virt_clr, soft=True)[0]):
                    return False
            rect_d = float(
                continuous_min_rect_clearance_m(
                    arr, scene_free, res, origin, search_radius_m=min_edge_clr + float(res)
                )[0]
            )
            if rect_d < min_edge_clr - 1e-9:
                return False
            if raised is not None and getattr(raised, "cells", None):
                rnm = getattr(self, "_raised_near_metric", None)
                if callable(rnm) and bool(rnm(arr, raised_r)[0]):
                    return False
                off_r = getattr(self, "_off_raised", None)
                if callable(off_r):
                    hb = getattr(self, "heartbeat", None) or getattr(self, "_exec_heartbeat", None)
                    try:
                        safe_sub = off_r([arr[0]], heartbeat=hb)
                    except TypeError:
                        safe_sub = off_r([arr[0]])
                    if not safe_sub:
                        return False
            tiers = getattr(self, "tiers", None)
            if tiers is not None and not tiers.safe_hops(self, robot, [pose], key=lambda p: p.xy):
                return False

            # Live reachability on current scene_g at reach_clr
            fm = _reachable_free_mask(scene_g, res, origin, robot)
            if not np.any(fm):
                return False
            pr, pc = _world_to_rc(arr, res, origin)
            fh, fw = fm.shape
            if not (0 <= int(pr[0]) < fh and 0 <= int(pc[0]) < fw and bool(fm[int(pr[0]), int(pc[0])])):
                return False
            clr_m = _bordered_clearance_m(fm, res)
            nav_step = max(1, int(round(0.15 / max(float(res), 1e-3))))
            nav_clr_req = min(float(reach_clr), float(min_edge_clr))
            g_nav, n_xy, n_clr, s_nd, _, _, _ = _build_nav_graph(
                fm, clr_m, res, origin, robot,
                nav_clr_m=nav_clr_req,
                nav_step=nav_step,
            )
            if g_nav is None or s_nd < 0 or not len(n_xy):
                return False
            max_snap_m = 1.5 * float(res) * float(nav_step)
            eff_nav_clr = min(nav_clr_req, float(np.min(n_clr)))
            r_nd, r_off_m = _snap_robot_to_nav_graph(
                (float(robot[0]), float(robot[1])), n_xy, s_nd, fm, clr_m, res, origin,
                max_snap_m=max_snap_m, min_clr_m=eff_nav_clr,
            )
            p_nd, p_off_m = _snap_to_nav_graph(
                xy, n_xy, fm, clr_m, res, origin,
                max_snap_m=max_snap_m, min_clr_m=eff_nav_clr,
            )
            if r_nd < 0 or p_nd < 0:
                return False
            dist_row = _cs_dijkstra(g_nav, directed=False, indices=int(r_nd))
            geo_d = float(dist_row[int(p_nd)])
            if not math.isfinite(geo_d):
                return False

            # Fail-closed final affordability & O1 tier selection re-check:
            # Reject lower-tier / verify / tail / best-effort cached poses so full `next_pose`
            # always runs the complete O1 tier-rank & Stage-3 affordability selection.
            if (int(getattr(pose, "tier", 1)) != 1
                    or bool(getattr(pose, "is_verify", False))
                    or bool(getattr(pose, "is_tail", False))
                    or bool(getattr(mgr, "last_best_effort", False))):
                return False
            if getattr(mgr, "tour", None):
                t0 = mgr.tour[0]
                if math.hypot(float(t0.xy[0]) - xy[0], float(t0.xy[1]) - xy[1]) > 0.05:
                    return False
            if bool(getattr(mgr, "budget_aware", False)):
                started_t = getattr(self, "started", None)
                if started_t is None:
                    return False
                limit_s = float(getattr(self, "limit", 600.0) or 600.0)
                rem_s = max(0.0, (float(started_t) + limit_s) - float(now_t))
                if rem_s <= 1e-6:
                    return False
                net_budget_s = max(0.0, rem_s - float(getattr(mgr, "budget_reserve_s", 10.0) or 0.0))
                stop_fix = float(getattr(mgr, "stop_fixed_s", 10.0) or 0.0)
                s_per_m = float(getattr(mgr, "travel_s_per_m", 3.5) or 0.0)
                live_dist_m = max(
                    0.0,
                    geo_d
                    + (float(r_off_m) if math.isfinite(float(r_off_m)) else 0.0)
                    + (float(p_off_m) if math.isfinite(float(p_off_m)) else 0.0),
                )
                eff_cost_s = stop_fix + s_per_m * live_dist_m
                if pre_cost_s is not None and math.isfinite(float(pre_cost_s)):
                    eff_cost_s = max(eff_cost_s, float(pre_cost_s))
                pose_pm = float(getattr(pose, "path_m", 0.0) or 0.0)
                if math.isfinite(pose_pm) and pose_pm > 0.0:
                    eff_cost_s = max(eff_cost_s, stop_fix + s_per_m * pose_pm)
                if eff_cost_s > net_budget_s + 1e-6:
                    return False
            return True
        except Exception:
            return False

    def _nflb_precompute_next(self):
        """C5 (dormant, OFF in arm): Pre-compute next NFLB pose during final dwell."""
        if not (bool(getattr(self, "nflb_precompute_next_enabled", False))
                and bool(getattr(self, "nflb_enabled", False))):
            return None
        mgr = getattr(self, "_nflb", None)
        if (mgr is None or self.map_msg is None or getattr(self, "finished", False)
                or getattr(self, "rec", None) is not None or getattr(self, "started", None) is None
                or getattr(self, "goal", None) is not None or bool(getattr(self, "pending", False))
                or bool(getattr(self, "sweep_queue", None))
                or getattr(self, "_nflb_direct_turn", None) is not None):
            return None
        now_t = float(self.now())
        if now_t >= float(getattr(self, "observe_until", 0.0)):
            return None
        if now_t - float(self.started) >= float(self.limit):
            return None
        tracks = getattr(self, "tracks", None) or {}
        if sum(1 for t in tracks.values() if isinstance(t, dict) and t.get("confirmed")) >= int(getattr(self, "target_count", 3)):
            return None
        if any(isinstance(t, dict) and not t.get("confirmed") and t.get("stamps") and now_t - float(t["stamps"][-1]) < 2.0 for t in tracks.values()):
            return None
        sig = self._nflb_precomp_sig(now_t)
        cur = getattr(self, "_nflb_precomp", None)
        if cur is not None and cur[1] == sig and (now_t - float(cur[2])) <= 1.2:
            return cur[0]
        try:
            robot = np.asarray(self.robot(), dtype=float)[:2]
            grid, res, origin = self.grid_info()
        except (TransformException, AttributeError, ValueError, TypeError):
            return None
        pose = self._nflb_pick_pose(grid, res, origin, robot)
        if pose is None:
            self._nflb_precomp = None
            return None
        pre_cost_s = getattr(mgr, "last_head_cost_s", None)
        if pre_cost_s is not None and not math.isfinite(float(pre_cost_s)):
            pre_cost_s = None
        self._nflb_precomp = (pose, sig, now_t, (float(robot[0]), float(robot[1])), pre_cost_s)
        return pose

    def _consume_nflb_precomputed(self, robot, now_t, *, grid=None, res=None, origin=None):
        """Return pre-computed NFLB pose iff signature, ALL live filters, affordability & tier pass."""
        rec = getattr(self, "_nflb_precomp", None)
        self._nflb_precomp = None
        if rec is None or not bool(getattr(self, "nflb_precompute_next_enabled", False)):
            return None
        pose, sig, pre_t, pre_xy = rec[:4]
        pre_cost_s = rec[4] if len(rec) >= 5 else None
        mgr = getattr(self, "_nflb", None)
        if mgr is None or pose is None:
            return None
        if float(now_t) - float(pre_t) > 1.5 or float(now_t) < float(pre_t) - 1e-6:
            return None
        if self._nflb_precomp_sig(now_t) != sig:
            return None
        if math.hypot(float(robot[0]) - float(pre_xy[0]), float(robot[1]) - float(pre_xy[1])) > 0.10:
            return None
        if not self._nflb_live_pose_valid(pose, grid, res, origin, robot, float(now_t), pre_cost_s=pre_cost_s):
            return None
        return pose

    def _stop_nflb_direct_turn(self, *, aborted=False):
        st = getattr(self, "_nflb_direct_turn", None)
        self._nflb_direct_turn = None
        tmr = getattr(self, "_nflb_turn_timer", None)
        self._nflb_turn_timer = None
        if tmr is not None:
            try:
                tmr.cancel()
            except Exception:
                pass
            destroy_fn = getattr(self, "destroy_timer", None)
            if callable(destroy_fn):
                try:
                    destroy_fn(tmr)
                except Exception:
                    pass
        if st is not None:
            self._send_nflb_zero_brake()
            if aborted:
                self._nflb_sweep_active = False

    def _finish_nflb_direct_turn(self, *, observed=True, timed_out=False, still_s=0.0):
        st = getattr(self, "_nflb_direct_turn", None)
        prev_obs_until = float(st.get("prev_observe_until", 0.0)) if isinstance(st, dict) else 0.0
        self._stop_nflb_direct_turn(aborted=False)
        now_t = float(self.now())
        self.observe_until = max(prev_obs_until, now_t)
        self.need_scan = self.force_scan
        self._scan_abort_count = 0
        self._scan_abort_pose = None
        if not self.sweep_queue:
            self._nflb_sweep_active = False
            if bool(observed):
                try:
                    pos = self.robot().copy()
                    self.observed.append(pos)
                    if getattr(self, "strike_limit", 0) > 0 and not self.finished:
                        self._strike_at = np.asarray(pos, dtype=float).copy()
                except (TransformException, AttributeError):
                    pass
        self.event(
            "nflb_fast_turn",
            observed=bool(observed),
            timed_out=bool(timed_out),
            still_window_s=round(float(still_s), 3),
            queue_left=len(self.sweep_queue),
        )
        if bool(getattr(self, "nflb_still_gated_dwell_enabled", False)):
            self._schedule_nflb_dwell_dispatch(0.005)

    def _start_nflb_direct_turn(self, target_yaw):
        """C4 (dormant when OFF in arm): Direct closed-loop /cmd_vel discrete NFLB turn
        strictly guarded by live local costmap, fresh ROS-stamped odom, advancing ROS clock,
        `<= min(scan_w, max_w)`, and continuous `>= 0.50 s` stillness dwell before crediting.
        """
        try:
            _, _, h = self._pose()
        except TransformException:
            self._nflb_sweep_active = False
            return False
        now_t = float(self.now())
        delta = float(sweep.wrap(float(target_yaw) - float(h)))
        cm_state = self._nflb_local_costmap_state(now_t)
        if cm_state == "lethal" or (abs(delta) >= 0.07 and self._defer_blocked_scan()):
            self._send_nflb_zero_brake()
            self._nflb_sweep_active = False
            self.event("nflb_fast_turn_aborted", reason="local_costmap_lethal")
            return False
        scan_w_val = float(getattr(self, "scan_w", 0.53) or 0.53)
        max_w_val = float(getattr(self, "max_w", scan_w_val) or scan_w_val)
        w_max = max(0.15, min(scan_w_val, max_w_val))
        timeout_s = max(6.0, abs(delta) / max(0.10, w_max) * 2.5 + 4.0)
        prev_obs_until = float(getattr(self, "observe_until", 0.0))
        self._stop_nflb_direct_turn(aborted=False)
        already_aligned = abs(delta) < 0.07
        self._nflb_direct_turn = dict(
            target_yaw=float(target_yaw),
            start_t=now_t,
            last_t=now_t,
            last_w=0.0,
            prev_err=delta,
            w_max=w_max,
            timeout_s=timeout_s,
            phase=("dwelling" if already_aligned else "turning"),
            prev_observe_until=prev_obs_until,
            dwell_epoch_t=(now_t if already_aligned else None),
            dwell_start_t=(now_t if already_aligned else None),
            hard_cap_until=(now_t + 2.0 if already_aligned else None),
            still_start_t=None,
            still_last_t=None,
            still_window_s=0.0,
            timed_out=False,
        )
        if already_aligned:
            self.observe_until = max(prev_obs_until, now_t + 2.0)
            self._send_nflb_zero_brake()
        self.last_nav = now_t
        self.action_kind = "scan"
        self.action_start = now_t
        create_fn = getattr(self, "create_timer", None)
        if callable(create_fn):
            try:
                self._nflb_turn_timer = create_fn(
                    0.05, self._tick_nflb_direct_turn, clock=Clock(clock_type=ClockType.STEADY_TIME)
                )
            except Exception:
                self._nflb_turn_timer = None
        self._tick_nflb_direct_turn()
        return True

    def _tick_nflb_direct_turn(self, *, from_odom=False):
        st = getattr(self, "_nflb_direct_turn", None)
        if st is None:
            return
        now_t = float(self.now())
        if (getattr(self, "finished", False) or getattr(self, "rec", None) is not None
                or getattr(self, "started", None) is None
                or (now_t - float(self.started)) >= float(self.limit)
                or (callable(getattr(self, "_robot_offline", None)) and self._robot_offline())
                or sum(t["confirmed"] for t in self.tracks.values()) >= self.target_count
                or any(not t["confirmed"] and t["stamps"] and now_t - t["stamps"][-1] < 2.0 for t in self.tracks.values())):
            self.sweep_queue.clear()
            self._stop_nflb_direct_turn(aborted=True)
            return
        try:
            _, _, h = self._pose()
        except TransformException:
            self.sweep_queue.clear()
            self._stop_nflb_direct_turn(aborted=True)
            return
        self.last_nav = now_t

        if st["phase"] == "turning":
            # 1) Live local costmap / safety guard on EVERY tick before any velocity command
            cm_state = self._nflb_local_costmap_state(now_t)
            if cm_state == "lethal":
                self.sweep_queue.clear()
                self._stop_nflb_direct_turn(aborted=True)
                self.event("nflb_fast_turn_aborted", reason="local_costmap_lethal")
                return
            if cm_state == "stale":
                st["last_w"] = 0.0
                self._send_nflb_zero_brake()
                return

            # 2) Require fresh unclamped ROS-stamped odom AND strictly advancing ROS clock
            fresh, abs_w, _abs_v, _stamp_s = self._nflb_fresh_odom_sample(now_t)
            raw_dt = now_t - float(st["last_t"])
            if not fresh or raw_dt <= 1e-9:
                st["last_w"] = 0.0
                self._send_nflb_zero_brake()
                return
            if raw_dt > 0.50:
                st["last_w"] = 0.0
                st["last_t"] = now_t
                self._send_nflb_zero_brake()
                return

            err = float(sweep.wrap(float(st["target_yaw"]) - float(h)))
            timed_out = (now_t - float(st["start_t"])) >= float(st["timeout_s"])
            stop_tol = min(0.14, max(0.045, 0.5 * (abs_w * abs_w) / 1.25))
            crossed = (float(st["prev_err"]) * err <= 0.0) and (abs(err) < 0.30)
            if abs(err) <= stop_tol or crossed or timed_out:
                st["phase"] = "dwelling"
                st["dwell_epoch_t"] = now_t
                st["dwell_start_t"] = now_t
                st["hard_cap_until"] = now_t + 2.0
                st["still_start_t"] = None
                st["still_last_t"] = None
                st["still_window_s"] = 0.0
                st["timed_out"] = bool(timed_out)
                st["last_w"] = 0.0
                self.observe_until = max(float(st.get("prev_observe_until", 0.0)), now_t + 2.0)
                self._send_nflb_zero_brake()
                self._update_nflb_still_window(st, now_t)
                return

            dt = min(0.15, raw_dt)
            w_max = float(st["w_max"])
            w_des = math.copysign(min(w_max, max(0.25, 2.2 * abs(err))), err)
            max_dw = 2.2 * dt
            w_prev = float(st["last_w"])
            w_cmd = max(-w_max, min(w_max, w_prev + max(-max_dw, min(max_dw, w_des - w_prev))))
            st["last_w"] = w_cmd
            st["last_t"] = now_t
            st["prev_err"] = err
            if getattr(self, "recovery_pub", None) is not None and callable(getattr(self, "_send_recovery", None)):
                self._send_recovery(0.0, w_cmd)
            return

        # "dwelling" phase: brake to zero and require CONTINUOUS >= 0.50 s fresh stillness
        # (`|w| < 0.15, v < 0.03`) before crediting observed; hard cap 2.0 s leaves unobserved.
        fresh, abs_w, abs_v, still_s = self._update_nflb_still_window(st, now_t)
        if not fresh or abs_w >= 0.15 or abs_v >= 0.03:
            self._send_nflb_zero_brake()
        req_dwell_s = max(0.50, float(getattr(self, "scan_dwell", 0.50)))
        if fresh and not st.get("timed_out", False) and still_s >= req_dwell_s - 1e-6:
            self._finish_nflb_direct_turn(observed=True, timed_out=False, still_s=still_s)
            return
        hard_cap = float(st.get("hard_cap_until", float(st.get("dwell_start_t", now_t)) + 2.0))
        if now_t >= hard_cap - 1e-6:
            self.event(
                "nflb_fast_turn_unobserved",
                observed=False,
                reason=("stale_odom" if not fresh else "still_moving"),
                elapsed_s=round(max(0.0, now_t - float(st.get("dwell_start_t", now_t))), 3),
                abs_w=round(abs_w, 3) if math.isfinite(abs_w) else None,
                abs_v=round(abs_v, 3) if math.isfinite(abs_v) else None,
                still_window_s=round(still_s, 3),
            )
            self._finish_nflb_direct_turn(observed=False, timed_out=bool(st.get("timed_out", False)), still_s=still_s)

    def _nflb_skip_tiny_hop(self, pose, robot) -> bool:
        """v4: True when `pose` (the NFLB tour head) is a single-patch stop closer than nflb_tiny_hop_skip_m.

        The stop is marked done in the planner (the same `mark_pose_completed` a finished stop gets, so its
        patch stays in the unseen universe for later re-plans) and the caller picks the next stop. Never the
        last stop of the tour, never a weak-seen verify stop; 0 = off."""
        lim = float(getattr(self, "nflb_tiny_hop_skip_m", 0.0) or 0.0)
        mgr = getattr(self, "_nflb", None)
        if not lim > 0.0 or pose is None or mgr is None:
            return False
        if int(getattr(pose, "patch_count", 0)) > 1 or bool(getattr(pose, "is_verify", False)):
            return False
        tour = list(getattr(mgr, "tour", None) or ())
        if len(tour) < 2 or math.hypot(tour[0].xy[0] - pose.xy[0], tour[0].xy[1] - pose.xy[1]) > 0.15:
            return False
        try:
            hop = math.hypot(float(pose.xy[0]) - float(robot[0]), float(pose.xy[1]) - float(robot[1]))
        except (TypeError, ValueError, IndexError):
            return False
        if not hop < lim:
            return False
        mgr.mark_pose_completed(pose)
        if len(getattr(mgr, "tour", None) or ()) >= len(tour):
            return False
        self.event("nflb_tiny_hop_skip", x=round(float(pose.xy[0]), 2), y=round(float(pose.xy[1]), 2),
                   patches=int(getattr(pose, "patch_count", 0)), tier=int(getattr(pose, "tier", 0)),
                   hop_m=round(hop, 2), limit_m=round(lim, 2), tour_left=len(mgr.tour))
        return True

    def _nflb_should_trigger(self, has_frontiers: bool) -> bool:
        """Trigger NFLB tail sweep when frontiers are exhausted, (confirmed >= 2 & elapsed >= nflb_after_s), or optional A300 backstop."""
        if not bool(getattr(self, "nflb_enabled", False)):
            return False
        if getattr(self, "finished", False) or getattr(self, "rec", None) is not None:
            return False
        started = getattr(self, "started", None)
        if started is None:
            return False
        tracks = getattr(self, "tracks", None) or {}
        confirmed_cnt = sum(1 for t in tracks.values() if isinstance(t, dict) and t.get("confirmed"))
        if confirmed_cnt >= int(getattr(self, "target_count", 3)):
            return False
        if not has_frontiers:
            return True
        elapsed = max(0.0, float(self.now()) - float(started))
        any_after_s = float(getattr(self, "nflb_any_confirmed_after_s", 0.0) or 0.0)
        if any_after_s > 0.0 and elapsed >= any_after_s:
            return True
        after_s = float(getattr(self, "nflb_after_s", 300.0))
        return confirmed_cnt >= 2 and elapsed >= after_s

    def _nflb_observe_camera(self):
        mgr = self._nflb_ensure()
        if (mgr is None or self.map_msg is None
                or getattr(self, "_seen_cam_xy", None) is None
                or getattr(self, "_camera_yaw", None) is None):
            return 0
        try:
            g_arr, res_g, orig_g = self.grid_info()
        except Exception:
            return 0
        raised = getattr(self, "raised", None)
        scene_g = raised.augment(g_arr, res_g, orig_g, key=self.map_version) if raised is not None else g_arr
        raised_z = (
            raised.z_min_grid(g_arr.shape, res_g, orig_g, key=self.map_version)
            if raised is not None and hasattr(raised, "z_min_grid") else None
        )
        mkey = (getattr(self, "map_version", 0), raised.version if raised is not None else 0)
        # Positive, fresh odometry evidence required to certify a clean still view:
        # when `nflb_odom_skew_tolerant_enabled=True`, delegates to `_nflb_fresh_odom_sample`
        # (host receipt age <= 0.50 s + monotonic header progression relative to smoothed offset);
        # when False, requires raw header stamp in [now - 0.20 s, now + 0.05 s] and wall_age <= 1.0 s.
        # Anything else passes w_speed_rad_s=None so clean_seen_face_bins is NEVER certified.
        w_speed = None
        if bool(getattr(self, "nflb_odom_skew_tolerant_enabled", False)):
            try:
                now_ros = float(self.now())
            except Exception:
                now_ros = None
            fresh_o, abs_w_o, _abs_v_o, _st_o = self._nflb_fresh_odom_sample(now_ros)
            if fresh_o and math.isfinite(abs_w_o):
                w_speed = abs_w_o
        else:
            odom_ros_t = getattr(self, "odom_ros_t", None)
            odom_wall = float(getattr(self, "odom_wall", -1.0))
            raw_w = getattr(self, "odom_w", None)
            if (odom_ros_t is not None
                    and raw_w is not None
                    and odom_wall > 0.0
                    and math.isfinite(float(odom_ros_t))
                    and float(odom_ros_t) > 0.0
                    and math.isfinite(float(raw_w))):
                try:
                    now_ros = float(self.now())
                except Exception:
                    now_ros = None
                wall_age = time.monotonic() - odom_wall
                stamp_s = float(odom_ros_t)
                if (now_ros is not None
                        and math.isfinite(now_ros)
                        and (now_ros - 0.20) <= stamp_s <= (now_ros + 0.05)
                        and 0.0 <= wall_age <= 1.0):
                    w_speed = abs(float(raw_w))
        return mgr.observe_camera(
            self._seen_cam_xy, self._camera_yaw, g_arr, res_g, orig_g,
            scene_grid=scene_g,
            raised_z_min=raised_z,
            camera_k=getattr(self, "camera_k", None),
            width_px=getattr(self, "camera_width_px", None),
            height_px=getattr(self, "camera_height_px", None),
            map_key=mkey,
            w_speed_rad_s=w_speed,
        )

    def _nflb_f1r_candidate_ok(self, goal_filter, robot):
        """v11a.13 F1r last-call ranking only: a side-effect-free validity predicate. It applies the NFLB goal
        filter and the Tier-1 raised-hop chord test (`Tiers.hop_clear`) without emitting events, touching
        tier/blocking state or keeping the `_off_raised` stat counter. It never takes the probe or starvation
        fallbacks, so it can reject a pose the live filters would accept, never the reverse."""
        tiers = getattr(self, "tiers", None)

        def _ok(pose):
            zone_fn = getattr(self, "_zone_waiting", None)
            if callable(zone_fn) and zone_fn() and not getattr(self, "_zone_wait_logged", False):
                return False  # `_allowed` would log `zone_waiting_for_lock` once
            skipped0 = getattr(self, "raised_skipped_views", None)
            try:
                ok = bool(np.asarray(goal_filter(np.array([[float(pose.xy[0]), float(pose.xy[1])]])), dtype=bool)[0])
            finally:
                if skipped0 is not None:
                    self.raised_skipped_views = skipped0
            if ok and tiers is not None:
                ok = bool(tiers.hop_clear(self, robot, pose.xy))
            return ok

        return _ok

    @staticmethod
    def _nflb_latency_order_fields(mgr):
        """Item C: extra `nflb_plan` fields, only when the deterministic min-latency order is enabled (OFF: none)."""
        if not bool(getattr(mgr, "latency_order_deterministic_enabled", False)):
            return {}
        sts = list(getattr(mgr, "last_latency_order_stats", None) or [])
        return dict(
            lat_order_calls=len(sts),
            lat_order_units=int(sum(int(st.get("units", 0)) for st in sts)),
            lat_order_budget_hits=sum(1 for st in sts if st.get("budget_hit")),
            lat_order_safety_hits=sum(1 for st in sts if st.get("safety_hit")),
            lat_order_wall_ms=round(sum(float(st.get("wall_ms", 0.0)) for st in sts), 1),
        )

    def _queue_nflb_f1_events(self, mgr, decided_t):
        """v11a.13 F1r audit trail, step 1 (inside the planning callback): copy this call's `nflb_last_call`
        records into an in-memory FIFO queue, each stamped with its `decided_t`. No ROS log and no file I/O here."""
        recs = getattr(mgr, "last_f1_events", None) if bool(getattr(mgr, "last_call_enabled", False)) else None
        if not recs:
            return
        pend = getattr(self, "_nflb_f1_pending", None)
        if pend is None:
            pend = self._nflb_f1_pending = deque()
        for rec in recs:
            pend.append(dict(rec, decided_t=round(float(decided_t), 3)))

    def _flush_nflb_f1_events(self):
        """v11a.13 F1r audit trail, step 2: write the queued records, oldest first, through the normal event path
        (ROS log + events.jsonl). Called only by `_virtual_timer_tick` (the existing 1 Hz timer) and at the end of
        `finish`, never by a direct `_publish_virtual` call. Never raises: a record whose write fails is dropped,
        counted, and its `decided_t` kept, so audit I/O cannot block planning, recovery or shutdown."""
        pend = getattr(self, "_nflb_f1_pending", None)
        while pend:
            rec = dict(pend.popleft())
            try:
                self.event(str(rec.pop("event", "nflb_last_call")), **rec)
                self._nflb_f1_written = int(getattr(self, "_nflb_f1_written", 0)) + 1
            except Exception as exc:  # noqa: BLE001 - audit only; never propagate
                dropped = getattr(self, "_nflb_f1_dropped_t", None)
                if dropped is None:
                    dropped = self._nflb_f1_dropped_t = []
                dropped.append(rec.get("decided_t"))
                try:
                    self.get_logger().warning(
                        f"nflb_last_call audit record dropped (decided_t={rec.get('decided_t')}): "
                        f"{type(exc).__name__}: {exc}")
                except Exception:  # noqa: BLE001
                    pass

    def _finish_nflb_f1_audit(self):
        """v11a.13 F1r, end of `finish` (after stop / zero / cancel): flush what is left, then report once how many
        audit records were written and dropped (with the dropped records' `decided_t`). Never raises."""
        self._flush_nflb_f1_events()
        if not bool(getattr(self, "nflb_last_call_enabled", False)) or getattr(self, "_nflb_f1_reported", False):
            return
        self._nflb_f1_reported = True
        dropped = list(getattr(self, "_nflb_f1_dropped_t", None) or [])
        summary = dict(written=int(getattr(self, "_nflb_f1_written", 0)), dropped=len(dropped),
                       dropped_decided_t=dropped)
        try:
            self.event("nflb_last_call_audit", **summary)
        except Exception as exc:  # noqa: BLE001
            if getattr(self, "_auto_stop_delay", 0):
                self._auto_stop_failure = f"final audit write failed: {exc}"
            try:
                self.get_logger().error(f"nflb_last_call_audit {summary} not written: {type(exc).__name__}: {exc}")
            except Exception:  # noqa: BLE001
                pass

    def _nflb_pick_pose(self, grid, res, origin, robot):
        mgr = self._nflb_ensure()
        if mgr is None:
            return None
        from nflb_sweep import _bordered_clearance_m, _known_free_mask, _world_to_rc, continuous_min_rect_clearance_m

        now_t = float(self.now())
        raised = getattr(self, "raised", None)
        scene_g = raised.augment(grid, res, origin, key=self.map_version) if raised is not None else grid
        raised_z = (
            raised.z_min_grid(grid.shape, res, origin, key=self.map_version)
            if raised is not None and hasattr(raised, "z_min_grid") else None
        )
        mkey = (getattr(self, "map_version", 0), raised.version if raised is not None else 0)
        hb = getattr(self, "heartbeat", None) or getattr(self, "_exec_heartbeat", None)
        temp_blocked = getattr(self, "_temp_blocked", None)
        virt_clr = max(0.32, float(getattr(self, "virtual_clearance", 0.44) or 0.44))
        reach_clr = max(0.27, float(getattr(self, "tsp_clearance", 0.27) or 0.27))
        min_edge_clr = max(0.34, float(getattr(mgr, "min_view_clr_m", 0.34) or 0.34))
        raised_r = max(0.35, float(getattr(self, "nflb_raised_cancel_radius_m", 0.35) or 0.35))

        # Compute cell-edge clearance on CURRENT raised-augmented `scene_g` + exact continuous
        # occupied-rectangle distance for every boundary-band / cached pose (zero snap error).
        scene_free = _known_free_mask(scene_g)
        scene_edge_clr = _bordered_clearance_m(scene_free, res)
        sh, sw = scene_edge_clr.shape

        def _goal_filter(pts):
            arr = np.atleast_2d(np.asarray(pts, dtype=float))[:, :2]
            if not len(arr):
                return np.zeros(0, dtype=bool)
            rr, cc = _world_to_rc(arr, res, origin)
            in_b = (rr >= 0) & (rr < sh) & (cc >= 0) & (cc < sw)
            edge_d = np.zeros(len(arr), dtype=np.float64)
            edge_d[in_b] = scene_edge_clr[rr[in_b], cc[in_b]]

            # For NFLB goals, enforce the 0.34 m CONTINUOUS occupied-rectangle edge floor on current
            # raised-augmented `scene_g` and let NflbSweepPlanner's own per-patch clearance tiers
            # (0.42 m preferred -> 0.34 m fallback) pick wide poses where available without locking
            # out [0.34, 0.41) m aisles!
            ok = self._goal_mask(arr, scene_g, res, origin, max(0.0, min_edge_clr - float(res)), virt_clr, soft=True)
            ok &= edge_d >= (min_edge_clr - float(res))
            if not np.any(ok):
                return ok
            need_exact = np.flatnonzero(ok & ((len(arr) <= 8) | (edge_d < min_edge_clr + 1.5 * float(res))))
            if len(need_exact):
                rect_d = continuous_min_rect_clearance_m(
                    arr[need_exact], scene_free, res, origin, search_radius_m=min_edge_clr + float(res)
                )
                ok[need_exact] &= rect_d >= (min_edge_clr - 1e-9)
            if not np.any(ok):
                return ok
            if raised is not None and getattr(raised, "cells", None):
                ok_idx = np.flatnonzero(ok)
                ok[ok_idx] &= ~self._raised_near_metric(arr[ok_idx], raised_r)
            if not np.any(ok):
                return ok
            for idx in np.flatnonzero(ok):
                xy = (float(arr[idx, 0]), float(arr[idx, 1]))
                if getattr(self, "_region_guard", None) and self._region_guard.reserved(xy):
                    ok[idx] = False
                if self.blocked.blocks(xy) or (callable(temp_blocked) and temp_blocked(xy, now_t)) or not self._allowed(xy)[0]:
                    ok[idx] = False
            if np.any(ok) and raised is not None and getattr(raised, "cells", None):
                kept_idx = np.flatnonzero(ok)
                sub = [arr[i] for i in kept_idx]
                try:
                    safe_sub = self._off_raised(sub, heartbeat=hb)
                except TypeError:
                    safe_sub = self._off_raised(sub)
                safe_set = {(round(float(p[0]), 4), round(float(p[1]), 4)) for p in safe_sub}
                for i in kept_idx:
                    if (round(float(arr[i, 0]), 4), round(float(arr[i, 1]), 4)) not in safe_set:
                        ok[i] = False
            return ok

        tiers = getattr(self, "tiers", None)
        post_filter = None
        if tiers is not None:
            def _post_filter(poses):
                return tiers.safe_hops(self, robot, poses, key=lambda p: p.xy)
            post_filter = _post_filter

        # Eligibility key for empty-tour replan storm suppression and Tier-2 wall-refill negative cache.
        # Prune expired temp blocks at now_t BEFORE snapshotting so expiring restrictions invalidate immediately.
        active_temp = (
            self._active_temp_zones(now_t)
            if callable(getattr(self, "_active_temp_zones", None))
            else [(b[0], b[1], "temp_cooldown", b[3]) for b in (getattr(self, "_temp_goal_blocks", ()) or ()) if b[2] > now_t]
        )
        blocked_obj = getattr(self, "blocked", None)
        blocked_zones = getattr(blocked_obj, "zones", ()) or ()
        blocked_sig = tuple(sorted(
            (round(float(z[0]), 2), round(float(z[1]), 2), round(float(z[3]), 2))
            if (isinstance(z, (tuple, list)) and len(z) >= 4) else (str(z),)
            for z in blocked_zones
        ))
        temp_sig = tuple(sorted(
            (round(float(x), 2), round(float(y), 2), round(float(r), 2))
            for x, y, _, r in active_temp
        ))
        try:
            zone_wait = bool(self._zone_waiting()) if callable(getattr(self, "_zone_waiting", None)) else False
        except AttributeError:
            zone_wait = False
        elig_key = (
            blocked_sig,
            temp_sig,
            len(getattr(blocked_obj, "contacts", ()) or ()),
            len(getattr(blocked_obj, "failed_regions", ()) or ()),
            len(getattr(getattr(self, "bumper_escape", None), "hits", ()) or ()),
            len(getattr(getattr(self, "bump_walls", None), "walls", ()) or ()),
            zone_wait,
            getattr(self, "room_reg", None) is not None,
            int(getattr(tiers, "tier", 0)) if tiers is not None else 0,
            raised.version if raised is not None else 0,
            len(raised.cells) if (raised is not None and getattr(raised, "cells", None)) else 0,
        )

        started_t = getattr(self, "started", None)
        limit_s = float(getattr(self, "limit", 600.0) or 600.0)
        rem_time_s = max(0.0, (float(started_t) + limit_s) - now_t) if started_t is not None else None

        # Pure (side-effect-free) validity predicate: F1r last-call ranking and the L1 repair trial use it instead
        # of the live goal / post-select filters. None when both are OFF (unchanged call).
        f1r_ok = (
            self._nflb_f1r_candidate_ok(_goal_filter, robot)
            if (bool(getattr(mgr, "last_call_enabled", False))
                or bool(getattr(mgr, "replan_continuity_enabled", False))) else None
        )
        prev_replans = mgr.replan_count
        prev_inserts = int(getattr(mgr, "insert_count", 0))
        prev_repairs = int(getattr(mgr, "repair_count", 0))
        turn_kw = {}
        if bool(getattr(mgr, "turn_aware_leg_cost_enabled", False)):
            try:
                ryaw_l3 = float(self._pose()[2])
            except (TransformException, AttributeError, TypeError, ValueError):
                ryaw_l3 = float("nan")
            if math.isfinite(ryaw_l3):
                turn_kw["robot_yaw"] = ryaw_l3
        if getattr(self, "_k3", None):
            self._k3.probe = None
            if len(self._k3.stops) == self.nflb_local_streak_k:
                # Defer the probe until after the last tiny-hop skip, without calling the
                # stateful post-select filters, changing F1r inputs or planning twice.
                def bind(head, cost, valid, rank, promote, budget):
                    def allowed(other):
                        return valid(other) and (
                            f1r_ok is not None or self._nflb_f1r_candidate_ok(_goal_filter, robot)(other)
                        )

                    self._k3.probe = head, cost, allowed, rank, promote, budget

                turn_kw["streak_hook"] = bind
        if getattr(self, "nflb_turn_cost_and_skip_guard", False) or getattr(self, "nflb_unseen_face_yaw_bias", False):
            from nflb_yaw_guard import make_guard
            current_yaw = turn_kw.get("robot_yaw")
            if current_yaw is None and getattr(self, "nflb_turn_cost_and_skip_guard", False):
                try:
                    current_yaw = self._pose()[2]
                except (TransformException, AttributeError, IndexError, TypeError, ValueError):
                    current_yaw = None
            guard = make_guard(self, robot, now_t, current_yaw)
            if guard is not None:
                turn_kw["yaw_guard"] = guard
                if guard.turn and f1r_ok is None:
                    f1r_ok = self._nflb_f1r_candidate_ok(_goal_filter, robot)
        pose = _measured_with_heartbeat(
            self, "nflb_planning",
            lambda: mgr.next_pose(
                grid, res, origin, robot,
                scene_grid=scene_g,
                raised_z_min=raised_z,
                reach_clearance=reach_clr,
                goal_filter_fn=_goal_filter,
                post_select_filter_fn=post_filter,
                camera_k=getattr(self, "camera_k", None),
                width_px=getattr(self, "camera_width_px", None),
                height_px=getattr(self, "camera_height_px", None),
                half_fov_rad=self.scan_half_fov() if callable(getattr(self, "scan_half_fov", None)) else math.radians(30.0),
                map_key=mkey,
                heartbeat=hb,
                now_s=now_t,
                eligibility_key=elig_key,
                remaining_time_s=rem_time_s,
                candidate_ok_fn=f1r_ok,
                **turn_kw,
            ),
        )
        self._queue_nflb_f1_events(mgr, now_t)
        if mgr.replan_count > prev_replans:
            u_cnt = getattr(mgr, "last_universe_counts", None) or {}
            is_be = bool(getattr(mgr, "last_best_effort", False))
            tour_est_val = round(float(getattr(mgr, "last_tour_est_s", 0.0)), 1)
            head_cost_raw = float(getattr(mgr, "last_head_cost_s", 0.0))
            cost_s_val = round(head_cost_raw if (is_be and head_cost_raw > 0.0) else tour_est_val, 1)
            self.event(
                "nflb_plan",
                reason=mgr.last_replan_reason,
                tier=int(mgr.active_tier),
                tour_len=len(mgr.tour),
                prefix_len=int(getattr(mgr, "last_prefix_len", len(mgr.tour))),
                tail_len=int(getattr(mgr, "last_tail_len", 0)),
                seen_bins=len(mgr.seen_face_bins),
                replans=int(mgr.replan_count),
                inserts=int(getattr(mgr, "insert_count", 0)),
                tour_est_s=tour_est_val,
                cost_s=cost_s_val,
                budget_s=(
                    round(float(mgr.last_budget_s), 1)
                    if getattr(mgr, "last_budget_s", None) is not None
                    else None
                ),
                remaining_time_s=(
                    round(float(rem_time_s), 1)
                    if rem_time_s is not None
                    else None
                ),
                nflb_best_effort=is_be,
                u_compact=int(u_cnt.get("compact", 0)),
                u_long=int(u_cnt.get("interior_long", 0)),
                u_shadow=int(u_cnt.get("shadow", 0)),
                u_wall=int(u_cnt.get("wall", 0)),
                u_total=int(u_cnt.get("total", 0)),
                **self._nflb_latency_order_fields(mgr),
            )
        elif int(getattr(mgr, "insert_count", 0)) > prev_inserts:
            u_cnt = getattr(mgr, "last_universe_counts", None) or {}
            is_be = bool(getattr(mgr, "last_best_effort", False))
            tour_est_val = round(float(getattr(mgr, "last_tour_est_s", 0.0)), 1)
            head_cost_raw = float(getattr(mgr, "last_head_cost_s", 0.0))
            cost_s_val = round(head_cost_raw if (is_be and head_cost_raw > 0.0) else tour_est_val, 1)
            self.event(
                "nflb_insert",
                reason="cheapest_insert",
                added=int(getattr(mgr, "last_insert_added", 0)),
                tour_len=len(mgr.tour),
                prefix_len=int(getattr(mgr, "last_prefix_len", len(mgr.tour))),
                tail_len=int(getattr(mgr, "last_tail_len", 0)),
                inserts=int(getattr(mgr, "insert_count", 0)),
                replans=int(mgr.replan_count),
                tour_est_s=tour_est_val,
                cost_s=cost_s_val,
                budget_s=(
                    round(float(mgr.last_budget_s), 1)
                    if getattr(mgr, "last_budget_s", None) is not None
                    else None
                ),
                remaining_time_s=(
                    round(float(rem_time_s), 1)
                    if rem_time_s is not None
                    else None
                ),
                nflb_best_effort=is_be,
                u_compact=int(u_cnt.get("compact", 0)),
                u_long=int(u_cnt.get("interior_long", 0)),
                u_shadow=int(u_cnt.get("shadow", 0)),
                u_wall=int(u_cnt.get("wall", 0)),
                u_total=int(u_cnt.get("total", 0)),
            )
        if int(getattr(mgr, "repair_count", 0)) > prev_repairs and isinstance(getattr(mgr, "last_repair", None), dict):
            # L1 (nflb_replan_continuity_enabled): the tour was repaired in place instead of re-solved.
            self.event(
                "nflb_tour_repair",
                **mgr.last_repair,
                repairs=int(mgr.repair_count),
                replans=int(mgr.replan_count),
                budget_s=(
                    round(float(mgr.last_budget_s), 1)
                    if getattr(mgr, "last_budget_s", None) is not None
                    else None
                ),
                remaining_time_s=(
                    round(float(rem_time_s), 1)
                    if rem_time_s is not None
                    else None
                ),
            )
        elif (bool(getattr(mgr, "replan_continuity_enabled", False)) and mgr.replan_count > prev_replans
              and getattr(mgr, "last_repair_fallback", None)):
            # L1: a repair was attempted but gave up; the unchanged full re-solve ran (reason = why).
            self.event("nflb_tour_repair_fallback", reason=str(mgr.last_repair_fallback),
                       replan_reason=getattr(mgr, "last_replan_reason", None), replans=int(mgr.replan_count))
        if mgr.replan_count == prev_replans and pose is not None and bool(getattr(mgr, "last_best_effort", False)):
            head_cost_raw = float(getattr(mgr, "last_head_cost_s", 0.0))
            tour_est_raw = float(getattr(mgr, "last_tour_est_s", 0.0))
            cost_s_val = round(head_cost_raw if head_cost_raw > 0.0 else tour_est_raw, 1)
            self.event(
                "nflb_best_effort",
                reason="tail_best_effort",
                tier=int(getattr(pose, "tier", mgr.active_tier)),
                tour_len=len(mgr.tour),
                prefix_len=int(getattr(mgr, "last_prefix_len", 0)),
                tail_len=int(getattr(mgr, "last_tail_len", len(mgr.tour))),
                cost_s=cost_s_val,
                budget_s=(
                    round(float(mgr.last_budget_s), 1)
                    if getattr(mgr, "last_budget_s", None) is not None
                    else None
                ),
                remaining_time_s=(
                    round(float(rem_time_s), 1)
                    if rem_time_s is not None
                    else None
                ),
                nflb_best_effort=True,
            )
        if pose is None and bool(getattr(self, "pinched_start_retrace_enabled", False)):
            pinch_thresh = float(getattr(self, "pinched_start_edt_m", 0.27))
            start_edt = self._start_obstacle_edt_m(
                scene_g, res, origin, robot, search_m=max(0.45, pinch_thresh + 0.15)
            )
            if start_edt is not None and math.isfinite(start_edt) and start_edt < pinch_thresh:
                self._nflb_last_empty_pinch = True
                self._nflb_last_empty_edt_m = float(start_edt)
        return pose

    def _pop_nflb_result(self, future, active_goal_handle):
        rec = getattr(self, "_nflb_nav_req", None)
        if rec is None:
            return None
        rf = rec.get("res_future")
        h = rec.get("handle")
        matched = (rf is not None and rf is future) or (
            rf is None and h is not None and h is active_goal_handle
        )
        if not matched:
            return None
        pose = rec.get("pose")
        self._nflb_nav_req = None
        if getattr(self, "_nflb_goal", None) is pose:
            self._nflb_goal = None
        return pose

    def _fail_nflb_request(self, status_label):
        rec = getattr(self, "_nflb_nav_req", None)
        self._nflb_nav_req = None
        pose = rec.get("pose") if isinstance(rec, dict) else getattr(self, "_nflb_goal", None)
        self._nflb_goal = None
        if pose is None:
            return
        mgr = getattr(self, "_nflb", None)
        if mgr is not None:
            mgr.mark_pose_failed(pose.xy)
        self._add_temp_goal_block(pose.xy, self.now())
        self.event("nflb_result", status=status_label, cancelled=False, failed=True,
                   tier=int(pose.tier),
                   x=round(float(pose.xy[0]), 2), y=round(float(pose.xy[1]), 2))

    def _fail_compact_lookback_request(self, mode, status_label):
        """Clear a rejected or abandoned M2 request and block its face (and position for nav)."""
        if mode == "turn_in_place":
            req, self._compact_lookback_turn_req = getattr(self, "_compact_lookback_turn_req", None), None
            self._compact_lookback_turn_goal = None
            if req is None:
                return
            prop = req["prop"]
            self._compact_lookback_failed.add(prop.done_key)
            self.event("compact_lookback_result", mode="turn_in_place", status=status_label, cancelled=False,
                       face_bin=int(prop.face_bin), turn_count=int(getattr(self, "_compact_lookback_turn_count", 0)))
            return
        req, self._compact_lookback_nav_req = getattr(self, "_compact_lookback_nav_req", None), None
        self.compact_lookback_goal = None
        if req is None:
            return
        prop = req["prop"]
        self._compact_lookback_failed.add(prop.done_key)
        self._add_temp_goal_block(prop.xy, self.now())
        self.event("compact_lookback_result", mode="head_on_view", status=status_label, cancelled=False,
                   face_bin=int(prop.face_bin), x=round(float(prop.xy[0]), 2), y=round(float(prop.xy[1]), 2),
                   nav_count=int(getattr(self, "_compact_lookback_nav_count", 0)))

    def _confirmed_marker_xys(self):
        """Map-frame (x, y, face_bin_or_None) of all confirmed markers (for Fix B local face suppression)."""
        out = []
        est_fn = getattr(self, "point_estimate", None)
        tf_fn = getattr(self, "tf_point", None)
        fb = max(1, int(getattr(self, "face_bins", 8) or 8))
        for tr in (getattr(self, "tracks", None) or {}).values():
            if not isinstance(tr, dict) or not tr.get("confirmed"):
                continue
            pt_odom = None
            pt_map = None
            try:
                if callable(est_fn):
                    pt_odom = np.asarray(est_fn(tr), dtype=float)
                else:
                    pts = tr.get("quality_points") or tr.get("points")
                    if pts:
                        pt_odom = np.median(np.asarray(pts, dtype=float), axis=0)
                if pt_odom is not None:
                    pt_map = np.asarray(tf_fn(pt_odom), dtype=float) if callable(tf_fn) else pt_odom
            except (TransformException, ValueError, TypeError, IndexError):
                pt_map = None
            if pt_map is None or len(pt_map) < 2:
                continue
            x, y = float(pt_map[0]), float(pt_map[1])
            if not (math.isfinite(x) and math.isfinite(y)):
                continue
            m_bin = None
            normals = tr.get("normals")
            if normals:
                try:
                    n_arr = np.asarray(normals, dtype=float)
                    if n_arr.ndim == 2 and n_arr.shape[0] >= 1 and n_arr.shape[1] >= 2:
                        n_odom = np.mean(n_arr, axis=0)
                        if n_odom.size == 2:
                            n_odom = np.array([n_odom[0], n_odom[1], 0.0], dtype=float)
                        nn = float(np.linalg.norm(n_odom[:2]))
                        if nn > 0.25 and pt_odom is not None and pt_odom.size >= 3 and callable(tf_fn):
                            tip_map = np.asarray(tf_fn(pt_odom[:3] + n_odom[:3] / max(float(np.linalg.norm(n_odom[:3])), 1e-6)), dtype=float)
                            n_map = tip_map[:2] - pt_map[:2]
                        else:
                            n_map = n_odom[:2]
                        nm = float(np.hypot(n_map[0], n_map[1]))
                        if math.isfinite(nm) and nm > 0.25:
                            m_bin = int(math.floor(math.atan2(float(n_map[1]), float(n_map[0])) / (2.0 * math.pi) * fb + 0.5)) % fb
                except (TransformException, ValueError, TypeError, IndexError):
                    m_bin = None
            out.append((x, y, m_bin))
        return out

    def _compact_lookback_turn(self):
        """Priority-1 zero-nav-stop in-place turn toward a passed-by unread compact face."""
        if (self.goal or self.pending or self.camera_k is None or self.map_msg is None
                or not self.spin.server_is_ready() or self._arrival_priority()
                or self._blocked_scan_at_current_pose()
                or not self._compact_lookback_active(for_turn=True)):
            return False
        try:
            pose = self._pose()
        except TransformException:
            return False
        grid, res, origin = self.grid_info()
        scene = self.raised.augment(grid, res, origin, key=self.map_version) if self.raised is not None else grid
        confirmed_xys = (
            self._confirmed_marker_xys()
            if bool(getattr(self, "compact_lookback_skip_confirmed_hosts", False))
            else ()
        )
        from compact_lookback import find_compact_lookback
        prop = find_compact_lookback(
            grid, res, origin, pose[:2], pose[2],
            getattr(self, "_compact_lookback_leg_start", None),
            scene=scene,
            seen_face=getattr(self, "seen_face", None),
            view_exhausted=getattr(self, "view_exhausted", None),
            seen_cells=getattr(self.visibility, "seen", None),
            cell_size=float(getattr(self.visibility, "cell_size", 0.15)),
            face_bins=int(getattr(self, "face_bins", 8)),
            done_keys=self._compact_lookback_excluded_keys(),
            allow_turn=True,
            allow_nav=False,
            pass_radius_m=float(getattr(self, "compact_lookback_pass_radius_m", 2.5)),
            in_place_min_m=float(getattr(self, "compact_lookback_in_place_min_m", 0.80)),
            in_place_max_m=float(getattr(self, "compact_lookback_in_place_max_m", 3.0)),
            min_face_cells=int(getattr(self, "compact_lookback_min_face_cells", 3)),
            free_boundary_normals=bool(getattr(self, "compact_lookback_free_normals", False)),
            prioritize_compact=bool(getattr(self, "compact_lookback_prioritize_compact", False)),
            min_host_span_m=float(getattr(self, "compact_lookback_min_host_span_m", 0.0)),
            min_host_cells=int(getattr(self, "compact_lookback_min_host_cells", 3)),
            compact_host_conn4=bool(getattr(self, "compact_lookback_host_conn4", False)),
            confirmed_marker_xys=confirmed_xys,
            confirmed_face_radius_m=float(getattr(self, "compact_lookback_confirmed_face_radius_m", 0.60)),
        )
        if prop is None:
            return False
        budget = max(float(self.arrival_budget), min(8.0, abs(prop.turn_rad) / max(0.25, float(self.scan_w)) + 2.0))
        if self.now() + budget + max(DWELL_MIN, self.scan_dwell) >= self.started + self.limit:
            return False
        goal = Spin.Goal()
        goal.target_yaw = float(prop.turn_rad)
        goal.time_allowance.sec = int(budget)
        goal.time_allowance.nanosec = int((budget - int(budget)) * 1e9)
        self.event("compact_lookback", mode="turn_in_place",
                   turn_deg=round(math.degrees(prop.turn_rad), 1),
                   x=round(float(pose[0]), 2), y=round(float(pose[1]), 2),
                   face_x=round(float(prop.face_xy[0]), 2), face_y=round(float(prop.face_xy[1]), 2),
                   face_bin=int(prop.face_bin), dist_m=round(float(prop.dist_m), 2),
                   incidence_deg=round(float(prop.incidence_deg), 1),
                   unseen_cells=int(prop.unseen_cells), turn_count=int(getattr(self, "_compact_lookback_turn_count", 0)))
        start_t = float(self.now())
        pre_tracks = {
            mid: len(tr.get("points") or ())
            for mid, tr in (getattr(self, "tracks", None) or {}).items()
            if isinstance(tr, dict)
        }
        prev_fut = getattr(self, "_req_future", None)
        prev_goal = getattr(self, "goal", None)
        super().send(self.spin, goal, 'arrival_face', budget)
        req_fut = getattr(self, "_req_future", None)
        cur_goal = getattr(self, "goal", None)
        if req_fut is not prev_fut or cur_goal is not prev_goal:
            self._compact_lookback_turn_req = dict(
                prop=prop,
                req_future=req_fut if req_fut is not prev_fut else None,
                handle=cur_goal if cur_goal is not prev_goal else None,
                res_future=None,
                cancel_cause=None,
                start_t=start_t,
                pre_tracks=pre_tracks,
            )
            self._compact_lookback_turn_goal = prop
        else:
            self._compact_lookback_turn_req = None
            self._compact_lookback_turn_goal = None
        return True

    def _compact_lookback_nav(self, grid, res, origin, robot):
        """Priority-2 short safe head-on revisit for a passed-by unread compact face."""
        scene = self.raised.augment(grid, res, origin, key=self.map_version) if self.raised is not None else grid
        try:
            ryaw = float(self._pose()[2])
        except TransformException:
            ryaw = 0.0
        temp_zones = self._active_temp_zones(self.now()) if callable(getattr(self, "_active_temp_zones", None)) else []
        virt_xy = self._virtual_xy()
        virt_clr = float(getattr(self, "virtual_clearance", 0.44))
        from compact_lookback import find_compact_lookback, point_to_occupied_box_clearance

        def _with_exact_clearance_and_temp(pts, clr):
            clr_f = max(0.32, float(clr))
            ok = self._goal_mask(pts, grid, res, origin, 0.0, 0.0, soft=True)
            if not np.any(ok):
                return ok
            p = np.atleast_2d(np.asarray(pts, float))[:, :2]
            if getattr(self, "_region_guard", None):
                ok &= np.array([not self._region_guard.reserved(q) for q in p], bool)
                if not np.any(ok):
                    return ok
            if temp_zones:
                for tx, ty, _, tr in temp_zones:
                    ok &= np.hypot(p[:, 0] - tx, p[:, 1] - ty) >= tr
                if not np.any(ok):
                    return ok
            idx_ok = np.flatnonzero(ok)
            # Exact continuous point-to-occupied-square clearance (never cell-center overestimate!)
            d_box = point_to_occupied_box_clearance(p[idx_ok], grid, res, origin, max_query_m=clr_f + 0.10)
            ok[idx_ok] = d_box >= clr_f
            if virt_clr > 0.0 and len(virt_xy) and np.any(ok):
                idx_v = np.flatnonzero(ok)
                pv = p[idx_v]
                d_v = np.min(np.hypot(pv[:, 0:1] - virt_xy[None, :, 0], pv[:, 1:2] - virt_xy[None, :, 1]), axis=1)
                ok[idx_v] = d_v >= virt_clr
            return ok

        goal_mask_fn = lambda pts: _with_exact_clearance_and_temp(pts, float(getattr(self, "scan_clearance", 0.41)))
        fallback_clr = float(getattr(self, "frontier_goal_clearance", 0.34) or 0.34)
        fallback_mask_fn = lambda pts: _with_exact_clearance_and_temp(pts, fallback_clr)

        def _path_filter_fn(pts):
            tiers = getattr(self, "tiers", None)
            if tiers is None or not len(pts):
                return np.ones(len(pts), dtype=bool)
            prev_blocked = getattr(tiers, "_blocked", False)
            prev_since = getattr(tiers, "blocked_since", None)
            prev_checked = getattr(tiers, "checked_goal", None)
            try:
                kept = tiers.safe_hops(self, robot, list(range(len(pts))), key=lambda i: pts[i])
            finally:
                tiers._blocked = prev_blocked
                tiers.blocked_since = prev_since
                tiers.checked_goal = prev_checked
            out = np.zeros(len(pts), dtype=bool)
            if kept:
                out[kept] = True
            return out

        confirmed_xys = (
            self._confirmed_marker_xys()
            if bool(getattr(self, "compact_lookback_skip_confirmed_hosts", False))
            else ()
        )
        return find_compact_lookback(
            grid, res, origin, robot, ryaw,
            getattr(self, "_compact_lookback_leg_start", None),
            scene=scene,
            seen_face=getattr(self, "seen_face", None),
            view_exhausted=getattr(self, "view_exhausted", None),
            seen_cells=getattr(self.visibility, "seen", None),
            cell_size=float(getattr(self.visibility, "cell_size", 0.15)),
            face_bins=int(getattr(self, "face_bins", 8)),
            done_keys=self._compact_lookback_excluded_keys(),
            allow_turn=False,
            allow_nav=True,
            pass_radius_m=float(getattr(self, "compact_lookback_pass_radius_m", 2.5)),
            max_detour_m=float(getattr(self, "compact_lookback_max_detour_m", 3.5)),
            goal_mask_fn=goal_mask_fn,
            fallback_goal_mask_fn=fallback_mask_fn,
            path_filter_fn=_path_filter_fn,
            min_face_cells=int(getattr(self, "compact_lookback_min_face_cells", 3)),
            free_boundary_normals=bool(getattr(self, "compact_lookback_free_normals", False)),
            prioritize_compact=bool(getattr(self, "compact_lookback_prioritize_compact", False)),
            min_host_span_m=float(getattr(self, "compact_lookback_min_host_span_m", 0.0)),
            min_host_cells=int(getattr(self, "compact_lookback_min_host_cells", 3)),
            compact_host_conn4=bool(getattr(self, "compact_lookback_host_conn4", False)),
            confirmed_marker_xys=confirmed_xys,
            confirmed_face_radius_m=float(getattr(self, "compact_lookback_confirmed_face_radius_m", 0.60)),
        )

    def _perimeter_result(self, leg, status, cancelled, failure):
        phase = self.perimeter
        self.event("perimeter_result", lap=phase.lap, role=leg.role, status=status, cancelled=cancelled)
        self.need_scan = self.force_scan
        if self.finished or not phase.active:
            return
        if status != 4 or cancelled:
            if failure or self.prog_cancelled or (not cancelled and status != 4):
                phase.failed.append(leg.xy)
            return
        try:
            xy = self._pose()[:2]
        except TransformException:
            return
        phase.arrive(leg, xy)
        if leg.feature and self.rec is None:
            now = self.now()
            dwell = max(boundary_search.MIN_DWELL, self.scan_dwell)
            self.perimeter_dwell = (leg, now, now + dwell)
            self.observe_until = max(self.observe_until, now + dwell)
            self.event("perimeter_dwell", lap=phase.lap, feature=leg.feature, reason="start", requested_sec=dwell)

    def _end_furniture_dwell(self, phase):
        if self.furniture_dwell is not None:
            record, start, _ = self.furniture_dwell
            self.furniture_dwell = None
            if not record.completed:
                record.first_stamp = math.inf
            self.event("furniture_end_dwell", end_id=record.id, phase=phase,
                       elapsed_sec=round(self.now() - start, 3), view_completed=bool(record.completed))

    def _publish_blocked(self):
        data = self.blocked.as_dict()
        # These are latched. Preserve late joiners in the standard profile.
        if os.environ.get("TB4_DASH_TELEMETRY") != "0":
            self.blocked_pub.publish(String(data=json.dumps(data)))
        if os.environ.get("TB4_SLIM_RVIZ") != "1" or self.blocked_viz.get_subscription_count():
            arr = MarkerArray()
            for i, z in enumerate(data["zones"]):
                m = Marker()
                m.header.frame_id = "map"
                m.header.stamp = self.get_clock().now().to_msg()
                m.ns, m.id, m.type, m.action = "blocked_zones", i, Marker.CYLINDER, Marker.ADD
                m.pose.position.x, m.pose.position.y, m.pose.position.z = float(z["x"]), float(z["y"]), 0.02
                m.pose.orientation.w = 1.0
                m.scale.x = m.scale.y = 2.0 * float(z["radius_m"])
                m.scale.z = 0.04
                m.color.r, m.color.g, m.color.b, m.color.a = 1.0, 0.2, 0.2, 0.25
                arr.markers.append(m)
            self.blocked_viz.publish(arr)
        tmp_zones = self.out / "blocked_zones.tmp.json"
        tmp_zones.write_text(json.dumps(data, indent=2))
        tmp_zones.replace(self.out / "blocked_zones.json")

    # --- marker tracks in the map frame -------------------------------------
    def tf_point(self, xyz, source="odom", target="map"):
        # The parent treats track coordinates as 'odom'. Here they are already
        # in 'map', so 'odom' maps to 'map' for every track-related call.
        source = "map" if source == "odom" else source
        target = "map" if target == "odom" else target
        if source == target:
            return np.asarray(xyz, dtype=float)
        return super().tf_point(xyz, source, target)

    @staticmethod
    def _far_track(track, far_m):
        # C clears point_ranges on reseed and caps it at 60. Remember the
        # minimum over this hypothesis without populating C's fusion inputs.
        ranges = track.get("point_ranges") or ()
        return (bool(ranges or "_range_min" in track)
                and ("_range_min" not in track or
                     (math.isfinite(track["_range_min"]) and track["_range_min"] >= far_m))
                and all(math.isfinite(r) and r >= far_m for r in ranges))

    def _reseed_track(self, mid, xyz, stamp, odom_xyz=None, *, text=None):
        """Restart an unconfirmed track from recent views the parent's gate keeps dropping (reseed_views)."""
        track = self.tracks.get(mid)
        if not getattr(self, "track_reseed", False) or track is None or track["confirmed"]:
            return False
        alt = self.track_alt.setdefault(mid, deque(maxlen=RESEED_VIEWS))
        alt_odom = getattr(self, "_track_alt_odom", None)
        if alt_odom is None:
            alt_odom = {}
            self._track_alt_odom = alt_odom
        alt_odom_dq = alt_odom.setdefault(mid, deque(maxlen=max(64, RESEED_VIEWS * 4)))
        if odom_xyz is not None:
            alt_odom_dq.append((float(stamp), np.asarray(odom_xyz, dtype=float)))
        if getattr(self, "track_dead_far_reseed", False) or getattr(self, "stale_far_retrace", False):
            # P3 alone stores ranges only. Never populate P1 camera state while it is off.
            key = "_alt_samples" if self.track_dead_far_reseed else "_alt_depths"
            samples = track.setdefault(key, deque(maxlen=alt.maxlen))

            def sample():
                # Only called for a new dropped view. Match Autopilot.observations.
                try:
                    meta = json.loads(text)
                except (TypeError, ValueError):
                    meta = None
                z = meta.get("depth_z_m") if isinstance(meta, dict) else None
                valid = isinstance(z, (int, float)) and math.isfinite(z) and z > .15
                if not self.track_dead_far_reseed and valid:
                    return z
                try:
                    cam = np.asarray(self.robot(), dtype=float)[:2].copy()
                    if cam.shape != (2,) or not all(math.isfinite(v) for v in cam):
                        cam = None
                except (TransformException, ValueError, TypeError, IndexError):
                    cam = None
                if isinstance(z, (int, float)) and not math.isfinite(z):
                    cam = None
                if not valid:
                    z = math.dist(xyz[:2], cam) if cam is not None else 0.
                if cam is None or not math.isfinite(z):
                    cam, z = None, 0.
                return (cam, z) if self.track_dead_far_reseed else z

            far_m = None
            if (self.track_dead_far_reseed and track["stamps"]
                    and stamp - track["stamps"][-1] >= self.track_dead_far_s
                    and self._far_track(track, self.track_far_m)):
                far_m = self.track_far_m
            if not reseed_views(track["points"], alt, xyz, stamp, far=(samples, sample, far_m, self.track_range_k)):
                return False
        elif not reseed_views(track["points"], alt, xyz, stamp):
            return False
        old = np.median(np.asarray(track["points"]), axis=0)
        track.pop("priority_hold_used", None)
        cluster = [p for _, p in alt]
        history = list(alt)
        odom_by_stamp = {t: p for t, p in alt_odom_dq}
        if getattr(self, "marker_reacquire", False):
            # The incoming frame goes through the parent's timestamp and quality gates below.
            # Preloading its stamp here would cause the parent to discard its real metadata.
            history.pop()
        track["points"].clear()
        track["points"].extend(point for _, point in history)
        track["stamps"].clear()
        track["stamps"].extend(t for t, _ in history)
        if "odom_points" in track:
            track["odom_points"].clear()
            if all(t in odom_by_stamp for t, _ in history):
                track["odom_points"].extend(odom_by_stamp[t] for t, _ in history)
        for key in (
            "quality_points", "quality_stamps", "normals", "sizes", "size_ranges", "quality_ranges",
            "point_ranges", "point_reproj", "quality_reproj", "normal_ranges", "normal_reproj",
            "clean_quality_points", "clean_quality_ranges", "clean_quality_reproj",
            "close_points", "close_ranges", "close_reproj",
            "still_close_points", "still_close_ranges", "still_close_reproj",
            "odom_quality_points", "odom_clean_quality_points",
            "odom_close_points", "odom_still_close_points",
        ):
            if key in track:
                track[key].clear()          # measured against the old position; confirmation starts over
        try:
            robot = np.asarray(self.robot(), dtype=float)
            track["closest"] = float(min(np.linalg.norm(p[:2] - robot) for p in cluster))
        except TransformException:
            track["closest"] = float("inf")
        track["quality_closest"] = float("inf")
        new = np.median(np.asarray(cluster), axis=0)
        # Bind R1 fallback state to the new track hypothesis: clear parent readiness,
        # close_approach_failed, close-obs counters, and bump generation (keeping any in-flight
        # _approach_hypothesis bound to the OLD generation so a late abort is ignored).
        # Each new hypothesis also drops the parent's report-only depth samples.
        Autopilot._reset_r1_fallback_state(self, track, clear_close_obs=True, new_anchor=new)
        if getattr(self, "track_dead_far_reseed", False) or getattr(self, "toohigh_near_only", False):
            track["_reseed_after_skip"] = (mid in getattr(self, "too_high_skip", ())
                                           or (mid, "skip") in getattr(self, "_l1_relaxed", ()))
        if getattr(self, "track_dead_far_reseed", False) or getattr(self, "stale_far_retrace", False):
            if self.track_dead_far_reseed:
                # Distinguish the widened P1 branch from C's ordinary compact clusters.
                track["_p1_widened"] = bool(np.linalg.norm(cluster - new, axis=1).max() > RESEED_SPREAD_M)
            retained = list(samples)[:len(history)]
            track["_range_min"] = min(z for _, z in retained) if self.track_dead_far_reseed else min(retained)
            # A preloaded stamp may consume this frame. Do not use the old
            # hypothesis' last_obs_robot_xy for a new inspection ray.
            track["_seed_stamp"] = history[-1][0]
            samples.clear()
            if self.stale_far_retrace:
                self._stale[mid] = 0
                self._retrace_view = self._retrace_goal = None
        alt.clear()
        alt_odom_dq.clear()
        self.track_reseeds += 1
        if getattr(self, "_arrival_relook", None):
            self._arrival_relook.reseed(self, mid, track)
        self.event("track_reseeded", id=int(mid), moved_m=round(float(np.linalg.norm(new - old)), 2),
                   x=float(new[0]), y=float(new[1]), views=len(cluster))
        self._maybe_retarget_approach(mid, float(np.linalg.norm(new - old)))
        return True

    def _maybe_retarget_approach(self, mid, moved):
        """v3: the marker being approached was reseeded far away -> cancel that approach once per ID and clear
        its retry lock so the next tick can approach the new estimate. Off when approach_reseed_retarget_m is 0.
        The active approach ID is _inspection_id (set for every native approach; targeting is only set when
        marker_reacquire is on)."""
        thr = float(getattr(self, "approach_reseed_retarget_m", 0.0) or 0.0)
        if thr <= 0.0 or moved < thr or getattr(self, "action_kind", None) != "approach":
            return False
        active = getattr(self, "_inspection_id", None)
        if active is None:
            active = getattr(self, "targeting", None)
        if active is None or int(active) != int(mid):
            return False
        if not (getattr(self, "goal", None) or getattr(self, "pending", None)):
            return False
        done = self.__dict__.setdefault("_retargeted_ids", set())
        if int(mid) in done:
            self.event("approach_retarget_skipped", id=int(mid), moved_m=round(moved, 2), reason="already_retargeted")
            return False
        done.add(int(mid))
        self.attempts.pop(mid, None)
        self.event("approach_retarget", id=int(mid), moved_m=round(moved, 2), threshold_m=thr)
        self.cancel()
        return True

    def _exposure_observation(self, marker, tf_msg, fallback, odom_xyz):
        from exposure_timing import exact_pose, ns
        def lookup(parent, child, stamp):
            try:
                tf = self.tf.lookup_transform(parent, child, rclpy.time.Time(
                    nanoseconds=stamp, clock_type=ClockType.ROS_TIME))
            except TransformException as exc:
                raise LookupError("stamped TF unavailable") from exc
            return exact_pose(tf, parent, child, stamp)
        stamp = ns(marker.header.stamp)
        try:
            meta = json.loads(marker.text)
        except (ValueError, TypeError):
            meta = {}
        try:
            nominal = None if fallback else exact_pose(tf_msg, "map", "odom", stamp)
        except (ValueError, AttributeError):
            nominal = None
        correction, record = self.marker_timing.observation(
            marker.id, stamp, self.get_clock().now().nanoseconds, meta, odom_xyz,
            nominal, nominal is not None, lookup)
        record["nominal_map_fallback"] = fallback
        if getattr(self, "_far_bearings", None) and not fallback:
            self._far_bearings.exposure_record = record
        if tf_msg is not None:
            record["nominal_map_tf_ns"] = ns(tf_msg.header.stamp)
            tr = tf_msg.transform
            t, q = tr.translation, tr.rotation
            pose = [[t.x, t.y, t.z], [q.x, q.y, q.z, q.w]]
            record["nominal_map_odom"] = pose
            nominal_xyz = transform_point(odom_xyz, *pose)
            record["output_map_xyz"] = (correction[0] if correction is not None else nominal_xyz).tolist()
        if not getattr(self, "_exposure_log_failed", False):
            try:
                with (self.out / "exposure_timing.jsonl").open("a") as f:
                    f.write(json.dumps(record, separators=(",", ":")) + "\n")
            except OSError as exc:
                self._exposure_log_failed = True
                self.get_logger().warning(f"Could not record exposure timing: {exc}")
        self._last_exposure_odom = record.get("effective_odom_xyz") if correction is not None else None
        return correction

    def observations(self, msg):
        if self.finished or self.started is None:
            return
        reanchor_on = bool(getattr(self, "track_odom_reanchor", False))
        if getattr(self, "_far_bearings", None):
            far_batch = []
            previous = {mid: track["stamps"][-1] for mid, track in self.tracks.items() if track.get("stamps")}
        converted = MarkerArray()
        if getattr(self, "track_dead_far_reseed", False):
            invalid_depths = set()
        for m in msg.markers:
            if m.id == self.excluded_marker_id:
                self.ignored_observations += 1
                if self.ignored_observations == 1:
                    self.event('marker_ignored', id=m.id, reason='excluded_for_layout')
                continue
            if m.header.frame_id != "odom":
                continue
            timing = getattr(self, "marker_timing", None)
            p = m.pose.position
            raw = [p.x, p.y, p.z]
            fallback = False
            try:
                tf_msg = self.tf.lookup_transform("map", "odom", rclpy.time.Time.from_msg(m.header.stamp))
            except TransformException:
                fallback = True
                if self.strict_marker_tf:
                    if timing is not None:
                        self._exposure_observation(m, None, fallback, raw)
                    continue
                try:
                    tf_msg = self.tf.lookup_transform("map", "odom", rclpy.time.Time())
                except TransformException:
                    if timing is not None:
                        self._exposure_observation(m, None, fallback, raw)
                    continue
            tr = tf_msg.transform
            t, q = tr.translation, tr.rotation
            self._last_exposure_odom = None
            correction = self._exposure_observation(m, tf_msg, fallback, raw) if timing is not None else None
            odom_for_reanchor = (
                self._last_exposure_odom
                if (correction is not None and self._last_exposure_odom is not None)
                else raw
            )
            xyz = (correction[0] if correction is not None else
                   transform_point(raw, [t.x, t.y, t.z], [q.x, q.y, q.z, q.w]))
            if getattr(self, "track_dead_far_reseed", False) or getattr(self, "stale_far_retrace", False):
                self._reseed_track(m.id, xyz, m.header.stamp.sec + m.header.stamp.nanosec * 1e-9,
                                   odom_xyz=(odom_for_reanchor if reanchor_on else None), text=m.text)
            else:
                self._reseed_track(m.id, xyz, m.header.stamp.sec + m.header.stamp.nanosec * 1e-9,
                                   odom_xyz=(odom_for_reanchor if reanchor_on else None))
            out = copy.deepcopy(m)
            out.pose.position.x, out.pose.position.y, out.pose.position.z = map(float, xyz)
            meta = None
            try:
                parsed = json.loads(m.text)
                if isinstance(parsed, dict):
                    meta = parsed
            except (TypeError, ValueError):
                meta = None
            if getattr(self, "track_dead_far_reseed", False) and meta is not None:
                depth = meta.get("depth_z_m")
                if isinstance(depth, (int, float)) and not math.isfinite(depth):
                    invalid_depths.add((m.id, m.header.stamp.sec + m.header.stamp.nanosec * 1e-9))
            meta_dirty = False
            if meta is not None and len(meta.get("normal_odom", [])) == 3:
                normal = (correction[1] if correction is not None else transform_point(
                    meta["normal_odom"], [0, 0, 0], [q.x, q.y, q.z, q.w]))
                meta["normal_odom"] = normal.tolist()
                meta_dirty = True
            if reanchor_on:
                if meta is None:
                    meta = {}
                meta["obs_odom_xyz"] = [float(odom_for_reanchor[0]), float(odom_for_reanchor[1]), float(odom_for_reanchor[2])]
                meta_dirty = True
            if meta_dirty and meta is not None:
                out.text = json.dumps(meta)
            if getattr(self, "_arrival_relook", None):
                self._arrival_relook.sample(self, m, meta, tf_msg, fallback, xyz, odom_for_reanchor,
                                            corrected=correction is not None)
            converted.markers.append(out)
            if getattr(self, "_far_bearings", None) and not fallback:
                verdict, self._far_bearings.exposure_record = self._far_bearings.exposure_record, None
                if timing is None or verdict is not None:
                    far_batch.append((out, meta, tf_msg, raw, verdict))
        if converted.markers:
            before_confirmed = {mid for mid, tr in self.tracks.items() if tr.get("confirmed")}
            component = getattr(self, 'arrival_component', None)
            watching = component is not None and component.running
            if watching:
                before = component.unconfirmed_stamps(self)
            super().observations(converted)
            if getattr(self, "_arrival_relook", None):
                self._arrival_relook.admitted()
            if getattr(self, "_far_bearings", None):
                self._far_bearings.accepted(self, far_batch, previous)
            if getattr(self, "track_dead_far_reseed", False) or getattr(self, "stale_far_retrace", False):
                for m in converted.markers:
                    track = self.tracks.get(m.id)
                    if track and track["stamps"] and track["point_ranges"]:
                        stamp = track["stamps"][-1]
                        if stamp != track.get("_accepted_stamp"):
                            track["_accepted_stamp"] = stamp
                            # Keep the parent's fusion history intact. An invalid accepted sample
                            # disqualifies this hypothesis even after the range deque rolls over.
                            ranges = track["point_ranges"]
                            minimum = min(ranges) if all(math.isfinite(r) for r in ranges) else 0.
                            if self.track_dead_far_reseed:
                                cam = track.get("last_obs_robot_xy")
                                if ((m.id, stamp) in invalid_depths or cam is None
                                        or not all(math.isfinite(v) for v in cam)):
                                    minimum = 0.
                            track["_range_min"] = min(track.get("_range_min", math.inf), minimum)
                            if self.stale_far_retrace:
                                self._stale[m.id] = 0
                                self._retrace_view = self._retrace_goal = None
            if watching and (component.unconfirmed_stamps(self) != before or any(
                    tr['confirmed'] and mid not in before_confirmed for mid, tr in self.tracks.items())):
                component.stop(self, 'native_observation')
            if getattr(self, "drive_by_skip_confirm_scan", False):
                if any(tr.get("confirmed") and mid not in before_confirmed for mid, tr in self.tracks.items()):
                    self.need_scan = False
                    self.force_scan = False

    # --- start-pose origin check --------------------------------------------
    def _record_origin_check(self):
        self.origin_checked = True
        map_odom = base_pose = None
        try:
            tr_mo = self.tf.lookup_transform("map", "odom", rclpy.time.Time()).transform
            map_odom = [tr_mo.translation.x, tr_mo.translation.y, _yaw_from_quat(tr_mo.rotation)]
            tr_mb = self.tf.lookup_transform("map", "base_link", rclpy.time.Time()).transform
            base_pose = [tr_mb.translation.x, tr_mb.translation.y, _yaw_from_quat(tr_mb.rotation)]
        except TransformException as exc:
            self.event("origin_check", ok=False, error=str(exc))
            return
        ok = (
            math.hypot(map_odom[0], map_odom[1]) <= 0.05
            and abs(map_odom[2]) <= math.radians(3.0)
            and math.hypot(base_pose[0], base_pose[1]) <= 0.10
        )
        self.event("origin_check", ok=ok, map_to_odom=map_odom, start_pose_in_map=base_pose)
        (self.out / "origin_check.json").write_text(
            json.dumps(
                dict(
                    ok=ok,
                    map_to_odom=map_odom,
                    start_pose_in_map=base_pose,
                    requirement="map origin = start pose",
                    tolerance=dict(map_odom_xy_m=0.05, map_odom_yaw_deg=3.0, base_xy_m=0.10),
                ),
                indent=2,
            )
        )

    def _update_speed_limit(self, now):
        pub = getattr(self, '_speed_limit_pub', None)
        if pub is None or self.started is None or self.finished:
            return
        cue_active = (
            self.action_kind == 'approach'
            or self.pulls.active is not None
            or any(
                not tr.get('confirmed') and tr.get('stamps') and 0.0 <= now - tr['stamps'][-1] <= 2.5
                for tr in self.tracks.values()
            )
        )
        clutter_m = float(getattr(self, 'adaptive_speed_limit_clutter_m', 0.0))
        fresh_guard = clutter_m > 0.0 and (time.monotonic() - getattr(self, '_guard_at', -math.inf) <= 1.5)
        radial = getattr(self, 'guard_radial', None)
        clutter_near = fresh_guard and radial is not None and radial < clutter_m
        target_pct = 65.0 if (cue_active or clutter_near) else 0.0
        mono = time.monotonic()
        if (target_pct != getattr(self, '_last_speed_pct', None)
                or mono - getattr(self, '_last_speed_pub_wall', -math.inf) >= 2.0):
            msg = self._speed_limit_cls()
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.header.frame_id = 'base_link'
            msg.percentage = True
            msg.speed_limit = target_pct
            pub.publish(msg)
            self._last_speed_pct = target_pct
            self._last_speed_pub_wall = mono

    def _sync_visit_confirmed(self):
        visits = getattr(self, 'visits', None)
        if visits is None or getattr(visits, 'confirmed_repel_radius', 0.0) <= 0.0:
            return
        conf_tracks = [tr for tr in self.tracks.values() if tr.get('confirmed')]
        if len(conf_tracks) == getattr(self, '_last_confirmed_visit_n', 0):
            return
        pts = []
        for tr in conf_tracks:
            try:
                pts.append(self.tf_point(self.point_estimate(tr))[:2])
            except TransformException:
                pass
        visits.set_confirmed(pts)
        if len(pts) == len(conf_tracks):
            self._last_confirmed_visit_n = len(conf_tracks)

    def tick(self):
        if (getattr(self, "run_meta_diagnostics_enabled", False) is True
                and getattr(self, "_terminal_reason", None) is not None):
            from autopilot_package import run_policy
            run_policy.maintain_stop(self)
            return
        self._tick_beat0 = getattr(self, "exec_beat", -1.0)
        self._tick_stall_logged = False
        self._in_tick = True
        prof = bool(getattr(self, "stall_attribution", False))
        if prof:
            t_prof = time.perf_counter()
            counts = {k: len(v) for k, v in getattr(self, "timings", {}).items()}
        try:
            self._tick_once()
        finally:
            self._in_tick = False
            self._tick_beat0 = None
            if prof:
                self._log_tick_profile(t_prof, counts)
            if getattr(self, "_k3", None):
                self._k3.after_tick()
            if (getattr(self, "run_meta_diagnostics_enabled", False) is True
                    and self.started is not None and not getattr(self, "_policy_meta_written", False)):
                from autopilot_package import run_policy
                run_policy.started(self)

    def _log_tick_profile(self, t_start, counts_before):
        total = time.perf_counter() - t_start
        if total < 1.0 or getattr(self, "started", None) is None or getattr(self, "finished", False):
            return
        stages = {}
        for name, vals in getattr(self, "timings", {}).items():
            new = vals[counts_before.get(name, 0):]
            if new:
                stages[name] = round(sum(new), 1)
        self.event("tick_profile", total_s=round(total, 3), stages_ms=stages,
                   unmeasured_ms=round(total * 1000.0 - sum(stages.values()), 1),
                   action=getattr(self, "action_kind", None))

    def _tick_once(self):
        if getattr(self, "_scan_abort_pose", None) is not None:
            try:
                self._reset_scan_abort_if_far(self._pose()[:2])
            except TransformException:
                pass
        if getattr(self, "outline_route", None) is not None:
            self.outline_route.tick_dwell(self)
        # Hang watchdog: if the executor stops calling tick() for `hang_dump_after` s, write every
        # thread's stack to hang_traceback.txt in the run dir (C-level timer, no effect otherwise).
        if self.hang_after > 0 and not self.finished:
            if self._hang_file is None:
                self._hang_file = open(self.out / "hang_traceback.txt", "a")
            faulthandler.dump_traceback_later(self.hang_after, repeat=True, file=self._hang_file)
        if self.started is None and not self.origin_checked:
            if (
                self.requested
                and self.map_msg
                and self.navigation_readiness.ready
                and self.nav.server_is_ready()
                and self.spin.server_is_ready()
            ):
                self._record_origin_check()
        if self.started is not None and not self.finished and self.now() - self.started < self.limit:
            if self._robot_offline():
                self._reset_idle_evidence()
                if getattr(self, 'transit', None) is not None:
                    self.transit.finish(self, self.now(), 'offline')
                if getattr(self, 'weak_holder', None) is not None:
                    self.weak_holder.finish(self.now(), 'offline')
                if self.robot_offline_since is None:
                    self.robot_offline_since = self.now()
                    self.event("robot_offline", odom_age_s=round(time.monotonic() - self.odom_wall, 1))
                return
            if self.robot_offline_since is not None:
                self.event("robot_online", offline_s=round(self.now() - self.robot_offline_since, 1))
                self.robot_offline_since = None
        if self.started is not None and not self.finished:
            if not getattr(self, "structure_views_enabled", True) and getattr(self, "pending_structures", None):
                self.pending_structures.clear()
            if getattr(self, "tiers", None):
                elapsed_t = self.now() - self.started
                self.tiers.tick(self, elapsed_t)
                if self.tiers.tier == 1:
                    if DemoAutopilot._is_tail_search(self, elapsed_t):
                        self.tiers.switch(self, elapsed_t, 'tail_search')
                    elif (getattr(self, "tiered_switch_on_last_marker", False)
                          and elapsed_t >= float(getattr(self, "tail_search_min_elapsed_s", 45.0))):
                        tracks = getattr(self, "tracks", None) or {}
                        confirmed = sum(1 for t in tracks.values() if isinstance(t, dict) and t.get("confirmed"))
                        if int(getattr(self, "target_count", 3)) - confirmed <= 1:
                            self.tiers.switch(self, elapsed_t, 'last_marker')
            self._check_goal_request()
            handoff = getattr(self, 'follow_path_handoff', None)
            if handoff is not None and self.now() - self.started < self.limit and handoff.wait():
                return
            if ((getattr(self,'arrival_enabled',False) or getattr(self,'compact_lookback_enabled',False))
                    and self.goal and self.action_kind=='arrival_face'
                    and not self.cancel_requested and self._arrival_priority()):
                cause = "marker_priority" if self._has_marker_preemption() else "ordinary"
                self._mark_compact_lookback_turn_cancel(cause)
                self.cancel()
            self._start_perimeter()
            now = self.now()
            self._update_speed_limit(now)
            self._sync_visit_confirmed()
            if self.batch is not None:
                self.batch.tick(self,now)
            if self.perimeter is not None and self.perimeter.active:
                done = (now - self.started >= self.limit
                        or sum(t["confirmed"] for t in self.tracks.values()) >= self.target_count)
                if not done and now - self.perimeter.started >= self.perimeter.time_cap:
                    self._end_perimeter(now, "time_cap")
                    if self.perimeter_goal is not None or self.perimeter_scan:
                        self.step_left = 0.
                        if self.step_timer is not None:
                            self._next_step()
                            self.perimeter_scan = False
                            self.need_scan = self.force_scan
                        elif (self.goal or self.pending) and not self.cancel_requested:
                            self.cancel()
                elif self.perimeter_dwell is not None:
                    if self.perimeter_dwell[2] <= now:
                        self._end_perimeter_dwell(now, "complete")
                    elif not done and self._perimeter_focus_ready(now):
                        self._end_perimeter_dwell(now, "marker_focus")
                if (not done and self.perimeter_guard_hold and self.perimeter.active and self.rec is None
                        and not (self.goal or self.pending)):
                    self._reset_idle_evidence()
                    self.last_nav = now
                    if now != self.last_clock:
                        self.last_clock, self.clock_wall = now, time.monotonic()
                    if time.monotonic() - self.clock_wall <= 10:
                        if now - self.last_status > 2:
                            self.report()
                            self.last_status = now
                        return
            if self.furniture_dwell is not None:
                if self.furniture_dwell[2] <= now < self.started + self.limit:
                    self._end_furniture_dwell("complete")
            if (self.batch is not None and self.batch.started is not None and not self.batch.queue
                    and self.furniture_dwell is None):
                self.batch.stop(self,"done","arrived")
            if self._watch_dead_end():
                return          # recovery owns the robot; v13 planning pauses
            if self.now() - self.started < self.limit and self._nav_unavailable():
                if getattr(self, "transit", None) is not None:
                    self.transit.finish(self, self.now(), "nav_unavailable")
                if getattr(self, 'weak_holder', None) is not None:
                    self.weak_holder.finish(self.now(), 'nav_unavailable')
                return          # Nav2 is being reset: wait (v13 checks the time limit itself)
            self._release_confirmed_inspection()
            if getattr(self, 'visits', None) is not None and self._prioritize_marker():
                return
        # Reprice queued stops on the live map after each dwell. Use the same Nav2/guard path.
        if (self.batch is not None and self.batch.started is not None and self.batch.queue
                and not (self.goal or self.pending or self.rec or self.finished or self.furniture_dwell)
                and self.now() >= self.observe_until and not self.perimeter_guard_hold):
            try:
                look = self._furniture_look(*self.grid_info(),self.robot(),self.batch.dest,0)
            except TransformException:
                look = None
            if look is not None:
                self.furniture_choice = look
                self.navigate(look.xy,look.yaw,'explore')
                return
            self.batch.stop(self,'aborted','no_live_pose')
        transit = getattr(self, 'transit', None)
        holder = getattr(self, 'weak_holder', None)
        if holder is not None and holder.active and holder.tick(self.now()):
            return
        hints = getattr(self, 'marker_hints', None)
        if hints is not None and self.started is not None and not self.finished and hints.tick(self.now()):
            return
        if transit is not None and transit.look and transit.tick(self, self.now()):
            return
        if self.abeam_glance and self.started is not None and not self.finished:
            import abeam
            if abeam.tick(self,self.now()): return
        if getattr(self, "_nflb_direct_turn", None) is not None:
            self._tick_nflb_direct_turn()
            if getattr(self, "_nflb_direct_turn", None) is not None:
                return
        if getattr(self, "_nflb_arrival_pending", None) is not None:
            self._tick_nflb_arrival_settle(from_odom=False)
            pend = getattr(self, "_nflb_arrival_pending", None)
            if pend is not None:
                if (bool(getattr(self, "nflb_precompute_next_enabled", False))
                        and pend.get("kind") == "scan_heading"
                        and pend.get("headings_computed", False)
                        and not (self.goal or self.pending or self.sweep_queue or self.rec or self.finished)
                        and self.started is not None
                        and int(getattr(self, "_nflb_dispatched", 0)) > 0
                        and getattr(self, "_nflb", None) is not None):
                    self._nflb_precompute_next()
                return
        if (not (self.goal or self.pending or self.sweep_queue or self.rec or self.finished)
                and self.started is not None
                and float(self.now()) < float(getattr(self, "observe_until", 0.0))
                and int(getattr(self, "_nflb_dispatched", 0)) > 0
                and getattr(self, "_nflb", None) is not None):
            if bool(getattr(self, "nflb_precompute_next_enabled", False)):
                self._nflb_precompute_next()
            if (bool(getattr(self, "nflb_still_gated_dwell_enabled", False))
                    and getattr(self, "_nflb_dwell_timer", None) is None):
                self._schedule_nflb_dwell_dispatch(max(0.01, float(self.observe_until) - float(self.now())))
        if self.sweep_queue and not (self.goal or self.pending or self.finished or self.rec):
            # Never bypass mission deadline, completion or a fresh marker inspection.
            now = self.now()
            if (self.started is None or now-self.started >= self.limit or
                sum(t['confirmed'] for t in self.tracks.values()) >= self.target_count or
                any(not t['confirmed'] and t['stamps'] and now-t['stamps'][-1]<2 for t in self.tracks.values())):
                self.sweep_queue.clear()
                self._nflb_sweep_active = False
            elif now < self.observe_until:
                return
            elif callable(getattr(self, "_nflb_l2_merge_already_done", None)) and self._nflb_l2_merge_already_done():
                self.sweep_queue.clear()
                self._nflb_sweep_active = False
            else:
                leg = self.sweep_queue.pop(0)
                kind, p = leg[:2]
                try:
                    x,y,h = self._pose()
                except TransformException:
                    self.sweep_queue.clear()
                    self._nflb_sweep_active = False
                else:
                    if kind == 'scan':
                        if (bool(getattr(self, "nflb_fast_scan_turn_enabled", False))
                                and bool(getattr(self, "_nflb_sweep_active", False))
                                and getattr(self, "recovery_pub", None) is not None):
                            self._start_nflb_direct_turn(float(p))
                        else:
                            self._sector_turn(sweep.wrap(p-h))
                        return
                    pts = np.linspace((x,y),p[:2],2+int(math.dist((x,y),p[:2])/.05))
                    if self._weave_safe(self.grid_info(),pts):
                        self.goal_start_xy, self.goal_xy = (x,y), p[:2]
                        self.prog_best, self.prog_t, self.prog_cancelled = None,None,False
                        self.last_nav = now
                        if len(leg) == 3:
                            self._dispatch_structure_pair(super().navigate, p[:2], p[2], leg[2])
                        else:
                            self._weave_continuation = (kind == "explore")
                            super().navigate(p[:2],p[2],kind)
                        return
                    self.sweep_queue.clear()
        if self.mac_view_goal is not None and self.mac_view_goal.dispatch():
            return
        if self.rec is not None and getattr(self, "_gv_active", None) is not None and self._gv_active.get("phase") == "scan":
            self._finish_gv_episode()
        else:
            self._maybe_finish_gv_scan()
        if (getattr(self, '_compact_lookback_pending_turn', False)
                and getattr(self, 'compact_lookback_enabled', False)
                and not (self.goal or self.pending or self.finished or self.rec or self.sweep_queue)
                and not self.need_scan
                and self.started is not None and self.now() >= self.observe_until):
            self._compact_lookback_pending_turn = False
            if self._compact_lookback_turn():
                return
        if self._check_nflb_goal_raised_preempt():
            return
        if self._check_frontier_cleared_preempt():
            return
        # Let normal marker inspection and navigation timeouts preempt the leg first.
        self._idle_plan_empty = False
        self._nflb_last_empty_pinch = False
        self._nflb_last_empty_edt_m = None
        super().tick()
        if self._idle_plan_empty:
            self._ghost_defer_no_other_work = True
        elif (self.goal is not None or self.pending) and self.action_kind in ("explore", "coverage"):
            self._ghost_defer_no_other_work = False
        if (bool(getattr(self, "pinched_start_retrace_enabled", False))
                and (self._nflb_last_empty_pinch or self._idle_plan_empty)
                and not (self.goal or self.pending or self.rec or self.finished)):
            try:
                pose = self._pose()
            except TransformException:
                pose = None
            if pose is not None:
                now_p = self.now()
                pinch_edt = self._can_pinched_start_retrace(
                    pose, now_p, edt_hint=getattr(self, "_nflb_last_empty_edt_m", None)
                )
                if pinch_edt is not None:
                    self._reset_idle_evidence()
                    self._last_pinched_retrace_t = now_p
                    self.idle_escapes += 1
                    self.last_nav = now_p
                    self.event(
                        "idle_escape",
                        n=self.idle_escapes,
                        step="retrace",
                        trigger="pinched_start",
                        start_edt_m=round(pinch_edt, 3),
                    )
                    self._start_recovery("idle", pose, now_p)
                    return
        if self._idle_plan_empty and self.idle_escapes == 1:
            try:
                pose = self._pose()
            except TransformException:
                self._reset_idle_evidence()
            else:
                self._watch_idle(pose, self.now(), empty_plan=True)
                if self.rec is not None:
                    return
        if holder is not None and not self.finished and holder.tick(self.now()):
            return
        if (transit is not None and self.started is not None and not self.finished
                and not self._glance and self.now() < self.started + self.limit
                and (holder is None or len(transit.attempts) + len(holder.attempts) < holder.combined_limit)):
            transit.tick(self, self.now())

    def _rollback_frontier_streak(self, prev_gv_consec=None):
        if bool(getattr(self, "frontier_streak_rollback", False)):
            cur = int(getattr(self, "frontier_streak", 0))
            if cur > 0:
                self.frontier_streak = cur - 1
        if prev_gv_consec is not None and int(getattr(self, "_gv_consecutive", 0)) == 0:
            self._gv_consecutive = int(prev_gv_consec)

    def _pop_frontier_streak_req(self, future, active_goal_handle, kind):
        """Return True and clear `_frontier_streak_req` iff `future`/`active_goal_handle` strictly matches it."""
        self._weave_continuation = False
        self._last_popped_fs_gv_consec = None
        rec = getattr(self, "_frontier_streak_req", None)
        if rec is None:
            return False
        rf = rec.get("res_future")
        h = rec.get("handle")
        matched = (rf is not None and rf is future) or (
            rf is None and h is not None and h is active_goal_handle
        )
        if not matched:
            return False
        self._last_popped_fs_gv_consec = rec.get("prev_gv_consec")
        self._frontier_streak_req = None
        return True

    def _finish_gv_episode(self):
        """Complete an active Global View episode and stamp `_last_global_t` in ROS sim time."""
        rec = getattr(self, "_gv_active", None)
        if rec is None:
            return False
        self._gv_active = None
        if bool(getattr(self, "global_view_cooldown_from_completion", False)):
            self._last_global_t = float(self.now())
        return True

    def _is_stale_result_future(self, future):
        """True iff `future` is a stale result callback belonging to an older goal/spin while a new one is active."""
        cur_goal = getattr(self, "goal", None)
        act_rf = getattr(self, "_active_res_future", None)
        act_h = getattr(self, "_active_goal_handle", None)
        kind = getattr(self, "action_kind", None)
        gv = getattr(self, "_gv_active", None)
        if gv is not None and gv.get("phase") == "scan" and kind in ("scan", "arrival_face"):
            srf = gv.get("scan_res_future")
            if srf is not None and future is not srf:
                return True
            sh = gv.get("scan_handle")
            if srf is None and sh is not None and cur_goal is sh and act_rf is not None and future is not act_rf:
                return True
            if srf is None and gv.get("scan_req_future") is not None and cur_goal is None and bool(getattr(self, "pending", False)):
                return True
        nflb_req = getattr(self, "_nflb_nav_req", None)
        if nflb_req is not None:
            nrf = nflb_req.get("res_future")
            if nrf is not None and future is not nrf:
                return True
            if nrf is None and nflb_req.get("req_future") is not None and nflb_req.get("handle") is None:
                return True
        if kind != "structure_view":
            if cur_goal is not None and act_rf is not None and act_h is cur_goal and future is not act_rf:
                return True
            if (bool(getattr(self, "pending", False))
                    and getattr(self, "_req_future", None) is not None
                    and cur_goal is None
                    and (act_rf is None or future is not act_rf)):
                return True
        return False

    def _maybe_finish_gv_scan(self):
        """Complete a GV episode in 'scan' phase once its scan/spin/sweep_queue/dwell finishes."""
        rec = getattr(self, "_gv_active", None)
        if rec is None or rec.get("phase") != "scan":
            return False
        if (getattr(self, "goal", None) is not None
                or bool(getattr(self, "pending", False))
                or rec.get("scan_req_future") is not None
                or rec.get("scan_handle") is not None
                or rec.get("scan_res_future") is not None
                or bool(getattr(self, "need_scan", False))
                or bool(getattr(self, "sweep_queue", None))
                or getattr(self, "_nflb_direct_turn", None) is not None
                or float(getattr(self, "step_left", 0.0) or 0.0) > 0.05
                or getattr(self, "step_timer", None) is not None
                or float(getattr(self, "observe_until", 0.0) or 0.0) > float(self.now())):
            return False
        return self._finish_gv_episode()

    def _pop_gv_nav_req(self, future, active_goal_handle):
        """Return True and clear `_gv_active` iff `future`/`active_goal_handle` strictly matches its active nav."""
        rec = getattr(self, "_gv_active", None)
        if rec is None or rec.get("phase") != "nav":
            return False
        rf = rec.get("res_future")
        h = rec.get("handle")
        matched = (rf is not None and rf is future) or (
            rf is None and h is not None and h is active_goal_handle
        )
        if not matched:
            return False
        self._gv_active = None
        return True

    def _gv_consecutive_guard_active(self, has_frontiers):
        """True when N consecutive GV hubs ran while reachable frontiers remain -> next pick must be frontier."""
        max_c = max(0, int(getattr(self, "global_view_max_consecutive", 0)))
        if max_c <= 0 or not bool(has_frontiers):
            return False
        if int(getattr(self, "_gv_guard_frontier_rejects", 0)) >= 2:
            return False
        return int(getattr(self, "_gv_consecutive", 0)) >= max_c

    def _record_rejected_frontier(self, rec, reason="rejected"):
        """Temporarily exclude a rejected/lost frontier goal so consecutive-GV guard never loops on it."""
        gxy = rec.get("goal_xy") if isinstance(rec, dict) else getattr(self, "goal_xy", None)
        now_t = float(self.now())
        if gxy is not None:
            add_fn = getattr(self, "_add_temp_goal_block", None)
            if callable(add_fn):
                base_ttl = float(getattr(self, "failed_goal_cooldown_s", 0.0) or 0.0)
                rej_ttl = min(30.0, max(15.0, base_ttl * 0.25)) if base_ttl > 0.0 else 20.0
                base_r = float(getattr(self, "failed_goal_cooldown_radius_m", 0.85) or 0.85)
                rej_r = min(0.75, max(0.50, base_r * 0.5))
                if getattr(self, "_region_guard", None):
                    self._region_guard.failed(gxy, now_t, rej_r)
                try:
                    add_fn(gxy, now_t, radius_m=rej_r, ttl_s=rej_ttl)
                except TypeError:
                    add_fn(gxy, now_t)
        prev_gvc = rec.get("prev_gv_consec") if isinstance(rec, dict) else None
        max_c = max(0, int(getattr(self, "global_view_max_consecutive", 0)))
        if max_c > 0 and prev_gvc is not None and int(prev_gvc) >= max_c:
            self._gv_guard_frontier_rejects = int(getattr(self, "_gv_guard_frontier_rejects", 0)) + 1
            self.event(
                "frontier_goal_rejected_temp_blocked",
                reason=reason,
                x=round(float(gxy[0]), 2) if gxy is not None else None,
                y=round(float(gxy[1]), 2) if gxy is not None else None,
                guard_rejects=self._gv_guard_frontier_rejects,
            )

    def _cleared_frontier_allowed_fn(self, base_allowed, grid, res, origin, robot):
        """Wrap an `allowed(pts)` mask to exclude already-cleared C4 cells inside each frontier cluster
        BEFORE frontier_goals_outside's per-component argmax (preserving eligible cells 0.05 m away)."""
        if not (bool(getattr(self, "frontier_cleared_preempt", False))
                and bool(getattr(self, "frontier_cleared_prefilter", False))):
            return base_allowed
        rx, ry = float(robot[0]), float(robot[1])
        min_dist = float(getattr(self, "frontier_cleared_min_dist_m", 0.6))
        rad = float(getattr(self, "frontier_cleared_radius_m", 1.3))
        max_unk = max(1, int(getattr(self, "frontier_cleared_max_unknown", 6)))

        def _allowed_not_cleared(pts):
            arr = np.atleast_2d(np.asarray(pts, dtype=float))
            if not len(arr):
                return np.zeros(0, dtype=bool)
            ok = (
                np.asarray(base_allowed(arr), dtype=bool).copy()
                if base_allowed is not None
                else np.ones(len(arr), dtype=bool)
            )
            if not np.any(ok):
                return ok
            for idx in np.flatnonzero(ok):
                gx, gy = float(arr[idx, 0]), float(arr[idx, 1])
                if math.hypot(gx - rx, gy - ry) <= min_dist:
                    continue
                unk_cnt, in_bounds = count_unknown_within_radius(grid, res, origin, (gx, gy), radius_m=rad)
                if in_bounds > 0 and unk_cnt < max_unk:
                    ok[idx] = False
            return ok

        return _allowed_not_cleared

    def _frontier_cleared_info(self, grid, res, origin, robot_xy, goal_xy):
        """Return (is_cleared, dist_m, unk_cnt, rad) matching the C4 frontier_cleared_preempt rule."""
        gx, gy = float(goal_xy[0]), float(goal_xy[1])
        rx, ry = float(robot_xy[0]), float(robot_xy[1])
        dist_to_goal = math.hypot(gx - rx, gy - ry)
        min_dist = float(getattr(self, "frontier_cleared_min_dist_m", 0.6))
        rad = float(getattr(self, "frontier_cleared_radius_m", 1.3))
        if dist_to_goal <= min_dist:
            return False, dist_to_goal, None, rad
        max_unk = max(1, int(getattr(self, "frontier_cleared_max_unknown", 6)))
        unk_cnt, in_bounds = count_unknown_within_radius(grid, res, origin, (gx, gy), radius_m=rad)
        return (in_bounds > 0 and unk_cnt < max_unk), dist_to_goal, unk_cnt, rad

    def _filter_cleared_frontiers(self, points, grid, res, origin, robot):
        """Drop frontier goals that already satisfy the C4 frontier_cleared_preempt condition."""
        if (not points
                or not bool(getattr(self, "frontier_cleared_preempt", False))
                or not bool(getattr(self, "frontier_cleared_prefilter", False))):
            return points
        return [
            p for p in points
            if not self._frontier_cleared_info(grid, res, origin, robot, p)[0]
        ]

    def _check_nflb_goal_raised_preempt(self):
        """Cancel active NFLB nav goal immediately if `self.raised` newly paints within 0.35 m of it.

        Prevents driving underneath newly observed above-LiDAR overhangs (e.g. lockers) while
        approaching an NFLB pose that was planned before the camera observed that overhang.
        """
        if not (bool(getattr(self, "nflb_enabled", False)) and bool(getattr(self, "nflb_cancel_on_raised", False))):
            return False
        nflb_goal = getattr(self, "_nflb_goal", None)
        raised = getattr(self, "raised", None)
        if (nflb_goal is None or raised is None or not getattr(raised, "cells", None)
                or self.goal is None or self.pending or self.cancel_requested or self.finished
                or self.rec is not None or self.action_kind != "coverage"):
            return False
        radius_m = max(0.35, float(getattr(self, "nflb_raised_cancel_radius_m", 0.35) or 0.35))
        gxy = np.asarray(nflb_goal.xy, dtype=float).reshape(1, 2)
        if not bool(self._raised_near_metric(gxy, radius_m)[0]):
            return False
        self._nflb_raised_preempt_handle = self.goal
        nflb_mgr = getattr(self, "_nflb", None)
        if nflb_mgr is not None:
            nflb_mgr.mark_pose_failed(nflb_goal.xy)
        self._add_temp_goal_block(nflb_goal.xy, self.now())
        self.event(
            "nflb_raised_preempt",
            x=round(float(nflb_goal.xy[0]), 2),
            y=round(float(nflb_goal.xy[1]), 2),
            radius_m=round(radius_m, 2),
            tier=int(nflb_goal.tier),
        )
        self.cancel()
        return True

    def _check_frontier_cleared_preempt(self):
        """Cancel an active plain frontier explore goal early once LiDAR has already
        cleared its unknown region (< frontier_cleared_max_unknown cells within radius).

        Pure occupancy-grid geometry (100% RTF-invariant). Never preempts marker pulls,
        furniture/perimeter/outline legs, scans, coverage, approaches, or recovery.
        """
        if not bool(getattr(self, "frontier_cleared_preempt", False)):
            return False
        if (self.goal is None or self.pending or self.cancel_requested or self.finished
                or self.rec is not None or self.started is None or self.map_msg is None
                or self.action_kind != "explore" or self.goal_xy is None
                or self.now() >= self.started + self.limit):
            return False
        if (getattr(getattr(self, "pulls", None), "active", None) is not None
                or getattr(self, "perimeter_goal", None) is not None
                or getattr(self, "furniture_goal", None) is not None
                or getattr(self, "outline_goal", None) is not None
                or getattr(self, "_priority_marker", None) is not None
                or bool(getattr(self, "sweep_queue", None))):
            return False
        transit = getattr(self, "transit", None)
        if transit is not None and getattr(transit, "look", None):
            return False
        holder = getattr(self, "weak_holder", None)
        if holder is not None and getattr(holder, "active", False):
            return False
        try:
            rx, ry = self._pose()[:2]
            grid, res, origin = self.grid_info()
        except TransformException:
            return False
        gx, gy = float(self.goal_xy[0]), float(self.goal_xy[1])
        cleared, dist_to_goal, unk_cnt, rad = self._frontier_cleared_info(
            grid, res, origin, (rx, ry), (gx, gy)
        )
        if not cleared:
            return False
        self._frontier_cleared_preempt_handle = self.goal
        self.event(
            "frontier_cleared_preempt",
            x=round(gx, 2), y=round(gy, 2), dist_m=round(dist_to_goal, 2),
            unknown_cells=unk_cnt, radius_m=rad,
        )
        self.cancel()
        return True

    # --- dead-end recovery: retrace the way in ---------------------------------
    def _pose(self):
        tr = self.tf.lookup_transform("map", "base_link", rclpy.time.Time()).transform
        return tr.translation.x, tr.translation.y, _yaw_from_quat(tr.rotation)

    def _on_guard(self, msg):
        self.guard_state_raw = msg.data
        try:
            state = json.loads(msg.data)
            if not isinstance(state, dict):
                return
            self.guard_radial = state.get("radial")
            self.guard_rear = state.get("rear")
            self.guard_front = state.get("front")
            self._guard_at = time.monotonic()
            self.perimeter_guard_hold = (state.get("estop") is True or state.get("mission_stop") is True
                                         or state.get("docked") is True or state.get("wheels") is False)
        except (TypeError, ValueError):
            pass

    # --- v2 start escape: the run always begins and always leaves its start ----------------------
    def _start_escape_active(self):
        """True while start_escape is on, the mission runs and the robot has not yet departed."""
        return (bool(getattr(self, "start_escape_enabled", False))
                and getattr(self, "started", None) is not None and not getattr(self, "finished", False)
                and not getattr(self, "_start_departed", False))

    def _start_escape_update(self, pose):
        """Remember the start pose; mark departure once start_escape_depart_m away and restore the footprint."""
        if not bool(getattr(self, "start_escape_enabled", False)) or getattr(self, "_start_departed", False):
            return
        start = getattr(self, "_start_escape_xy", None)
        if start is None:
            self._start_escape_xy = (float(pose[0]), float(pose[1]))
            return
        moved = math.dist(pose[:2], start)
        if moved >= float(getattr(self, "start_escape_depart_m", 0.6)):
            self._start_departed = True
            if getattr(self, "_start_escape_footprint", False):
                self._start_escape_footprint = False
                self._set_costmap_radius(float(getattr(self, "start_escape_restore_radius_m", 0.245)))
            self.event("start_departed", moved_m=round(moved, 2),
                       footprint_restored=bool(getattr(self, "_start_escape_shrunk_once", False)))

    def _start_escape_on_block(self, cause):
        """A start block before departure: shrink the Nav2 footprint once (never wait, never refuse)."""
        if not self._start_escape_active():
            return False
        if not getattr(self, "_start_escape_footprint", False):
            self._start_escape_footprint = True
            self._start_escape_shrunk_once = True
            self._set_costmap_radius(float(getattr(self, "start_escape_radius_m", 0.175)))
            self.event("start_escape_footprint", cause=cause,
                       radius_m=float(getattr(self, "start_escape_radius_m", 0.175)),
                       radial=getattr(self, "guard_radial", None))
        return True

    def _escape_min_radial(self, default):
        """Radial clearance needed for the in-place turn / short back-out of a recovery."""
        if self._start_escape_active():
            return min(float(default), float(getattr(self, "start_escape_turn_min_radial_m", 0.20)))
        return float(default)

    def _set_costmap_radius(self, radius):
        """Fire-and-forget robot_radius change on both Nav2 costmaps (dynamic parameter, Jazzy)."""
        try:
            from rcl_interfaces.msg import Parameter as RclParameter, ParameterType, ParameterValue
            from rcl_interfaces.srv import SetParameters
        except ImportError:
            return
        clients = getattr(self, "_costmap_param_clients", None)
        if clients is None:
            make = getattr(self, "create_client", None)
            if not callable(make):
                return
            clients = self._costmap_param_clients = [
                make(SetParameters, f"/{n}/{n}/set_parameters") for n in ("global_costmap", "local_costmap")]
        req = SetParameters.Request()
        req.parameters = [RclParameter(name="robot_radius", value=ParameterValue(
            type=ParameterType.PARAMETER_DOUBLE, double_value=float(radius)))]
        sent = 0
        for c in clients:
            try:
                if c.service_is_ready():
                    c.call_async(req)
                    sent += 1
            except Exception:  # noqa: BLE001 - never let a parameter call stop the mission
                pass
        self.event("costmap_radius_request", radius_m=float(radius), sent=sent)

    def _watch_dead_end(self):
        """Record breadcrumbs, detect a dead end; True while a recovery is running."""
        now = self.now()
        try:
            pose = self._pose()
        except TransformException:
            self._reset_idle_evidence()
            return now < self.started + self.limit and (self.rec is not None or
                getattr(self, '_unlocated_bump', None) is not None or getattr(self, '_bumper_cancel_hold', False))
        self._start_escape_update(pose)
        escape = getattr(self, 'bumper_escape', None)
        if escape:
            escape.update(pose)
            if self._unlocated_bump is not None and now < self.started + self.limit:
                msg, self._unlocated_bump = self._unlocated_bump, None
                self.last_bump = now
                self._record_bump(msg, pose, now)
            if self._bumper_cancel_hold and now < self.started + self.limit:
                self.last_nav = now
                if self.goal or self.pending:
                    return True
                self._bumper_cancel_hold = False
            if self.rec is None and self._bumper_pressed(now) and now < self.started + self.limit:
                self.last_nav = now
                self._send_recovery()
                return True
        if self.rec is None:
            if getattr(self, 'visits', None) is not None:
                self.visits.add(pose[:2])
            self.trail.add(pose[:2])
            self.stuck.update(pose[:2], now)
            nav_since = self.action_start if (self.goal or self.pending) and self.action_kind in NAV_KINDS else None
            why = self.stuck.stuck(now, nav_since) if self.retrace_enabled else None
            if why is None and 0 < self.force_recovery_at <= now - self.started and not self.forced:
                why, self.forced = "forced_test", True
            if why and self.recoveries < self.max_recoveries and (self.trail.length() >= 0.3 or getattr(self, "recovery_escape_v2", False)):
                self._start_recovery(why, pose, now)
            elif why:
                self.stuck.reset(pose[:2], now)
            if self.rec is None:
                self._watch_progress(pose, now)
                self._watch_idle(pose, now)
        if self.rec is None and self.retrace_enabled:
            cooldown_ok = (now - getattr(self, "_last_start_blocked_time", -1e9)) >= 20.0
            pre_depart = self._start_escape_active()
            tight_thr = float(getattr(self, "instant_abort_tight_radial_m", 0.0) or 0.0)
            radial_now = getattr(self, "guard_radial", None)
            tight = (tight_thr > 0.0 and self.instant_aborts == 1 and self.unblocks < 6
                     and radial_now is not None and float(radial_now) < tight_thr)
            if tight:
                self.event("instant_abort_tight", radial=round(float(radial_now), 3), threshold_m=tight_thr)
            if ((pre_depart and self.instant_aborts >= 1)
                    or tight
                    or (self.unblocks < 6 and self.instant_aborts >= 2)
                    or (self.unblocks >= 6 and self.instant_aborts >= 3 and cooldown_ok)):
                self.instant_aborts = 0
                if pre_depart:
                    self._start_escape_on_block("start_blocked")
                if getattr(self, "recovery_escape_v3", False) and not pre_depart:
                    spot_fails = self._recent_spot_fails(pose, now)
                    if len(spot_fails) >= 3 and (now - max(s[2] for s in spot_fails)) < 90.0:
                        self._add_recovery_block(pose[:2], "start_blocked_exhausted", 1.8)
                        self.event("start_blocked_suppressed", x=round(float(pose[0]), 3),
                                   y=round(float(pose[1]), 3), spot_fails=len(spot_fails))
                        spot_exhausted = True
                    else:
                        spot_exhausted = False
                else:
                    spot_exhausted = False
                if not spot_exhausted:
                    self._last_start_blocked_time = now
                    self._trim_virtual_near_robot(pose)
                    self._start_recovery("start_blocked", pose, now)
        elif self.rec is None and self.instant_aborts >= 2:
            self.instant_aborts = 0
            self._trim_virtual_near_robot(pose)
        if self.rec is not None:
            self.last_nav = now
            if now - self.started >= self.limit:
                self._end_recovery("time_limit", pose, now)
                return False
            if now - self.last_status > 2:
                self.report()
                self.last_status = now
            return True
        return False

    def _on_escape_scan(self, msg):
        self._latest_scan = msg
        try:
            self._latest_scan_t = float(self.now())
        except Exception:
            self._latest_scan_t = 0.0

    def _recent_spot_fails(self, pose, now, radius=0.65, window_s=180.0):
        spots = getattr(self, "_recovery_fail_spots", None)
        if not spots:
            return []
        return [s for s in spots if math.hypot(pose[0] - s[0], pose[1] - s[1]) <= radius and 0.0 <= now - s[2] <= window_s]

    def _add_recovery_block(self, xy, why, radius):
        blocked = getattr(self, "blocked", None)
        zones = getattr(blocked, "zones", None) if blocked is not None else None
        if not isinstance(zones, list):
            return False
        x, y, rad = float(xy[0]), float(xy[1]), float(radius)
        if any(math.hypot(x - zx, y - zy) < 0.25 and zr >= rad for zx, zy, _, zr in zones):
            return False
        zones.append((x, y, str(why), rad))
        self._publish_blocked()
        return True

    def _raised_corridor_half_width(self):
        """Quantization-aware lateral guard for CollisionMemory points (>= 0.270 m parent floor)."""
        cell = float(getattr(getattr(self, "_collision", None), "cell", 0.05) or 0.05)
        disk = max(0.245, float(getattr(self, "reposition_turn_radius", 0.245) or 0.245))
        return max(0.270, disk + 0.5 * cell + 0.010)

    def _open_sector_target(self, pose, *, avoid_map_yaws=(), relaxed=False):
        """Find widest LiDAR-clear (+ raised-aware under v3) escape heading in map frame."""
        msg = getattr(self, "_latest_scan", None)
        if msg is None:
            return None
        scan_t = getattr(self, "_latest_scan_t", -math.inf)
        try:
            now_val = float(self.now())
            age = now_val - float(scan_t)
        except Exception:
            return None
        if not (0.0 <= age <= 2.0):
            return None
        tx = ty = syaw = 0.0
        frame_id = getattr(getattr(msg, "header", None), "frame_id", "") or ""
        if frame_id and frame_id != "base_link" and hasattr(self, "tf"):
            try:
                tr = self.tf.lookup_transform("base_link", frame_id, rclpy.time.Time()).transform
                tx, ty = float(tr.translation.x), float(tr.translation.y)
                syaw = _yaw_from_quat(tr.rotation)
            except (TransformException, AttributeError, ValueError, TypeError):
                return None
        v3 = bool(getattr(self, "recovery_escape_v3", False))
        extra_pts = []
        if v3 and getattr(self, "_collision", None) is not None:
            try:
                pts = self._collision.snapshot(now_val, pose[:2], 0.0)
                if len(pts):
                    dx = pts[:, 0] - pose[0]
                    dy = pts[:, 1] - pose[1]
                    ca, sa = math.cos(pose[2]), math.sin(pose[2])
                    fwd = dx * ca + dy * sa
                    lat = -dx * sa + dy * ca
                    d2 = fwd * fwd + lat * lat
                    keep = (d2 >= 0.16 * 0.16) & (d2 <= 3.0 * 3.0)
                    extra_pts = list(zip(fwd[keep].tolist(), lat[keep].tolist()))
            except Exception:
                extra_pts = []
        avoid_base = [math.remainder(float(ay) - pose[2], 2.0 * math.pi) for ay in avoid_map_yaws]
        if v3:
            # Never narrower than parent's 0.28 m corridor_half_w!
            cw = max(0.28, self._raised_corridor_half_width())
            mc = 0.45 if relaxed else 0.50
            choice = open_sector_escape_yaw(
                msg.ranges, msg.angle_min, msg.angle_increment, msg.range_min, msg.range_max,
                tx=tx, ty=ty, sensor_yaw=syaw, corridor_half_w=cw, min_clear_m=mc,
                extra_pts=extra_pts, avoid_yaws=avoid_base, center_corridor=True,
            )
            if choice is None and not relaxed:
                choice = open_sector_escape_yaw(
                    msg.ranges, msg.angle_min, msg.angle_increment, msg.range_min, msg.range_max,
                    tx=tx, ty=ty, sensor_yaw=syaw, corridor_half_w=cw, min_clear_m=0.45,
                    extra_pts=extra_pts, avoid_yaws=avoid_base, center_corridor=True,
                )
        else:
            choice = open_sector_escape_yaw(
                msg.ranges, msg.angle_min, msg.angle_increment, msg.range_min, msg.range_max,
                tx=tx, ty=ty, sensor_yaw=syaw,
            )
        if choice is None:
            return None
        delta_base, clear_m = choice
        return math.remainder(pose[2] + delta_base, 2.0 * math.pi), float(clear_m)

    def _begin_open_sector(self, r, pose, now, avoid_map_yaws=None):
        v3 = bool(getattr(self, "recovery_escape_v3", False))
        avoid = list(r.get("avoid_yaws", ())) if avoid_map_yaws is None else list(avoid_map_yaws)
        os_choice = (self._open_sector_target(pose, avoid_map_yaws=avoid, relaxed=bool(r.get("escalated")))
                     if v3 else self._open_sector_target(pose))
        if os_choice is None:
            return False
        r["phase"], r["phase_t"] = "open_sector", now
        r["open_sub"] = "turn"
        r["escape_yaw"], r["escape_clear_m"] = os_choice
        r["open_init_err"] = abs(math.remainder(os_choice[0] - pose[2], 2.0 * math.pi))
        return True

    def _start_escalated_reverse(self, r, pose, now):
        guard_fresh = (time.monotonic() - getattr(self, "_guard_at", -math.inf)) <= 1.5
        guard_rear = getattr(self, "guard_rear", None)
        rear_ok = (guard_fresh and isinstance(guard_rear, (int, float))
                   and math.isfinite(guard_rear) and guard_rear >= 0.30)
        radial_ok = self.guard_radial is None or self.guard_radial >= self._escape_min_radial(0.26)
        if not (rear_ok and radial_ok):
            return False
        r["escalated_rev_tried"] = True
        r["phase"], r["phase_t"] = "escalated_reverse", now
        r["esc_rev_start"] = pose[:2]
        r["esc_rev_start_radial"] = self.guard_radial
        return True

    def _finish_open_sector_fail(self, r, pose, now, outcome="open_sector_blocked"):
        v3 = bool(getattr(self, "recovery_escape_v3", False))
        if v3:
            if r.get("escape_yaw") is not None:
                ey = float(r["escape_yaw"])
                r.setdefault("avoid_yaws", []).append(ey)
                r.setdefault("failed_yaws", []).append(ey)
            if not r.get("open_sector_retried"):
                r["open_sector_retried"] = True
                if self._begin_open_sector(r, pose, now):
                    self.event("recovery_open_sector_retry", why=r["why"],
                               escape_yaw=round(r["escape_yaw"], 2), clear_m=round(r["escape_clear_m"], 2))
                    return
            if (not r.get("escalated_rev_tried")
                    and (r.get("escalated") or r.get("spot_fail_count", 0) >= 1)
                    and self._start_escalated_reverse(r, pose, now)):
                self.event("recovery_escalate_reverse", why=r["why"],
                           spot_fails=r.get("spot_fail_count", 0), rear=getattr(self, "guard_rear", None),
                           radial=self.guard_radial)
                return
        self._end_recovery(outcome, pose, now)

    def _start_recovery(self, why, pose, now):
        if getattr(self, "_arrival_relook", None):
            self._arrival_relook.discard()
        self._reset_idle_evidence()
        if getattr(self, 'transit', None) is not None:
            self.transit.finish(self, self.now(), 'recovery')
        if getattr(self, 'weak_holder', None) is not None:
            self.weak_holder.finish(self.now(), 'recovery')
        if getattr(self, 'marker_hints', None) is not None:
            self.marker_hints.finish(self.now(), 'recovery')
        self._end_furniture_dwell("recovery")
        self._end_perimeter_dwell(now, "recovery")
        self.sweep_queue.clear()
        self._nflb_sweep_active = False
        self._nflb_arrival_pending = None
        self._nflb_precomp = None
        if callable(getattr(self, "_cancel_nflb_dwell_timer", None)):
            self._cancel_nflb_dwell_timer()
        if callable(getattr(self, "_stop_nflb_direct_turn", None)):
            self._stop_nflb_direct_turn(aborted=True)
        if why == "bump":
            self.bump_recoveries += 1
        elif why == "start_blocked":
            self.unblocks += 1
        else:
            self.recoveries += 1
        if (self.goal or self.pending) and not self.cancel_requested:
            self.cancel()
        wps = self.trail.back(pose[:2], self.reverse_max)
        v3 = bool(getattr(self, "recovery_escape_v3", False))
        spot_fails = self._recent_spot_fails(pose, now) if v3 else []
        escalated = bool(v3 and why == "start_blocked" and len(spot_fails) >= 2)
        avoid_yaws = []
        for s in spot_fails:
            sy = s[3]
            if isinstance(sy, (tuple, list)):
                avoid_yaws.extend(float(v) for v in sy if v is not None)
            elif sy is not None:
                avoid_yaws.append(float(sy))
        self.rec = dict(phase="reverse" if wps else "retrace", why=why, t0=now, wps=wps, i=0,
                        start=pose[:2], last_xy=pose[:2], last_yaw=pose[2], last_move=now, phase_t=now, sent=False,
                        start_radial=self.guard_radial, last_trans_xy=pose[:2], last_trans_t=now,
                        reposition_tried=False, open_sector_tried=False,
                        spot_fail_count=len(spot_fails), escalated=escalated, avoid_yaws=avoid_yaws,
                        failed_yaws=[], reverse_moved=0.0, open_sector_retried=False, escalated_rev_tried=False)
        if why not in ("bump", "start_blocked") and self.blocked.add(pose[:2], "stuck", "stuck"):
            self._publish_blocked()
        elif why == "start_blocked" and (getattr(self, "recovery_escape_v2", False) or v3):
            spots = getattr(self, "_start_blocked_spots", None)
            if spots is None:
                spots = self._start_blocked_spots = deque(maxlen=6)
            repeated = any(math.hypot(pose[0] - sx, pose[1] - sy) <= 0.60 and 0.0 <= now - st <= 120.0
                           for sx, sy, st in spots)
            spots.append((float(pose[0]), float(pose[1]), float(now)))
            if (repeated or len(spot_fails) >= 1) and getattr(self, "blocked", None) is not None:
                spot_r = (1.5 if len(spot_fails) >= 2 else 1.0) if v3 else 0.50
                self._add_recovery_block(pose[:2], "start_blocked", spot_r)
                if v3:
                    for rec_goal in (getattr(self, "_last_reached_goal", None),
                                     getattr(self, "_last_aborted_goal", None)):
                        if (rec_goal is not None and 0.0 <= now - rec_goal[3] <= 180.0
                                and math.hypot(pose[0] - rec_goal[0], pose[1] - rec_goal[1]) <= 2.0):
                            self._add_recovery_block(rec_goal[:2], "start_blocked_goal", 1.3)
        self.event("recovery_start", why=why, n=self.recoveries + self.bump_recoveries + self.unblocks,
                   x=pose[0], y=pose[1],
                   reverse_waypoints=len(wps), trail_m=round(self.trail.length(), 2), radial=self.guard_radial,
                   **({"escalated": escalated, "spot_fails": len(spot_fails)} if v3 else {}))
        if why == "bump" and getattr(self, "bump_quick_escape", False):
            self._begin_bump_quick(self.rec, pose, now)

    # Contact cone for the bump quick escape: open_sector_escape_yaw drops headings within 0.55 rad of each
    # avoid yaw, so these offsets exclude |heading - contact| < 1.65 rad (94.5 deg). Driving forward on any
    # remaining heading moves the robot away from the contact point.
    BUMP_QUICK_CONE = (-1.1, -0.55, 0.0, 0.55, 1.1)

    def _begin_bump_quick(self, r, pose, now):
        """v3.2: answer a bump with an in-place turn away from the contact plus a short forward drive.

        Uses the existing open_sector phase (LiDAR + raised-point heading, fresh-front / radial / raised
        checks while driving) with every recorded contact <= 0.45 m away excluded. Never reverses. Returns
        False (and leaves the existing reverse/retrace recovery untouched) when it cannot start."""
        escape = getattr(self, "bumper_escape", None)
        radial = getattr(self, "guard_radial", None)
        # BumperEscape merges hits < 0.20 m apart (one -60 + one -30 deg event become one disk), so the raw
        # contact points of this recovery are kept as well.
        raw = r.setdefault("quick_hits", []) if r is not None else []
        last = getattr(self, "_last_bump_hit", None)
        if last is not None and tuple(last) not in raw:
            raw.append(tuple(last))
        contacts = ([math.atan2(h[1] - pose[1], h[0] - pose[0]) for h in list(escape.hits) + raw
                     if math.dist(h, pose[:2]) <= 0.45] if escape is not None else [])
        reason = None
        if r is None or escape is None or not getattr(self, "recovery_escape_v3", False):
            reason = "needs_bumper_escape_v3"
        elif not contacts:
            reason = "no_contact"
        elif radial is not None and radial < self._escape_min_radial(0.25):
            reason = "tight"
        else:
            cones = [c + k for c in contacts for k in self.BUMP_QUICK_CONE]
            r["avoid_yaws"] = [y for y in r.get("avoid_yaws", []) if y not in r.get("quick_cones", ())] + cones
            r["quick_cones"] = cones
            if not self._begin_open_sector(r, pose, now):
                reason = "no_open_sector"
        if reason is not None:
            if r is not None and r.get("quick"):
                r["quick"] = False
            self.event("bump_quick_skipped", reason=reason, radial=radial, contacts=len(contacts))
            return False
        r["quick"] = True
        r["quick_n"] = r.get("quick_n", 0) + 1
        r["open_sector_tried"] = True
        self.event("bump_quick_escape", n=r["quick_n"], turn_deg=round(math.degrees(
                       math.remainder(r["escape_yaw"] - pose[2], 2.0 * math.pi)), 1),
                   clear_m=round(r["escape_clear_m"], 2), radial=radial,
                   contact_deg=[round(math.degrees(math.remainder(c - pose[2], 2.0 * math.pi)), 1)
                                for c in contacts])
        return True

    def _on_reverse_veto(self, stamp):
        # A queued stop from a previous recovery must not cancel this attempt.
        r = self.rec
        ns = stamp.sec * 1_000_000_000 + stamp.nanosec
        if (r and r["phase"] == "reverse" and "first_reverse_ns" in r
                and r["first_reverse_ns"] <= ns <= r["last_reverse_ns"]):
            r["sweep_veto"] = True

    def _send_recovery(self, v=0.0, w=0.0):
        if (getattr(self, "run_meta_diagnostics_enabled", False) is True
                and getattr(self, "_terminal_reason", None) is not None):
            v = w = 0.0
        m = TwistStamped()
        m.header.stamp = self.get_clock().now().to_msg()
        m.header.frame_id = "base_link"
        m.twist.linear.x, m.twist.angular.z = float(v), float(w)
        if self.recovery_swept_handoff and v < 0 and self.rec is not None:
            ns = m.header.stamp.sec * 1_000_000_000 + m.header.stamp.nanosec
            self.rec.setdefault("first_reverse_ns", ns)
            self.rec["last_reverse_ns"] = ns
        self.recovery_pub.publish(m)

    def _recovery_tick(self):
        r = self.rec
        handoff = getattr(self, 'follow_path_handoff', None)
        if handoff is not None and handoff.pending and not self.finished:
            self._send_recovery()
            return
        if not self.finished and (getattr(self, '_unlocated_bump', None) is not None or
                (getattr(self, '_bumper_cancel_hold', False) and (self.goal or self.pending))):
            self._send_recovery()
            return
        self._bumper_cancel_hold = False
        if r is None:
            return
        if self.finished:
            self._send_recovery()
            self.rec = None
            return
        now = self.now()
        try:
            pose = self._pose()
        except TransformException:
            self._send_recovery()
            return
        escape = getattr(self, 'bumper_escape', None)
        if escape:
            escape.update(pose)
            interrupt = r.pop('contact_interrupt', None)
            if interrupt:
                if interrupt == 'contact' and r['phase'] == 'reverse' and r.get('why') == 'bump' and now - r['t0'] < 0.5:
                    self.event('bumper_contact_debounce', sec=round(now - r['t0'], 3))
                elif (interrupt == 'contact' and r.get('quick') and r['phase'] == 'open_sector'
                        and r.get('quick_n', 0) < 3 and self._begin_bump_quick(r, pose, now)):
                    # Same or a new contact while turning away / driving off: re-aim away from all contacts.
                    pass
                else:
                    if interrupt == 'path' and r.get('target_source') == 'trail':
                        r['prefer_reposition'] = True
                    r.update(phase="retrace", phase_t=now, sent=False)
                    r.pop("nav_status", None)
                    self.event("bumper_retrace_handoff", reason=interrupt)
        # Turning in place to line the rear up with the trail is progress too
        # (run 4: the reverse phase gave up after 5 s while it was still turning).
        if math.dist(pose[:2], r["last_xy"]) > 0.03 or abs(math.remainder(pose[2] - r["last_yaw"], 2 * math.pi)) > 0.1:
            r["last_xy"], r["last_yaw"], r["last_move"] = pose[:2], pose[2], now
        v3 = bool(getattr(self, "recovery_escape_v3", False))
        v2 = bool(getattr(self, "recovery_escape_v2", False)) or v3
        if v2:
            if "last_trans_xy" not in r:
                r["last_trans_xy"], r["last_trans_t"] = pose[:2], now
            elif math.dist(pose[:2], r["last_trans_xy"]) > 0.04:
                r["last_trans_xy"], r["last_trans_t"] = pose[:2], now
        if r["phase"] == "reverse":
            if r.get("sweep_veto"):
                self._send_recovery()
                r["phase"], r["phase_t"] = "retrace", now
                self.event("recovery_swept_handoff", why=r["why"], radial=self.guard_radial)
                return
            wps = r["wps"]
            while r["i"] < len(wps) and math.dist(pose[:2], wps[r["i"]]) < 0.08:
                r["i"] += 1
            moved = math.dist(pose[:2], r["start"])
            roomy = self.guard_radial is not None and self.guard_radial >= 0.30
            tight = self.guard_radial is not None and self.guard_radial < 0.30
            tight_cap = tight and moved >= 0.35
            backup_limited = ((now - getattr(self, "_backup_limited_at", -math.inf)) <= 1.0
                              and (now - r["last_move"]) > 0.4)
            rev_timeout = float(getattr(self, "recovery_reverse_timeout_s", 30.0)) if v2 else 30.0
            if v3:
                aligning_active = (
                    r.get("reverse_cmd_v", 0.0) == 0.0
                    and abs(r.get("reverse_cmd_w", 0.0)) > 0.05
                    and (now - r["last_move"]) <= 1.5
                    and (now - r["phase_t"]) <= 9.0
                )
                if aligning_active:
                    r["last_trans_t"] = now
                first_trans_t = r.get("first_trans_cmd_t")
                rev_timed_out = ((now - first_trans_t > rev_timeout) if first_trans_t is not None else False) or (
                    now - r["phase_t"] > max(rev_timeout, 18.0))
            else:
                rev_timed_out = (now - r["phase_t"]) > rev_timeout
            stall_limit = 2.5 if (r["why"] == "start_blocked" and moved < 0.05) else 4.5
            trans_stalled = v2 and (now - r.get("last_trans_t", r["phase_t"]) > stall_limit)
            if v2 and r["why"] == "start_blocked":
                sb_min = float(getattr(self, "recovery_start_blocked_min_m", 0.55))
                start_rad = r.get("start_radial")
                cleared_gap = (self.guard_radial is not None
                               and self.guard_radial >= max(0.45, (start_rad if isinstance(start_rad, (int, float)) else 0.30) + 0.12))
                roomy_done = roomy and (moved >= sb_min or (moved >= 0.30 and cleared_gap))
            else:
                roomy_done = moved >= 0.30 and roomy
            done = (r["i"] >= len(wps) or rev_timed_out or now - r["last_move"] > 2.5
                    or trans_stalled or backup_limited or roomy_done
                    or moved >= getattr(self, "reverse_max", 1.2) or tight_cap)
            if not done:
                if v2:
                    vmax = float(getattr(self, "recovery_reverse_speed", 0.06))
                    waypoint = wps[r["i"]]
                    v, w = (-vmax, 0.0) if tight else reverse_command(pose, waypoint, v_max=vmax, w_max=0.45, align=0.60)
                else:
                    vmax = 0.08 if self.fast_escape and roomy else 0.06
                    waypoint = wps[r["i"]]
                    v, w = (-0.06, 0.0) if tight else reverse_command(pose, waypoint, v_max=vmax)
                if v3:
                    r["reverse_cmd_v"], r["reverse_cmd_w"] = float(v), float(w)
                    if v < 0 and "first_trans_cmd_t" not in r:
                        r["first_trans_cmd_t"] = now
                if v < 0:
                    guard_rear = getattr(self, "guard_rear", None)
                    guard_fresh = (time.monotonic() - getattr(self, "_guard_at", -math.inf)) <= 1.5
                    if (guard_fresh and isinstance(guard_rear, (int, float))
                            and math.isfinite(guard_rear) and guard_rear < 0.27):
                        self._send_recovery()
                        if escape and escape.hits and moved < 0.15:
                            r["prefer_reposition"] = True
                        front_val = getattr(self, "guard_front", None)
                        can_nudge = (
                            not r.get("nudged_forward")
                            and guard_fresh
                            and isinstance(front_val, (int, float))
                            and math.isfinite(front_val)
                            and front_val >= 0.35
                        )
                        if can_nudge:
                            r["phase"], r["phase_t"] = "nudge_forward", now
                            r["nudge_start"] = pose[:2]
                            r["nudged_forward"] = True
                            self.event("recovery_rear_blocked", why=r["why"], rear=guard_rear,
                                       radial=self.guard_radial, front=front_val,
                                       moved_m=round(moved, 2), action="nudge_forward")
                        else:
                            r["phase"], r["phase_t"] = "retrace", now
                            self.event("recovery_rear_blocked", why=r["why"], rear=guard_rear,
                                       radial=self.guard_radial, moved_m=round(moved, 2),
                                       action="retrace")
                        return
                if escape and escape.hits:
                    rear = (pose[0] - .10 * math.cos(pose[2]), pose[1] - .10 * math.sin(pose[2]))
                    if escape.crosses(pose[:2], waypoint) or (v < 0 and escape.crosses(pose[:2], rear)):
                        self._send_recovery()
                        r["phase"], r["phase_t"] = "retrace", now
                        self.event("bumper_retrace_handoff", reason="towards_contact")
                        return
                self._send_recovery(v, w)
                return
            self._send_recovery()
            r["reverse_moved"] = moved
            if v2 and moved >= 0.15 and hasattr(self.trail, "prune_back"):
                self.trail.prune_back(max(1, r["i"]))
            self.event("recovery_reversed", moved_m=round(moved, 2), reached=r["i"], of=len(wps),
                       sec=round(now - r["phase_t"], 1), radial=self.guard_radial,
                       backup_limit=backup_limited)
            if (r["why"] == "bump" and roomy and moved >= 0.15
                    and (escape is None or escape.backed_clear())):
                # Hit an invisible wall in open space: backing off is enough (the wall is now a
                # virtual obstacle). Retracing 1.5 m is for dead ends.
                self._end_recovery("backed_off", pose, now)
                return
            if backup_limited and escape and escape.hits and moved < 0.15:
                r["prefer_reposition"] = True
            r["phase"], r["phase_t"] = "retrace", now
            return
        if r["phase"] == "open_sector":
            sub = r.get("open_sub", "turn")
            guard_fresh = (time.monotonic() - getattr(self, "_guard_at", -math.inf)) <= 1.5
            bumped = bool(escape and self._bumper_pressed(now))
            # Bump quick escape: an in-place turn of the round base cannot press further into the contact,
            # so the still-pressed bumper of the contact being left does not end the turn.
            if bumped and not (r.get("quick") and sub == "turn"):
                self._send_recovery()
                self._end_recovery("open_sector_bumped", pose, now)
                return
            if sub == "turn":
                err = math.remainder(r["escape_yaw"] - pose[2], 2.0 * math.pi)
                if self.guard_radial is not None and self.guard_radial < self._escape_min_radial(0.25):
                    self._send_recovery()
                    self._end_recovery("open_sector_tight", pose, now)
                    return
                if v3:
                    turn_tol = 0.14
                    turn_budget = min(12.0, max(5.0, float(r.get("open_init_err", 1.5)) / 0.25 + 2.5))
                    turn_stalled = (now - r["phase_t"]) >= 2.0 and (now - r["last_move"]) > 2.5
                    if abs(err) <= turn_tol:
                        self._send_recovery()
                        r["open_sub"] = "drive"
                        r["drive_start"] = pose[:2]
                        r["drive_start_radial"] = self.guard_radial
                        r["drive_t"] = now
                        return
                    if (now - r["phase_t"]) >= turn_budget or turn_stalled:
                        self._send_recovery()
                        # Strictly require <= 0.14 rad alignment before driving; never drive on timeout!
                        self.event("recovery_open_sector", moved_m=0.0,
                                   sec=round(now - r["phase_t"], 1), radial=self.guard_radial,
                                   front=getattr(self, "guard_front", None),
                                   clear_m=round(r.get("escape_clear_m", 0.0), 2),
                                   reason="turn_stalled" if turn_stalled else "turn_timeout",
                                   err_rad=round(abs(err), 2))
                        self._finish_open_sector_fail(r, pose, now, "open_sector_blocked")
                        return
                elif abs(err) <= 0.16 or (now - r["phase_t"]) >= 4.5:
                    self._send_recovery()
                    r["open_sub"] = "drive"
                    r["drive_start"] = pose[:2]
                    r["drive_start_radial"] = self.guard_radial
                    r["drive_t"] = now
                    return
                w = max(-0.45, min(0.45, 1.5 * err))
                self._send_recovery(0.0, w)
                return
            moved_d = math.dist(pose[:2], r["drive_start"])
            front_val = getattr(self, "guard_front", None)
            front_ok = (guard_fresh and isinstance(front_val, (int, float))
                        and math.isfinite(front_val) and front_val >= 0.38)
            start_rad = r.get("drive_start_radial")
            radial_ok = (self.guard_radial is None or self.guard_radial >= 0.28
                         or (isinstance(start_rad, (int, float)) and self.guard_radial >= 0.245
                             and self.guard_radial >= start_rad - 0.015))
            raised_ok = True
            if self._collision is not None and front_ok and radial_ok:
                pts = self._collision.snapshot(now, pose[:2], 0.0)
                if len(pts):
                    dx = pts[:, 0] - pose[0]
                    dy = pts[:, 1] - pose[1]
                    ca, sa = math.cos(pose[2]), math.sin(pose[2])
                    fwd = dx * ca + dy * sa
                    lat = -dx * sa + dy * ca
                    l_w = self._raised_corridor_half_width() if v3 else 0.27
                    if bool(np.any((fwd > 0.08) & (fwd < 0.45) & (np.abs(lat) < l_w))):
                        raised_ok = False
            drive_goal = (0.50 if (r["why"] == "start_blocked" or r.get("escalated")) else 0.35) if v3 else 0.35
            drive_timeout = (7.5 if drive_goal > 0.40 else 5.0) if v3 else 5.0
            drive_v = 0.08
            if r.get("quick"):
                drive_goal = float(getattr(self, "bump_quick_drive_m", 0.35))
                drive_v = float(getattr(self, "bump_quick_speed", 0.12))
                drive_timeout = drive_goal / drive_v + 2.0
            if moved_d >= drive_goal or not (front_ok and radial_ok and raised_ok) or (now - r["drive_t"]) >= drive_timeout:
                self._send_recovery()
                self.event("recovery_open_sector", moved_m=round(moved_d, 2),
                           sec=round(now - r["phase_t"], 1), radial=self.guard_radial,
                           front=front_val, clear_m=round(r.get("escape_clear_m", 0.0), 2))
                if moved_d >= 0.12:
                    self._end_recovery("open_sector_escaped", pose, now)
                else:
                    self._finish_open_sector_fail(r, pose, now, "open_sector_blocked")
                return
            self._send_recovery(drive_v, 0.0)
            return
        if r["phase"] == "escalated_reverse":
            moved_rev = math.dist(pose[:2], r["esc_rev_start"])
            guard_fresh = (time.monotonic() - getattr(self, "_guard_at", -math.inf)) <= 1.5
            guard_rear = getattr(self, "guard_rear", None)
            rear_ok = (guard_fresh and isinstance(guard_rear, (int, float))
                       and math.isfinite(guard_rear) and guard_rear >= 0.28)
            start_rad = r.get("esc_rev_start_radial")
            radial_ok = (self.guard_radial is None or self.guard_radial >= 0.28
                         or (isinstance(start_rad, (int, float)) and self.guard_radial >= 0.245
                             and self.guard_radial >= start_rad - 0.015))
            bumped = bool(escape and self._bumper_pressed(now))
            raised_ok = True
            if self._collision is not None and rear_ok and radial_ok:
                pts = self._collision.snapshot(now, pose[:2], 0.0)
                if len(pts):
                    dx = pts[:, 0] - pose[0]
                    dy = pts[:, 1] - pose[1]
                    ca, sa = math.cos(pose[2]), math.sin(pose[2])
                    fwd = dx * ca + dy * sa
                    lat = -dx * sa + dy * ca
                    l_w = self._raised_corridor_half_width()
                    if bool(np.any((fwd < -0.08) & (fwd > -0.45) & (np.abs(lat) < l_w))):
                        raised_ok = False
            stalled_rev = (now - r["phase_t"]) >= 2.5 and moved_rev < 0.03
            if (moved_rev >= 0.45 or not (rear_ok and radial_ok and raised_ok)
                    or bumped or stalled_rev or (now - r["phase_t"]) >= 8.5):
                self._send_recovery()
                self.event("recovery_escalated_reverse", moved_m=round(moved_rev, 2),
                           sec=round(now - r["phase_t"], 1), radial=self.guard_radial,
                           rear=guard_rear)
                self._end_recovery("escalated_reversed" if moved_rev >= 0.12 else "escalated_reverse_blocked", pose, now)
                return
            vmax = min(0.06, float(getattr(self, "recovery_reverse_speed", 0.06)))
            self._send_recovery(-vmax, 0.0)
            return
        if r["phase"] == "nudge_forward":
            nudge_moved = math.dist(pose[:2], r["nudge_start"])
            front_val = getattr(self, "guard_front", None)
            guard_fresh = (time.monotonic() - getattr(self, "_guard_at", -math.inf)) <= 1.5
            front_ok = (guard_fresh and isinstance(front_val, (int, float))
                        and math.isfinite(front_val) and front_val >= 0.30)
            roomy_now = self.guard_radial is not None and self.guard_radial >= 0.33
            bumped = bool(escape and self._bumper_pressed(now))
            done_nudge = (nudge_moved >= 0.22 or roomy_now or not front_ok
                          or (now - r["phase_t"]) >= 4.5 or bumped)
            if not done_nudge:
                self._send_recovery(0.06, 0.0)
                return
            self._send_recovery()
            self.event("recovery_forward_nudge", moved_m=round(nudge_moved, 2),
                       sec=round(now - r["phase_t"], 1), radial=self.guard_radial,
                       front=front_val)
            r["phase"], r["phase_t"] = "retrace", now
            return
        # phase "retrace": Nav2 forward to a breadcrumb further back
        if not r["sent"]:
            if self.goal or self.pending:          # old goal still cancelling
                if now - r["phase_t"] > 6.0:
                    self._end_recovery("old_goal_not_cancelled", pose, now)
                return
            if v3 and r.get("escalated") and r.get("reverse_moved", 0.0) < 0.15 and not r.get("open_sector_tried"):
                r["open_sector_tried"] = True
                if self._begin_open_sector(r, pose, now):
                    self.event("recovery_escalate_open_sector", why=r["why"],
                               spot_fails=r.get("spot_fail_count", 0),
                               escape_yaw=round(r["escape_yaw"], 2), clear_m=round(r["escape_clear_m"], 2))
                    return
                if not r.get("escalated_rev_tried") and self._start_escalated_reverse(r, pose, now):
                    self.event("recovery_escalate_reverse", why=r["why"],
                               spot_fails=r.get("spot_fail_count", 0), rear=getattr(self, "guard_rear", None),
                               radial=self.guard_radial)
                    return
            use_trail = not r.get("prefer_reposition", False)
            back = self.trail.back(pose[:2], self.retrace_distance) if use_trail else []
            if escape and escape.hits and back:
                back = [p for p, ok in zip(back, escape.allowed(back)) if ok]
            if escape and self._bumper_pressed(now):
                self._send_recovery()
                return
            if back and math.dist(pose[:2], back[-1]) >= .5:
                target = back[-1]
                r["target_source"] = "trail"
            elif ((escape and escape.hits) or (v2 and not r.get("reposition_tried"))) and self.map_msg is not None and self.reposition_turn_radius > 0:
                r["reposition_tried"] = True
                lo_r = 0.35 if v2 and not (escape and escape.hits) else 0.45
                hi_r = 1.5 if v2 and not (escape and escape.hits) else 1.2
                spot = self._reposition_spot(np.asarray(pose[:2]), *self.grid_info(), lo=lo_r, hi=hi_r)
                if spot is None:
                    if v2 and not r.get("open_sector_tried"):
                        r["open_sector_tried"] = True
                        if self._begin_open_sector(r, pose, now):
                            return
                    if v3 and not r.get("escalated_rev_tried") and self._start_escalated_reverse(r, pose, now):
                        return
                    self._end_recovery("no_clear_departure", pose, now)
                    return
                target, clearance = spot
                r["target_source"] = "reposition"
                self.event("bumper_escape_waypoint" if (escape and escape.hits) else "recovery_reposition_waypoint",
                           xy=list(map(float, target)), clearance_m=round(clearance, 2))
            elif v2 and not r.get("open_sector_tried"):
                r["open_sector_tried"] = True
                if self._begin_open_sector(r, pose, now):
                    return
                if v3 and not r.get("escalated_rev_tried") and self._start_escalated_reverse(r, pose, now):
                    return
                self._end_recovery("no_trail_to_retrace", pose, now)
                return
            else:
                self._end_recovery("no_trail_to_retrace", pose, now)
                return
            r["target"] = (float(target[0]), float(target[1]))
            pos_only = bool((escape and escape.hits) or getattr(self, "recovery_position_only_retrace", False))
            self.navigate(target, math.atan2(target[1] - r["start"][1], target[0] - r["start"][0]), "recovery",
                          position_only=pos_only)
            r["sent"] = True
            return
        if self.goal or self.pending:
            if now - self.action_start > self.action_timeout:
                self.cancel()
            return
        if r.get("nav_status") != 4 and escape and escape.hits and r.get("target") is not None:
            escape.rejected_goals.add(r["target"])
            self.event("bumper_escape_waypoint_rejected", xy=list(r["target"]), nav_status=r.get("nav_status"))
            if (r.get("target_source") == "trail" and not r.get("prefer_reposition")
                    and self.map_msg is not None and self.reposition_turn_radius > 0):
                if math.dist(pose[:2], r["start"]) < 0.10 and (getattr(self, "bumps", None) or getattr(self, "bump_walls", None)):
                    self._trim_virtual_near_robot(pose)
                r["prefer_reposition"] = True
                r["sent"] = False
                r["phase_t"] = now
                r.pop("nav_status", None)
                self.event("bumper_retrace_handoff", reason="trail_aborted_reposition")
                return
        if v2 and r.get("nav_status") != 4:
            if (r.get("target_source") == "trail" and not r.get("prefer_reposition")
                    and self.map_msg is not None and self.reposition_turn_radius > 0):
                r["prefer_reposition"] = True
                r["sent"] = False
                r["phase_t"] = now
                r.pop("nav_status", None)
                self.event("recovery_retrace_handoff", reason="trail_aborted_reposition")
                return
            if not r.get("open_sector_tried"):
                r["open_sector_tried"] = True
                if self._begin_open_sector(r, pose, now):
                    return
            if v3 and not r.get("escalated_rev_tried") and self._start_escalated_reverse(r, pose, now):
                return
        self._end_recovery("retraced" if r.get("nav_status") == 4 else f"nav_status_{r.get('nav_status')}", pose, now)

    def _end_recovery(self, outcome, pose, now):
        r, self.rec = self.rec, None
        self._send_recovery()
        self.stuck.reset(pose[:2], now)
        self.last_nav = now
        self._reset_idle_evidence()
        self.observe_until = now + 0.5
        moved_total = math.dist(pose[:2], r["start"])
        if getattr(self, "recovery_escape_v3", False):
            spots = getattr(self, "_recovery_fail_spots", None)
            if spots is None:
                spots = self._recovery_fail_spots = deque(maxlen=8)
            if moved_total < 0.10 and outcome != "time_limit":
                tried = []
                for yv in list(r.get("failed_yaws", ())) + ([r.get("escape_yaw")] if r.get("escape_yaw") is not None else []):
                    fy = float(yv)
                    if not any(abs(math.remainder(fy - old, 2.0 * math.pi)) < 0.05 for old in tried):
                        tried.append(fy)
                spots.append((float(pose[0]), float(pose[1]), float(now), tuple(tried) if tried else None, str(outcome)))
            elif moved_total >= 0.25 and spots:
                sx, sy = r["start"]
                kept = [s for s in spots if math.hypot(s[0] - sx, s[1] - sy) > 0.80]
                spots.clear()
                spots.extend(kept)
        self.event("recovery_end", outcome=outcome, moved_m=round(moved_total, 2),
                   sec=round(now - r["t0"], 1), radial=self.guard_radial,
                   **({"quick": True} if r.get("quick") else {}))

    def finish(self, reason):
        if getattr(self, "run_meta_diagnostics_enabled", False) is True:
            from autopilot_package import run_policy
            reason = run_policy.terminal_reason(self, reason)
            if getattr(self, "_terminal_stopping", False):
                return
            # An already finished session loaded for teardown has no in-process
            # submission to resume. A live attempt explicitly sets this to False.
            if getattr(self, "_submission_done", self.finished):
                if (getattr(self, "_lease_warning_released", False)
                        and getattr(self, "_lease_warning_pending", None) is not None):
                    run_policy.flush_lease_warning(self)
                return
            if self.finished:
                # Retry only the base submission. Keep the original trail and
                # pre-save timestamps and do not emit demo_metrics again.
                reason = getattr(self, "_submission_reason", reason)
                super().finish(reason)
                run_policy.flush_lease_warning(self)
                if getattr(self, "_auto_stop_delay", 0) and reason in ("all_targets_found", "timeout", "aborted", "clock_stalled"):
                    self._arm_auto_stop(reason)
                return
            run_policy.stop_once(self)
        if getattr(self, "_auto_stop_delay", 0):
            # With diagnostics off, a logging failure before the base finish is retryable.
            if self.finished:
                return
            self._auto_stop_failure = None
            self._auto_stop_before = self._auto_stop_result_stamps()
        self._nflb_arrival_pending = None
        self._nflb_precomp = None
        if callable(getattr(self, "_cancel_nflb_dwell_timer", None)):
            self._cancel_nflb_dwell_timer()
        if callable(getattr(self, "_stop_nflb_direct_turn", None)):
            self._stop_nflb_direct_turn(aborted=True)
        if getattr(self, 'transit', None) is not None:
            self.transit.finish(self, self.now(), 'mission_end')
        if getattr(self, 'weak_holder', None) is not None:
            self.weak_holder.finish(self.now(), 'mission_end')
        if getattr(self, 'marker_hints', None) is not None:
            self.marker_hints.finish(self.now(), 'mission_end')
        if not self.finished:
            if self.perimeter is not None:
                self._start_perimeter()
                self._end_perimeter(self.now(), reason)
            if self.batch is not None:
                self.batch.stop(self,"aborted",reason)
            self._end_furniture_dwell(reason)
            if getattr(self, "end_census", None):
                self.end_census.finish(self.furniture_ends.records if self.furniture_ends else [])
            try:
                (self.out / "trail.json").write_text(json.dumps([list(p) for p in self.trail.points]))
            except OSError:
                if getattr(self, "_auto_stop_delay", 0):
                    self._auto_stop_failure = "trail.json write failed"
            self.event("demo_metrics", depth_frames_skipped_blur=self.depth_skipped_blur,
                       depth_frames_skipped_stale=getattr(self, "depth_skipped_stale", 0),
                       local_views=sum(1 for e in self.events if e.get("event") == "local_view"),
                       blocked_zones=len(self.blocked.zones), skipped_candidates=self.blocked.skipped,
                       scan_angular=self.scan_w, blur_angular=self.blur_w, camera_seen_range=self.seen_range, seen_min_edge_px=self.seen_edge,
                       scan_goal_clearance=self.scan_clearance, virtual_goal_clearance=self.virtual_clearance,
                       view_rules=self.view_rules, seen_min_distance_m=round(self.seen_min_distance(), 2),
                       novel_min_distance_m=round(self._novel_min_distance(), 2),
                       virtual_trims=getattr(self, "virtual_trims", 0), seen_face_bins=self.face_bins,
                       goals_lost=self.goals_lost, goals_rejected=self.goals_rejected,
                       late_goals_cancelled=self.late_cancelled, nav2_outages=self.nav_outages,
                       nav2_down_s=round(self.nav_down_total, 1),
                       seen_face_cells=len(self.seen_face),
                       goal_prefilter=self.goal_prefilter, view_strike_limit=self.strike_limit,
                       view_exhausted_cells=len(self.view_exhausted),
                       scan_half_fov_deg=round(math.degrees(self.scan_half_fov()), 1),
                       scan_abort_snapshots=self.abort_snapshots,
                       scan_repositions=self.scan_repositions,
                       clearance_relaxed=self.clearance_relaxed,
                       room_locked=self.room_reg is not None, room_rejected_candidates=self.room_rejected,
                       room_scope=self.room_scope if self.room is not None else None,
                       recoveries=self.recoveries, bump_recoveries=self.bump_recoveries,
                       start_blocked_recoveries=self.unblocks, no_progress_cancels=self.no_progress,
                       idle_escapes=self.idle_escapes,
                       raised_cells=len(self.raised.cells) if self.raised is not None else None,
                       raised_skipped_views=self.raised_skipped_views,
                       too_high_skipped=sorted(int(m) for m in self.too_high_skip),
                       track_reseed=self.track_reseed, track_reseeds=self.track_reseeds,
                       nflb_enabled=getattr(self, "nflb_enabled", False),
                       nflb_dispatched=int(getattr(self, "_nflb_dispatched", 0)),
                       nflb_replans=(self._nflb.replan_count if getattr(self, "_nflb", None) is not None else 0),
                       nflb_seen_bins=(len(self._nflb.seen_face_bins) if getattr(self, "_nflb", None) is not None else 0),
                       bump_walls=self.bump_walls.as_list() if self.bump_walls else [])
        if getattr(self, "hang_after", 0) > 0:
            faulthandler.cancel_dump_traceback_later()
        try:
            super().finish(reason)
        finally:
            # v11a.13 F1r: audit records are written only after the base stop / zero / cancel, and a failed
            # write can never block shutdown (`_finish_nflb_f1_audit` never raises).
            self._finish_nflb_f1_audit()
            if getattr(self, "_k3", None):
                self._k3.finish(self.out)
        if getattr(self, "run_meta_diagnostics_enabled", False) is True:
            # Only after the base cancel, stop, zero velocity and terminal submission.
            from autopilot_package import run_policy
            run_policy.flush_lease_warning(self)
        if getattr(self, "_auto_stop_delay", 0) and reason in ("all_targets_found", "timeout", "aborted", "clock_stalled"):
            self._arm_auto_stop(reason)

    def _auto_stop_result_stamps(self):
        names = ["mission.json", "markers.csv", "markers.json", "planner_metrics.json", "visibility_memory.npz",
                 "trail.json"]
        if self.map_msg is not None:
            names.extend(("map.yaml", "map.pgm", "map_with_markers.png"))
        stamps = {}
        for name in names:
            try:
                st = (self.out / name).stat()
                stamps[name] = (st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
            except FileNotFoundError:
                stamps[name] = None
            except OSError as exc:
                self._auto_stop_failure = f"{name}: {exc}"
        return stamps

    def _arm_auto_stop(self, reason):
        for name, stamp in self._auto_stop_result_stamps().items():
            if not stamp or not stamp[1] or stamp == self._auto_stop_before.get(name):
                self._auto_stop_failure = f"{name} was not saved"
        try:
            mission = json.loads((self.out / "mission.json").read_text())
            if not isinstance(mission, dict) or mission.get("state") != "finished" or mission.get("reason") != reason:
                self._auto_stop_failure = "mission.json does not report this finish"
            if self.map_msg is not None:
                for name in ("map.pgm", "map_with_markers.png"):
                    if cv2.imread(str(self.out / name), cv2.IMREAD_UNCHANGED) is None:
                        self._auto_stop_failure = f"{name} is unreadable"
        except (OSError, ValueError, cv2.error) as exc:
            self._auto_stop_failure = str(exc)
        if getattr(self, "_nflb_f1_dropped_t", None):
            self._auto_stop_failure = "audit records were dropped"
        if getattr(self, "run_meta_diagnostics_enabled", False) is True:
            # results_saved may neither follow nor stand in for a log line the storage still refuses.
            from autopilot_package import run_policy
            if not run_policy.settle_lease_warning(self):
                self._auto_stop_failure = "events.jsonl still has pending records"
            self._results_saved_verified = False
        if getattr(self, "_auto_stop_failure", None):
            self.get_logger().error(f"Auto-stop withheld: {self._auto_stop_failure}")
            return
        try:
            self.event("results_saved", reason=reason, run_id=self.out.name, grace_sec=self._auto_stop_delay)
        except OSError as exc:
            self.get_logger().error(f"Auto-stop withheld: results_saved write failed: {exc}")
            return
        if (getattr(self, "run_meta_diagnostics_enabled", False) is True
                and not getattr(self, "_results_saved_verified", False)):
            self.get_logger().error("Auto-stop withheld: results_saved not verified")
            return
        self._auto_stop_timer = self.create_timer(
            self._auto_stop_delay, self._complete_auto_stop, clock=Clock(clock_type=ClockType.STEADY_TIME))

    def _complete_auto_stop(self):
        if self._auto_stop_done.done():
            return
        self._auto_stop_timer.cancel()
        if self._auto_stop_marker is not None:
            try:
                self._auto_stop_marker.touch(exist_ok=False)
            except OSError as exc:
                self.get_logger().error(f"Cannot mark auxiliary shutdown: {exc}")
        if os.environ.get("FIELD_OWN_DASH_PID"):
            try:
                from run_guard import close_auto_dashboard
                close_auto_dashboard(self.out)
            except Exception as exc:  # noqa: BLE001 - UI cleanup must not block stack shutdown
                self.get_logger().warning(f"Dashboard left in place: {type(exc).__name__}")
        self._auto_stop_done.set_result(True)

    def destroy_node(self):
        if getattr(self, "_k3", None):
            # main() skips finish() when the ROS context has already shut down.
            self._k3.finish(self.out)
        faulthandler.cancel_dump_traceback_later()
        hang_file = getattr(self, "_hang_file", None)
        if hang_file is not None:
            self._hang_file = None
            try:
                hang_file.close()
            except OSError:
                pass
        step_timer = getattr(self, "step_timer", None)
        if step_timer is not None:
            self.step_timer = None
            try:
                step_timer.cancel()
                self.destroy_timer(step_timer)
            except Exception:
                pass
        tiers = getattr(self, "tiers", None)
        if tiers is not None and getattr(tiers, "probe", None) is not None:
            try:
                tiers.probe.close()
            except Exception:
                pass
            tiers.probe = None
        if getattr(self, "run_meta_diagnostics_enabled", False) is True:
            # Last check for publication during teardown, including skipped finish().
            from autopilot_package import run_policy
            run_policy.flush_lease_warning(self)
        return super().destroy_node()

    # --- speed-aware timeouts -----------------------------------------------
    # --- goal request bookkeeping: lost responses, Nav2 outages -----------------------------------
    def _wrap_send(self, client):
        send_before = client.send_goal_async

        def send_goal_async(goal, *args, **kwargs):
            self._reset_idle_evidence()
            if getattr(self, "_arrival_relook", None):
                self._arrival_relook.check_send(self, client, goal)
            if getattr(self, "toohigh_near_only", False) and client is self.nav:
                dispatch = getattr(self, "_l1_dispatch", None)
                # The parent already set pending and read action_start. Unwind
                # before it can register a callback for a nonexistent request.
                if dispatch is not None and not self._l1_live(dispatch["eta"]):
                    dispatch["expired"] = TimeoutError("L1 pull deadline")
                    raise dispatch["expired"]
            if getattr(self, "_region_guard", None) and client is self.nav and self._region_guard.dispatching:
                self._region_guard.require_current(self, goal)
            if getattr(self, "_k3", None) and client is self.nav and self.action_kind == "approach":
                # K3 follows this request itself. The parent keeps every ID it reads later.
                try:
                    fut = send_before(goal, *args, **kwargs)
                except Exception:
                    self._k3.approach_unsent(self)
                    raise
                self._k3.approach_sent(self, fut)
            else:
                fut = send_before(goal, *args, **kwargs)
            if getattr(self, "_region_guard", None) and client is self.nav and self._region_guard.dispatching:
                self._region_guard.sent = True
            if getattr(self, "toohigh_near_only", False) and client is self.nav and dispatch is not None:
                dispatch["sent"] = True  # a subsequent callback error cannot undo a real request
            self._req_future, self._req_wall, self._req_kind = fut, time.monotonic(), self.action_kind
            if getattr(self, "_arrival_relook", None):
                self._arrival_relook.sent(self, fut)
            if getattr(self, "_k3", None) and client is self.nav:
                # add_done_callback can run accepted() before navigate() returns.
                self._k3.bind(fut)
            if client is not None and client is getattr(self, "spin", None):
                gv = getattr(self, "_gv_active", None)
                if gv is not None and gv.get("phase") == "scan":
                    gv["scan_req_future"] = fut
                    gv["scan_handle"] = None
                    gv["scan_res_future"] = None
            if self.near_sector is not None:
                self.near_sector.request(self, client, goal)
            return fut

        client.send_goal_async = send_goal_async

    def _undo_visited(self):
        if self.goal_xy is not None and self.visited and np.allclose(np.asarray(self.visited[-1], float)[:2],
                                                                     self.goal_xy, atol=1e-6):
            self.visited.pop()

    def accepted(self, future):
        if (getattr(self, "run_meta_diagnostics_enabled", False) is True
                and getattr(self, "_terminal_reason", None) is not None):
            from autopilot_package import run_policy
            run_policy.late_request(self, future)
            return
        if future in self._abandoned:
            if getattr(self, "_k3", None):
                self._k3.resolve(future, False)
            self._abandoned.discard(future)
            if getattr(self, "_compact_lookback_nav_req", None) is not None and self._compact_lookback_nav_req.get("req_future") is future:
                self._fail_compact_lookback_request("head_on_view", "abandoned")
            if getattr(self, "_compact_lookback_turn_req", None) is not None and self._compact_lookback_turn_req.get("req_future") is future:
                self._fail_compact_lookback_request("turn_in_place", "abandoned")
            if getattr(self, "_nflb_nav_req", None) is not None and self._nflb_nav_req.get("req_future") is future:
                self._fail_nflb_request("abandoned")
            if getattr(self, "_frontier_streak_req", None) is not None and self._frontier_streak_req.get("req_future") is future:
                fs_ab = self._frontier_streak_req
                prev_gvc = fs_ab.get("prev_gv_consec")
                self._frontier_streak_req = None
                self._rollback_frontier_streak(prev_gv_consec=prev_gvc)
                self._record_rejected_frontier(fs_ab, "abandoned")
            if (getattr(self, "_gv_active", None) is not None
                    and self._gv_active.get("phase") == "nav"
                    and self._gv_active.get("req_future") is future):
                self._finish_gv_episode()
            elif (getattr(self, "_gv_active", None) is not None
                    and self._gv_active.get("phase") == "scan"
                    and self._gv_active.get("scan_req_future") is future):
                self._gv_active["scan_req_future"] = None
                self._gv_active["scan_handle"] = None
                self._gv_active["scan_res_future"] = None
                self._maybe_finish_gv_scan()
            try:
                handle = future.result()
            except Exception:  # noqa: BLE001 - a dropped request that failed needs nothing more
                return
            if handle is not None and handle.accepted:
                handle.cancel_goal_async()
                self.late_cancelled += 1
                self.event("late_goal_cancelled", kind=self._req_kind)
            return
        if future is self._req_future:
            self._req_future = None
        try:
            handle = future.result()
        except Exception:  # noqa: BLE001 - v13 accepted() reports it
            handle = None
        if getattr(self, "_k3", None):
            self._k3.resolve(future, handle is not None and handle.accepted)
        # Bind M2 nav/turn, frontier_streak, global_view nav/scan, and active goal strictly to their handle & result future!
        clb_matched = []
        for mode_k, attr_k in (("head_on_view", "_compact_lookback_nav_req"),
                               ("turn_in_place", "_compact_lookback_turn_req")):
            rec = getattr(self, attr_k, None)
            if rec is not None and rec.get("req_future") is future:
                clb_matched.append((mode_k, rec))
        fs_req = getattr(self, "_frontier_streak_req", None)
        fs_matched = fs_req is not None and fs_req.get("req_future") is future
        nflb_req = getattr(self, "_nflb_nav_req", None)
        nflb_matched = nflb_req is not None and nflb_req.get("req_future") is future
        gv_req = getattr(self, "_gv_active", None)
        gv_matched = (
            gv_req is not None
            and gv_req.get("phase") == "nav"
            and gv_req.get("req_future") is future
        )
        gv_scan_matched = (
            gv_req is not None
            and gv_req.get("phase") == "scan"
            and (
                gv_req.get("scan_req_future") is future
                or (gv_req.get("scan_req_future") is None and self.action_kind in ("scan", "arrival_face"))
            )
        )
        bind_recs = (
            [r for _, r in clb_matched]
            + ([fs_req] if fs_matched else [])
            + ([nflb_req] if nflb_matched else [])
            + ([gv_req] if gv_matched else [])
        )
        if handle is not None and handle.accepted:
            self._active_goal_handle = handle
            self._active_res_future = None
            seq_acc = getattr(self, "_goal_seq", None)
            pending_spin_cancelled = bool(
                getattr(self, "action_kind", None) == "scan"
                and (
                    getattr(self, "cancel_requested", False)
                    or self._spin_cancel_has("_cancelled_spin_req_futures", future)
                    or (seq_acc is not None and self._spin_cancel_has("_cancelled_spin_seqs", int(seq_acc), by_identity=False))
                )
            )
            self._spin_cancel_discard("_cancelled_spin_req_futures", future)
            if pending_spin_cancelled:
                self._spin_cancel_mark("_cancelled_spin_handles", handle)
            for r in bind_recs:
                r["handle"] = handle
            if gv_scan_matched:
                gv_req["scan_handle"] = handle
                gv_req["scan_res_future"] = None
            orig_get_result = getattr(handle, "get_result_async", None)
            if callable(orig_get_result):
                def _capture_bound_result_future(
                    _orig=orig_get_result,
                    _recs=bind_recs,
                    _h=handle,
                    _gv_scan=gv_req if gv_scan_matched else None,
                    _spin_cancelled=pending_spin_cancelled,
                ):
                    rf = _orig()
                    self._active_res_future = rf
                    if _spin_cancelled:
                        self._spin_cancel_mark("_cancelled_spin_futures", rf)
                    for r in _recs:
                        r["res_future"] = rf
                    if _gv_scan is not None:
                        _gv_scan["scan_res_future"] = rf
                    try:
                        _h.get_result_async = _orig
                    except (AttributeError, TypeError):
                        pass
                    return rf
                try:
                    handle.get_result_async = _capture_bound_result_future
                except (AttributeError, TypeError):
                    pass
        super().accepted(future)
        if handle is not None and handle.accepted and fs_matched:
            self._gv_guard_frontier_rejects = 0
        if handle is None or not handle.accepted:
            status_lbl = "request_error" if handle is None else "rejected"
            for mode_k, _ in clb_matched:
                self._fail_compact_lookback_request(mode_k, status_lbl)
            if nflb_matched:
                self._fail_nflb_request(status_lbl)
            if fs_matched:
                prev_gvc = fs_req.get("prev_gv_consec")
                self._frontier_streak_req = None
                self._rollback_frontier_streak(prev_gv_consec=prev_gvc)
                self._record_rejected_frontier(fs_req, status_lbl)
            if gv_matched:
                self._finish_gv_episode()
            if gv_scan_matched:
                gv_req["scan_req_future"] = None
                gv_req["scan_handle"] = None
                gv_req["scan_res_future"] = None
                self._maybe_finish_gv_scan()
            self.pulls.active = None
            self._surface_route_result(status_lbl)
        if self.perimeter_goal is not None and (handle is None or not handle.accepted):
            leg, self.perimeter_goal = self.perimeter_goal, None
            self.event("perimeter_result", lap=self.perimeter.lap, role=leg.role,
                       status="request_error" if handle is None else "rejected")
            self.observe_until = self.now() + 1.
        if self.perimeter_scan and (handle is None or not handle.accepted):
            self.perimeter_scan = False
            self.step_left = 0.
            self.need_scan = self.force_scan
        if self.furniture_goal is not None and (handle is None or not handle.accepted):
            if self.batch is not None:
                self.batch.failure(self,self.furniture_goal,"request_error" if handle is None else "rejected")
            self.event("furniture_end_result", end_id=self.furniture_goal.record.id,
                       status="request_error" if handle is None else "rejected")
            self.furniture_goal = None
        if handle is not None and not handle.accepted and not self.finished:
            self.goals_rejected += 1
            if self.action_kind in NAV_KINDS:
                self._undo_visited()
            self.step_left = 0.0
            self.observe_until = self.now() + 1.0

    def _check_goal_request(self):
        """Drop a goal request with no response after goal_response_timeout s."""
        fut = self._req_future
        if fut is None or fut.done() or not self.pending:
            return False
        # A lost request may still be accepted later. Keep the stop latched until
        # accepted() cancels it and a terminal result arrives, or the mission ends.
        if getattr(self, '_bumper_cancel_hold', False) and self.cancel_requested:
            return False
        waited = time.monotonic() - self._req_wall
        if waited < self.goal_response_timeout:
            return False
        self._abandoned.add(fut)
        if getattr(self, "_k3", None):
            self._k3.resolve(fut, False)
        self.pulls.active = None
        self._req_future = None
        self.pending, self.goal = False, None
        self.step_left = 0.0
        self.goals_lost += 1
        if self.action_kind in NAV_KINDS:
            self._undo_visited()
        self.observe_until = self.now() + 1.0
        if self.perimeter_goal is not None:
            leg, self.perimeter_goal = self.perimeter_goal, None
            self.event("perimeter_result", lap=self.perimeter.lap, role=leg.role, status="response_lost")
        if self.perimeter_scan:
            self.perimeter_scan = False
            self.need_scan = self.force_scan
        if self.furniture_goal is not None:
            if self.batch is not None:
                self.batch.failure(self,self.furniture_goal,"response_lost")
            self.event("furniture_end_result", end_id=self.furniture_goal.record.id, status="response_lost")
            self.furniture_goal = None
        self.event("goal_response_lost", kind=self._req_kind, waited_s=round(waited, 1))
        if getattr(self, "_compact_lookback_nav_req", None) is not None and self._compact_lookback_nav_req.get("req_future") is fut:
            self._fail_compact_lookback_request("head_on_view", "response_lost")
        if getattr(self, "_compact_lookback_turn_req", None) is not None and self._compact_lookback_turn_req.get("req_future") is fut:
            self._fail_compact_lookback_request("turn_in_place", "response_lost")
        if getattr(self, "_nflb_nav_req", None) is not None and self._nflb_nav_req.get("req_future") is fut:
            self._fail_nflb_request("response_lost")
        if self._req_kind == "approach":
            self._mark_close_approach_failed()
            self._approach_hypothesis = None
        if getattr(self, "_frontier_streak_req", None) is not None and self._frontier_streak_req.get("req_future") is fut:
            fs_lost = self._frontier_streak_req
            prev_gvc = fs_lost.get("prev_gv_consec")
            self._frontier_streak_req = None
            self._rollback_frontier_streak(prev_gv_consec=prev_gvc)
            self._record_rejected_frontier(fs_lost, "response_lost")
        if (getattr(self, "_gv_active", None) is not None
                and self._gv_active.get("phase") == "nav"
                and self._gv_active.get("req_future") is fut):
            self._finish_gv_episode()
        elif (getattr(self, "_gv_active", None) is not None
                and self._gv_active.get("phase") == "scan"
                and self._gv_active.get("scan_req_future") is fut):
            self._gv_active["scan_req_future"] = None
            self._gv_active["scan_handle"] = None
            self._gv_active["scan_res_future"] = None
            self._maybe_finish_gv_scan()
        self._surface_route_result("response_lost")
        return True

    def _nav_unavailable(self):
        """True (skip planning) while the NavigateToPose server is gone; logs outages."""
        if self.goal or self.pending:
            return False
        if self.nav.server_is_ready():
            if self.nav_down_since is not None:
                down = time.monotonic() - self.nav_down_since
                self.nav_down_total += down
                self.event("nav2_available", down_s=round(down, 1))
                self.nav_down_since = None
            return False
        if self.nav_down_since is None:
            self.nav_down_since = time.monotonic()
            self.nav_outages += 1
            self.event("nav2_unavailable", n=self.nav_outages)
        self._reset_idle_evidence()
        self.last_nav = self.now()            # an outage is not "nothing to do": no idle escape
        return True

    def _defer_blocked_scan(self):
        # A fresh local costmap can already show that Spin will collide.
        if getattr(self, 'visits', None) is None or not self._blocked_scan_at_current_pose():
            return False
        if getattr(self, "_arrival_relook", None):
            self._arrival_relook.discard()
        self.need_scan = False
        self.sweep_queue.clear()
        self.step_left = 0.0
        self.sweep_initial = False
        self._maybe_finish_gv_scan()
        self.event('scan_deferred', reason='pre_spin_turn_clearance', kind='scan')
        if self.scan_repositions < self.repos_max and not (self.goal or self.pending):
            self._scan_reposition()
        return True

    def _sector_turn(self, delta):
        if abs(delta) >= .07 and self._defer_blocked_scan():
            return
        if getattr(self, "_arrival_relook", None):
            delta = self._arrival_relook.first_sector(self, delta)
            if delta is None:
                return
        if abs(delta) < .07:
            self.need_scan = False
            if (bool(getattr(self, "nflb_settled_arrival_enabled", False))
                    and not getattr(self, "finished", False)
                    and getattr(self, "rec", None) is None
                    and getattr(self, "started", None) is not None
                    and (float(self.now()) - float(self.started)) < float(self.limit)):
                now_sc = float(self.now())
                prev_obs_sc = float(getattr(self, "observe_until", 0.0))
                hard_cap_sc = now_sc + 2.0
                self.observe_until = max(prev_obs_sc, hard_cap_sc)
                self._send_nflb_zero_brake()
                self._nflb_arrival_pending = dict(
                    kind="scan_heading",
                    pose=None,
                    arrived_at=now_sc,
                    prev_observe_until=prev_obs_sc,
                    hard_cap_until=hard_cap_sc,
                    dwell_epoch_t=now_sc,
                    headings_computed=True,
                    settled_at=now_sc,
                    still_start_t=None,
                    still_last_t=None,
                    still_window_s=0.0,
                    is_last_heading=(not bool(self.sweep_queue)),
                    small_angle=True,
                )
                tick_arr = getattr(self, "_tick_nflb_arrival_settle", None)
                if callable(tick_arr):
                    tick_arr(from_odom=False)
                return
            self.observe_until = self.now() + self.scan_dwell
            self._maybe_finish_gv_scan()
            return
        self._goal_seq = int(getattr(self, "_goal_seq", 0)) + 1
        self._active_goal_handle = None
        self._active_res_future = None
        goal = Spin.Goal()
        goal.target_yaw = float(delta)
        goal.time_allowance.sec = int(max(8, math.ceil(abs(delta)/max(.1,self.scan_w)*1.6+6)))
        if getattr(self, "_arrival_relook", None) and self._arrival_relook.turn:
            with self._arrival_relook.turn_state(self):
                super().send(self.spin, goal, 'scan')
            return
        super().send(self.spin, goal, 'scan')

    def send(self, client, goal, kind, timeout=45.0):
        if client is self.spin and kind == 'scan' and self._defer_blocked_scan():
            return
        if client is self.spin and kind == "scan" and self.perimeter_initial and self.started is not None:
            self._start_perimeter()
            self.perimeter_initial = False
            self.perimeter_scan = self.perimeter.active
            if self.perimeter_scan and self.scan_policy == "sector":
                try:
                    x, y, yaw = self._pose()
                except TransformException:
                    self.perimeter_initial = True
                    self.perimeter_scan = False
                    return
                self.sweep_initial = False
                half = min(self.scan_half_fov(), math.radians(28))
                rays = self._novel(self.grid_info(), (x, y))
                rays = rays[np.abs(sweep.wrap(rays - yaw)) <= math.pi / 2]
                headings = sweep.headings(rays, yaw, half)
                turn = float(np.clip(sweep.wrap(headings[0] - yaw), -math.pi / 2, math.pi / 2)) if headings else 0.
                heading = yaw + turn
                self.plan.update(scan_sectors=[[math.degrees(heading - half), math.degrees(heading + half)]],
                                 scan_skipped=False)
                self._publish_plan()
                self.scan_is_full = False
                super().event("scan", angle_rad=abs(turn), novel_rays=len(rays), perimeter_initial=True)
                self.perimeter_scan = abs(turn) >= .07
                self._sector_turn(turn)
                return
        was_initial = False
        if client is self.spin and kind == 'scan' and self.scan_policy == 'sector':
            if not self.sweep_initial:
                try:
                    x,y,h = self._pose()
                except TransformException:
                    return
                half = min(self.scan_half_fov(), math.radians(28))
                grid = self.grid_info()
                angles = self._novel(grid,(x,y))
                k = self._scan_sector_limit()
                if getattr(self, 'minimal_arc_scan_enabled', False):
                    from hub_sweep import minimal_arc_headings
                    sec_min = max(0, int(getattr(self, 'scan_secondary_min_rays', 0)))
                    hs = minimal_arc_headings(
                        angles, h, half, margin_rad=0.04, max_sectors=k, min_secondary_rays=sec_min,
                    )
                else:
                    hs = sweep.headings(angles,h,half)
                seq = None
                if self.near_sector is not None:
                    hs, seq = self.near_sector.choose(self, grid, (x,y), h, half, angles, hs, 'sector')
                self._arrival_scan_kind = None
                if getattr(self, "_arrival_relook", None) and not hs and self._arrival_relook.try_empty(self, half, seq):
                    return
                memory = getattr(self, 'visits', None)
                if memory is not None and hs:
                    requested = len(hs)
                    ttl = getattr(self, 'scan_visit_memory_ttl_s', 60.)
                    hs = (memory.fresh_headings((x, y), hs, half, self.now(), ttl=ttl)
                          if ttl != 60. else memory.fresh_headings((x, y), hs, half, self.now()))[:k]
                    if len(hs) < requested:
                        self.event('scan_limited', requested=requested, kept=len(hs), xy=[x, y])
                if getattr(self, 'scan_order_optimal', False) and len(hs) >= 2:
                    hs = sweep.order_headings(hs, h)
                self.scan_is_full = False
                if not hs:
                    self.need_scan = False
                    self.observed.append(np.array([x,y]))
                    self._maybe_finish_gv_scan()
                    self.event('scan_skipped', novel_rays=len(angles))
                    if seq is not None:
                        self.event('near_sector_action', seq=seq, action='skip')
                    return
                self._reset_idle_evidence()  # an available heading may settle without sending a Spin
                self.plan.update(scan_sectors=[[math.degrees(v-half),math.degrees(v+half)] for v in hs], scan_skipped=False)
                self._publish_plan()
                self.sweep_queue = [('scan',v) for v in hs[1:]]
                super().event('scan',angle_rad=sum(abs(sweep.wrap(v-u)) for u,v in zip([h]+hs,hs)), novel_rays=len(angles))
                delta = sweep.wrap(hs[0]-h)
                if seq is None:
                    self._sector_turn(delta)
                else:
                    self.near_sector.dispatch = seq
                    try:
                        self._sector_turn(delta)
                        if abs(delta) < .07:
                            self.event('near_sector_action', seq=seq, action='dwell', yaw=h, dwell_s=self.scan_dwell)
                    finally:
                        self.near_sector.dispatch = None
                return
            was_initial = True
            self.sweep_initial = False
        if client is self.spin and kind == 'scan':
            if (getattr(self, 'drive_by_mode', 'off') == 'pure'
                    and not was_initial and not self.force_scan
                    and abs(goal.target_yaw) > math.pi / 2 + 0.05):
                goal.target_yaw = math.copysign(math.pi / 2, goal.target_yaw)
            self.plan.update(scan_sectors=[[0., math.degrees(goal.target_yaw)]], scan_skipped=False)
            self._publish_plan()
        if client is self.spin and kind == "scan" and self.scan_mode == "stepped" \
                and abs(goal.target_yaw) > 1.2 * self.scan_step:
            self.step_sign = 1.0 if goal.target_yaw > 0 else -1.0
            self.step_left = abs(goal.target_yaw) - self.scan_step
            self._full_scan_closed_loop_begin(abs(goal.target_yaw))
            goal.target_yaw = float(self.step_sign * self.scan_step)
        if client is self.spin and kind not in ('transit_surface_glance', 'weak_visual_cue', 'frontier_arrival_component'):
            need = abs(goal.target_yaw) / max(self.scan_w, 0.1) * 1.6 + 6.0
            goal.time_allowance.sec = int(max(goal.time_allowance.sec, math.ceil(need)))
        elif client is self.nav:
            timeout *= max(1.0, ISAAC_PLANNING_SPEED / self.travel_speed)
            if self.surface_route is not None and self.surface_route.active is not None:
                view = self.surface_route.active
                available = self.limit - (self.now() - self.started)
                slack = float(getattr(self, "surface_route_timeout_slack_s", 6.0))
                scale = float(getattr(self, "surface_route_timeout_scale", 1.0))
                timeout = max(1., min(timeout, view.seconds * scale + slack, available))
            if self.furniture_goal is not None:
                available = self.limit - (self.now() - self.started) - max(DWELL_MIN, self.scan_dwell)
                timeout = max(1., min(timeout, self.furniture_goal.travel_sec + 6., available))
        alignment = getattr(self, 'optical_alignment', None)
        if alignment and client is self.nav and kind == 'structure_view' and self.started is not None:
            try:
                pose = self._pose()
            except TransformException:
                pose = None
            if pose:
                target = goal.pose.pose.position
                remaining = self.limit - (self.now() - self.started)
                extra = alignment.quote(kind,pose,(target.x,target.y),self.max_w,remaining)
                if extra is not None:
                    goal.behavior_tree = str(self.out/'optical_structure.xml')
                    alignment.charge(extra)
                    timeout = max(1., min(timeout+extra,remaining))
                    self.event('optical_alignment_goal', goal=[target.x,target.y], pose=list(pose),
                               speed_rad_s=.16, estimated_extra_s=extra, charged_s=alignment.reserved,
                               kind=kind, ordinal=alignment.legs, timeout_s=timeout)
        if getattr(self, "toohigh_near_only", False):
            dispatch = getattr(self, "_l1_dispatch", None)
            if dispatch is not None:
                if not self._l1_idle() or not self._l1_live(dispatch["eta"]):
                    return
                # Save only the state this send and the parent write before the
                # request. A goal or reservation acquired during planning stays intact.
                dispatch["previous"].update(
                    _goal_seq=getattr(self, "_goal_seq", 0), _active_goal_handle=getattr(self, "_active_goal_handle", None),
                    _active_res_future=getattr(self, "_active_res_future", None), pending=self.pending,
                    action_kind=self.action_kind, action_start=self.action_start, cancel_requested=self.cancel_requested,
                    action_timeout=self.action_timeout)
        self._goal_seq = int(getattr(self, "_goal_seq", 0)) + 1
        self._active_goal_handle = None
        self._active_res_future = None
        super().send(client, goal, kind, timeout)
        if getattr(self, "toohigh_near_only", False) and dispatch is not None:
            dispatch["sent"] = True


def main():
    from rclpy.executors import ExternalShutdownException

    rclpy.init()
    node = DemoAutopilot()
    try:
        if os.environ.get("TB4_MAC_REVIEW") == "1":
            from mac_preview import Preview
            node._mac_preview = Preview()
        if delay := float(os.environ.get("TB4_AUTO_STOP_AFTER_DONE_S") or 0):
            from uuid import UUID

            from rclpy.task import Future

            if not 1e-9 <= delay < 2**63 / 1e9:
                raise ValueError("TB4_AUTO_STOP_AFTER_DONE_S must fit a positive steady-clock timer")
            node._auto_stop_delay = delay
            token = os.environ.get("TB4_TEARDOWN_SESSION")
            node._auto_stop_marker = node.out / f".auto_stop_{UUID(token).hex}.done" if token else None
            node._auto_stop_done = Future()
            rclpy.spin_until_future_complete(node, node._auto_stop_done)
        else:
            rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        if rclpy.ok() and node.started is not None:
            node.finish("interrupted")
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
