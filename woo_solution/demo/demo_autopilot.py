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
from sensor_msgs.msg import PointCloud2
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
from local_views import (camera_view_goals, coverage_view_goals, frontier_goals_outside,  # noqa: E402
                         local_camera_views, marker_pull_goal)
from retrace import StuckMonitor, Trail, reverse_command  # noqa: E402
import sweep_planner as sweep
from tsp_planner import deduplicate_candidates, plan_tsp_order
from prior_room import PriorRoom  # noqa: E402
from room_end_filter import RoomEndFilter  # noqa: E402

NAV_KINDS = ("explore", "coverage", "structure_view")
ROBOT_OFFLINE_S = 2.0   # no /odom for this long: the robot is not reporting, so goals and failures mean nothing
EXEC_STALL_S = 0.5      # heartbeat gap that means this node's executor was busy, not that /odom stopped
EXEC_STALL_EVENT_S = 1.0  # stalls at least this long are written to events.jsonl
TRACK_GATE_M = 0.6      # Autopilot.observations drops a marker view this far from the track's median
RESEED_VIEWS = 5        # consecutive dropped views that restart an unconfirmed track ...
RESEED_SPREAD_M = 0.30  # ... when each lies within this distance of their median ...
RESEED_WINDOW_S = 10.0  # ... and the oldest is no older than this


def reseed_views(points, alt, xyz, stamp, views=RESEED_VIEWS, spread=RESEED_SPREAD_M, window=RESEED_WINDOW_S,
                 gate=TRACK_GATE_M):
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
        return False
    if alt and stamp <= alt[-1][0]:
        return False
    alt.append((stamp, xyz))
    if len(alt) < views or stamp - alt[0][0] > window:
        return False
    cluster = np.asarray([p for _, p in alt])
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

    return v13.reacquire_view(
        scene, res, origin, robot, target, normal, standoff, size,
        camera_k, height_px, previous, eligible, min(remaining - 1.7, 45.) * speed,
    ) is not None


def _direct_inspection_ready(node, mid, grid, res, origin, robot, now):
    """Return True when super().tick() can directly inspect or reacquire `mid` right now."""
    if (now < getattr(node, "observe_until", 0.0)
            or getattr(node, "goal", None) is not None
            or getattr(node, "pending", False)):
        return False
    track = node.tracks.get(mid)
    if track is None:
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
    if not (track.get("attempt_count", 0) < 3 or last_seen > last_attempt):
        return False
    try:
        p, normal, standoff, bearing = node.target_view(track)
        return node.approach(grid, res, origin, robot, p[:2], normal, standoff, bearing) is not None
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
        if legacy_corner or outline:
            radius = self.declare_parameter('corner_footprint_radius', 0.).value
            if outline:
                from outline_inspection import OutlineInspection
                self.outline_route = self.corner_route = OutlineInspection(
                    radius, max_goals=16, cooldown_s=6.0, max_path=7.5, sense_radius=9.0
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
        self.end_filter = RoomEndFilter(margin_m=end_margin) if end_margin > 0 else None
        self.optical_alignment = None
        if self.declare_parameter('optical_structure_alignment', False).value:
            from optical_alignment import OpticalAlignment
            self.optical_alignment = OpticalAlignment()
        self.arrival_enabled = self.declare_parameter('arrival_face_yaw', False).value
        self.arrival_budget = self.declare_parameter('arrival_face_max_turn_s', 4.).value
        self.arrival_range = self.declare_parameter('arrival_face_range_m', 0.).value
        if not all(math.isfinite(v) and v >= 0 for v in (self.arrival_budget,self.arrival_range)):
            raise ValueError('arrival turn budget and range must be finite and nonnegative')
        self._faces = None
        self._face_choices = {}
        self._camera_yaw = None
        if self.face_coverage or self.abeam_glance:
            from facecov import Faces
            self._faces = Faces()
        self._collision = None
        raised_min = self.declare_parameter('raised_min_z', .30).value
        if self.declare_parameter('raised_costmap', False).value:
            from raised_costmap import CollisionMemory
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
        self.incidence = ViewIncidence(min_edge_px=self.seen_edge)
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
                if self.seen_size_m and len(points):
                    # Depth z is shorter than radial distance at the edge of the image.
                    points = points[np.linalg.norm(points[:, :2] - self._seen_cam_xy, axis=1) <= self.readable_range]
                if len(points) and self._seen_cam_xy is not None and self.incidence.min_edge_px > 0:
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
        self.global_after = float(self.declare_parameter("global_view_after", 90.0).value)
        # 0 = off: no gain in the SIL field replica (A 2,2,2 / D 3,2 / E 3 vs 2,2,3 / 2,3 / 3,3 without)
        self.global_every = int(self.declare_parameter("global_view_every", 0).value)
        self.global_min_gain = int(self.declare_parameter("global_view_min_gain", 15).value)
        self.frontier_streak, self.global_choice = 0, None
        self.blocked = BlockedZones(float(self.declare_parameter("blocked_zone_radius", 2.5).value),
                                    float(self.declare_parameter("blocked_zone_timeout_radius", 1.0).value))
        self.goal_start_xy = None
        self.goal_xy = None
        self._prog_hist = deque()
        self.local_choice = None
        self.local_streak = 0
        self.odom_w, self.odom_v, self.odom_wall = 0.0, 0.0, -1.0
        self.depth_skipped_blur = 0
        self.create_subscription(Odometry, "/odom", self._on_odom, qos_profile_sensor_data)
        latch = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                           durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.excluded_marker_id = self.declare_parameter('excluded_marker_id', -1).value
        self.strict_marker_tf = self.declare_parameter('strict_marker_tf', False).value
        self.ignored_observations = 0
        self.revisit_gaussian_radius = float(self.declare_parameter('revisit_gaussian_radius', 0.0).value)
        self.confirmed_repel_radius = float(self.declare_parameter('confirmed_repel_radius', 0.0).value)
        self.drive_by_mode = str(self.declare_parameter('drive_by_mode', 'off').value)
        if self.drive_by_mode not in ('off', 'pure', 'adaptive'):
            raise ValueError('drive_by_mode must be off, pure, or adaptive')
        self.drive_by_scan_min_rays = int(self.declare_parameter('drive_by_scan_min_rays', 14).value)
        self.drive_by_skip_confirm_scan = bool(self.declare_parameter('drive_by_skip_confirm_scan', False).value)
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
        self.repos_max = int(self.declare_parameter("scan_reposition_max", 6).value)
        self.repos_from, self.scan_repositions, self.clearance_relaxed = [], 0, 0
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
        self.seen_face, self._face_last = {}, None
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
        self.last_nav, self.idle_escapes = None, 0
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
        self.create_timer(1.0, self._publish_virtual, clock=Clock(clock_type=ClockType.STEADY_TIME))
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
        self.robot_offline_since = None
        self.exec_beat = self.exec_resume = -1.0
        self.create_timer(0.1, self._exec_heartbeat, clock=Clock(clock_type=ClockType.STEADY_TIME))
        self.recovery_pub = self.create_publisher(TwistStamped, "/demo/recovery_cmd", 10)
        self.recovery_swept_handoff = self.declare_parameter("recovery_swept_handoff", False).value
        if self.recovery_swept_handoff:
            self.create_subscription(Stamp, "/demo/recovery_reverse_veto", self._on_reverse_veto, 10)
        self.guard_radial = None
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
        self.tiers = None
        if enabled:
            from tiered_seen import Tiers
            self.tiers = Tiers(self, switch_s, clearance, clearance_all, path_check, starve_s, max_z, soft)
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
                args.update(arrival_face_yaw=True,arrival_face_max_turn_s=self.arrival_budget,arrival_face_range_m=self.arrival_range)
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
                        irls_marker_fusion=self.irls_marker_fusion,
                        drive_by_mode=self.drive_by_mode,
                        drive_by_scan_min_rays=self.drive_by_scan_min_rays,
                        drive_by_skip_confirm_scan=self.drive_by_skip_confirm_scan,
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
        def coverage_goals(grid, res, origin, robot, observed, attempted=()):
            memory = getattr(self, 'visits', None)
            if self._prefilter_active() or memory is not None:
                out = self._eligible_first(lambda elig: coverage_view_goals(
                    grid, res, origin, robot, observed, attempted, eligible=elig, memory=memory), grid, res, origin)
            else:
                out = coverage(grid, res, origin, robot, observed, attempted)
            out = self._in_room(self.blocked.filter(out))
            end_filter = getattr(self, "end_filter", None)
            if end_filter is not None and len(out):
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
            use_tsp_cov = bool(getattr(self, 'tsp_exploration', False)) and bool(getattr(self, 'tsp_coverage', False))
            view_limit = 8 if use_tsp_cov else 5
            if self._prefilter_active() or memory is not None:
                out = self._eligible_first(lambda elig: camera_view_goals(
                    planner, grid, res, origin, robot, attempted, eligible=elig, limit=view_limit, memory=memory), grid, res, origin)
            else:
                fn = viewpoints if planner is self.visibility else planner.goals
                out = fn(grid, res, origin, robot, attempted)
            out = self._off_raised(self._in_room(self.blocked.filter(out)))
            end_filter = getattr(self, "end_filter", None)
            if end_filter is not None and len(out):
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

    def _prefilter_active(self):
        if self.goal_prefilter == "all":
            return True
        return self.goal_prefilter == "restricted" and self._restricting()

    def _eligible_first(self, plan, grid, res, origin):
        if not self._prefilter_active():
            return plan(None)
        out = plan(self._goal_mask_fn(grid, res, origin, self.scan_clearance, self.virtual_clearance))
        if not len(out) and (self.scan_clearance > 0 or self.virtual_clearance > 0):
            out = plan(self._goal_mask_fn(grid, res, origin, 0.0, 0.0))
            if len(out):
                self.clearance_relaxed += 1
        return out

    def _view_eligible(self, grid, res, origin):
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

    def _virtual_xy(self):
        pts = [p[:2] for seg in self.bumps for p in seg] + [p[:2] for p in self.room_ring_pts]
        if self.bump_walls is not None:
            pts += [p[:2] for p in self.bump_walls.points()]
        return np.asarray(pts, float).reshape(-1, 2)

    def _clearance_parts(self, pts, grid, res, origin):
        """(distance to the nearest occupied map cell, to the nearest virtual obstacle point), m."""
        virt = self._virtual_xy()
        key = (self.map_version, grid.shape, len(virt))
        if self._clear_cache is None or self._clear_cache[0] != key:
            occ = np.asarray(grid) >= 65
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
            return
        here = np.array(pose[:2], float)
        if self.map_msg is None or any(np.linalg.norm(here - p) < 0.4 for p in self.repos_from):
            return
        grid, res, origin = self.grid_info()
        spot = self._reposition_spot(here, grid, res, origin)
        if spot is None:
            self.event("scan_reposition_none", x=float(here[0]), y=float(here[1]))
            return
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

    def _off_raised(self, points, key=lambda p: p):
        """Drop camera viewpoints on or next to a raised object (e.g. under a desk)."""
        if self.raised is None:
            return points
        keep = [p for p in points if not self.raised.near(key(p), 0.25)]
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

    def _frontier_then_local(self, grid, res, origin, robot, visited=()):
        self.local_choice = self.pull_choice = self.global_choice = self.furniture_choice = None
        if self.surface_route is not None:
            self.surface_route.choice = None
        self.perimeter_choice = None
        pull = self._marker_pull(grid, res, origin, robot)
        if pull is None and self.perimeter is not None and self.perimeter.active:
            self.perimeter_choice = self.measured(
                "perimeter_planning", lambda: self._perimeter_plan(grid, res, origin, robot))
            if self.perimeter_choice is not None:
                return [np.asarray(self.perimeter_choice.xy)]
        points = frontier_goals_outside(self.blocked.zones, grid, res, origin, robot, visited,
                                        allowed=self._allowed if self._restricting() else None, memory=getattr(self, "visits", None),
                                        split_span=getattr(self, "frontier_split_span", 0.0))
        end_filter = getattr(self, "end_filter", None)
        if end_filter is not None and points:
            points = end_filter.filter_soft(points, grid, res, origin, getattr(self, "map_version", None))
        points = self._prefer_interior(points)
        if pull is not None:
            self.pull_choice = pull
            return [pull[1]] + list(points)
        if self.perimeter is not None and self.perimeter.active:
            return points  # use the fallback leg to reveal more LiDAR boundary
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
                    self.event("surface_route_plan", **self.surface_route.stats, shortlist=len(views),
                               accepted=[(v.target, v.band) for v in allowed],
                               tier_rejected=[v.target for v in views if v not in allowed])
                    if allowed:
                        self.surface_route.choice = allowed[0]
                        return [np.asarray(allowed[0].xy)]
        normal = self._frontier_views(grid, res, origin, robot, visited, points)
        if self.furniture_ends is not None:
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
        for mid, track in self.tracks.items():
            if track["confirmed"] or not track["stamps"]:
                continue
            last, attempt = track["stamps"][-1], self.attempts.get(mid, -100.)
            if (not v13.needs_inspection(len(track["points"]), len(track["quality_points"]), last, attempt, now)
                    or (track["attempt_count"] >= 3 and last <= attempt)):
                continue
            try:
                p, normal, distance, bearing = self.target_view(track)
                if self.approach(*self.grid_info(), self.robot(), p[:2], normal, distance, bearing) is not None:
                    return True
            except TransformException:
                continue
        return False

    def _select_local_views(self, vis, tiers, memory, grid, res, origin, robot, visited,
                            max_path, min_gain, limit=3):
        views = _measured_with_heartbeat(self, "local_view_planning", lambda: local_camera_views(
            vis, grid, res, origin, robot, visited, max_path=max_path,
            min_gain=min_gain, limit=limit, memory=memory,
            eligible=self._view_eligible(grid, res, origin)))
        views = [v for v in views if not self.blocked.blocks(v[1]) and self._allowed(v[1])[0]]
        end_filter = getattr(self, "end_filter", None)
        if end_filter is not None and views:
            views = end_filter.filter_soft(views, grid, res, origin, getattr(self, "map_version", None), key=lambda v: v[1])
        views = self._off_raised(views, key=lambda v: v[1])
        if tiers:
            views = tiers.safe_hops(self, robot, views, key=lambda v: v[1])
            tiers.count[tiers.tier-1] += len(views)
        return views

    def _order_frontiers_tsp(self, grid, res, origin, robot, points, phase):
        front_cands = [dict(xy=np.asarray(p, float)[:2], kind='frontier', extra=None) for p in points[:6]]
        if len(front_cands) >= 2:
            try:
                yaw = self._pose()[2]
                ordered, stats = _measured_with_heartbeat(self, "tsp_planning", lambda: plan_tsp_order(
                    grid, res, origin, robot, yaw, front_cands,
                    v_max=self.travel_speed, w_max=self.max_w, min_sep=1.0, max_k=10))
                if ordered:
                    self.event("tsp_plan", phase=phase, chosen_kind="frontier",
                               n_frontiers=len(front_cands), n_views=0, **stats)
                    front_ordered = [c["xy"] for c in ordered]
                    return front_ordered + list(points[6:])
            except TransformException:
                pass
        return points

    def _frontier_views(self, grid, res, origin, robot, visited, points):
        memory = getattr(self, 'visits', None)
        tiers = getattr(self, "tiers", None)
        vis = tiers.planner(self.visibility) if tiers else self.visibility
        if (points and self.global_every > 0 and self.frontier_streak >= self.global_every
                and self.started is not None and self.now() - self.started >= self.global_after):
            views = _measured_with_heartbeat(self, "global_view_planning", lambda: local_camera_views(
                vis, grid, res, origin, robot, visited, max_path=1e9,
                min_gain=self.global_min_gain, limit=8, memory=memory, eligible=self._view_eligible(grid, res, origin)))
            views = [v for v in views if not self.blocked.blocks(v[1]) and self._allowed(v[1])[0]]
            end_filter = getattr(self, "end_filter", None)
            if end_filter is not None and views:
                views = end_filter.filter_soft(views, grid, res, origin, getattr(self, "map_version", None), key=lambda v: v[1])
            views = self._off_raised(views, key=lambda v: v[1])
            if tiers:
                views = tiers.safe_hops(self, robot, views, key=lambda v: v[1])
                tiers.count[tiers.tier-1] += len(views)
            if views:
                score, xy, path_m, gain = self._prefer_interior(views, key=lambda v: v[1])[0]
                self.global_choice = (xy, path_m, gain)
                return [xy] + list(points)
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
                        v_max=self.travel_speed, w_max=self.max_w, clearance=0.25, min_sep=1.0, max_k=10))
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
        look = choose_look(poses, *route, phase="late_sweep" if late else "detour",
                           speed=self.travel_speed, turn_speed=self.max_w, current_yaw=yaw, dwell=dwell,
                           max_extra=self.furniture_detour_sec, remaining=remaining, census=census)
        return result("chosen" if look else "none_chosen", look)

    def _marker_pull(self, grid, res, origin, robot, *, ids=None):
        if not self.marker_pull:
            return None
        ranked = sorted(self.tracks.items(), key=lambda item: (not item[1]["quality_points"], item[0]))
        for mid, track in ranked if ids is None else ((mid, self.tracks[mid]) for mid in ids):
            if (track["confirmed"] or not self.pulls.can_pull(mid) or mid in self.too_high_skip
                    or v13._check_confirmed_alias(self, mid)):
                continue
            try:
                position = np.asarray(self.tf_point(self.point_estimate(track)))
                target = snap_target_to_surface(grid, res, origin, position[:2], robot_xy=robot, max_snap=1.0)
            except TransformException:
                continue
            pull_options = {}
            if position.size >= 3:
                sizes = track.get("sizes", [])
                size = float(np.median(sizes)) if sizes else getattr(self, "size_max", 0.25)
                required = framing_distance(float(position[2]), size, getattr(self, "camera_k", None),
                                            getattr(self, "camera_height_px", None))
                min_clear = max(1.25, required or 0.0)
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
            goal = self.measured("marker_pull_planning", lambda: marker_pull_goal(
                grid, res, origin, robot, target, blocked=blocked, **pull_options))
            if goal is not None:
                return mid, goal[0], goal[1], float(np.linalg.norm(np.asarray(robot) - target))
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
                self.cancel()
            return True
        self._end_furniture_dwell("marker_priority")
        self._end_perimeter_dwell(now, "marker_priority")
        self.perimeter_choice = self.furniture_choice = None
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
        if getattr(self, "tiers", None):
            wide = self.tiers
            wide.inc.set_fx(msg.k[0])
            if self.size_agnostic:
                wide.big.max_range = wide.inc.fx * self.size_min / wide.inc.min_edge_px
        if self.size_agnostic or self.seen_size_m:
            if self.seen_size_m:
                self.incidence.size = self.seen_size_m
                self.seen_edge = self.incidence.min_edge_px = self.seen_edge or 22.
            far = self.incidence.fx * (self.seen_size_m or self.size_min) / self.seen_edge
            if self.seen_size_m and self.readable_range != far:
                self.event('seen_size_range', size_m=self.seen_size_m, fx=self.incidence.fx, far_m=far)
            self.seen_range = self.readable_range = self.visibility.max_range = far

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
    def _face_sector(self, pts, viewer):
        """Sector (0..face_bins-1) of the face each point belongs to, as seen from `viewer`."""
        pts = np.atleast_2d(np.asarray(pts, float))[:, :2]
        v = np.asarray(viewer, float)[:2] - pts
        n, known = self.incidence.normals(pts)
        side = np.sign(n[:, 0] * v[:, 0] + n[:, 1] * v[:, 1])
        side[side == 0] = 1.0
        face = np.where(known[:, None], n * side[:, None], v)
        ang = np.arctan2(face[:, 1], face[:, 0])
        b = self.face_bins
        return np.floor(ang / (2 * math.pi) * b + 0.5).astype(int) % b

    def _face_observe(self, points, viewer):
        pts = np.atleast_2d(np.asarray(points, float))[:, :2]
        keys = np.floor(pts / self.visibility.cell_size).astype(int)
        if viewer is None:
            bits = np.full(len(pts), (1 << self.face_bins) - 1, dtype=np.int64)
        else:
            bits = np.left_shift(1, self._face_sector(pts, viewer)).astype(np.int64)
        rows = np.unique(np.c_[keys, bits], axis=0)
        sf = self.seen_face
        for kx, ky, bit in rows.tolist():
            sf[(kx, ky)] = sf.get((kx, ky), 0) | bit

    def _face_novel(self, points, viewer):
        pts = np.atleast_2d(np.asarray(points, float))[:, :2]
        if not len(pts):
            return np.zeros(0, bool)
        b = self.face_bins
        sec = self._face_sector(pts, viewer)
        tol = [(1 << ((k - 1) % b)) | (1 << k) | (1 << ((k + 1) % b)) for k in range(b)]
        keys = np.floor(pts / self.visibility.cell_size).astype(int).tolist()
        sf, ex = self.seen_face, self.view_exhausted
        out = np.ones(len(pts), bool)
        for i, ((x, y), k) in enumerate(zip(keys, sec.tolist())):
            m = tol[k]
            if (x, y) in ex or any(sf.get((x + dx, y + dy), 0) & m for dx in (-1, 0, 1) for dy in (-1, 0, 1)):
                out[i] = False
        return out

    def _install_face_seen(self):
        vis = self.visibility
        surfaces_before, novel_before = vis.surfaces, vis.novel_mask

        def surfaces_face(grid, res, origin, robot):
            angles, pts = surfaces_before(grid, res, origin, robot)
            self._face_last = (pts, (float(robot[0]), float(robot[1])))
            return angles, pts

        def novel_face(points):
            last = self._face_last
            if self.face_bins <= 0 or last is None or points is not last[0]:
                return novel_before(points)      # off, or points not from surfaces(): v13 cell rule
            return self._face_novel(points, last[1])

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

    def scan_half_fov(self):
        if self.scan_fov_param > 0:
            return math.radians(self.scan_fov_param)
        if self.scan_fov_param == 0 or self.camera_k is None:
            return math.radians(38.0)                              # v13
        fx, cx = float(self.camera_k[0, 0]), float(self.camera_k[0, 2])
        width = float(self.camera_width_px or 2 * cx)
        return max(math.atan(min(cx, width - cx) / fx) - math.radians(4.0), math.radians(10.0))

    def event(self, event, **kwargs):
        if (event == 'scan' and getattr(self, 'scan_policy', None) == 'sector'
                and (getattr(self, 'perimeter_initial', False) or not self.sweep_initial)):
            return  # actual commands logged by send(), not the legacy request
        if event == 'inspection':
            # The native planner emits this immediately before sending its approach.
            self._inspection_id = kwargs['id']
        if event == 'mac_view_requested':
            self._reset_idle_evidence()
        if event == 'scan_skipped' and self.idle_escapes == 1:
            if kwargs.get('novel_rays') == 0:
                self._idle_zero_scan_at = self.now()
            else:
                self._reset_idle_evidence()
        if event == 'scan_skipped' and hasattr(self,'plan'):
            self.plan.update(scan_sectors=[], scan_skipped=True)
            self._publish_plan()
        if event == "scan_skipped" and getattr(self, "strike_limit", 0) > 0:
            try:
                self._strike_at = np.asarray(self.robot(), float).copy()
            except TransformException:
                pass
        super().event(event, **kwargs)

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
        position, normal, standoff, bearing = super().target_view(track)
        if not self.real_framing and not self.size_agnostic:
            return position, normal, standoff, bearing
        size = float(np.median(track["sizes"])) if track["sizes"] else (self.size_max if self.size_agnostic else 0.0)
        new, too_high = framed_standoff(standoff, float(position[2]), size, self.camera_k, self.camera_height_px)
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
            # Clearly too high (centre ~>0.9 m for 0.19 m): v13 catches TransformException and
            # moves on to the next candidate, so this skips the inspection.
            if mid not in self.too_high_skip:
                self.too_high_skip.add(mid)
                self.event("marker_skipped_too_high", id=mid, height_m=round(float(position[2]), 3),
                           need_m=round(need, 2))
            raise TransformException("marker above the confirmable height")
        return position, normal, new, bearing

    def approach(self, *args, **kwargs):
        """v13 marker viewpoint, rejected only when it lies behind a glass/mirror or bump wall line
        (a viewpoint there would also make v13 cancel a useful frontier goal for nothing).

        Blocked zones do not apply: they are guesses about exploration goals, and v13 returns a
        single best viewpoint, so rejecting it cancels the inspection. Demo-condition SIL start A:
        a bump zone (r 1.96 m) centred 0.48 m from ID 42 hid every viewpoint; 42 was seen 60
        times and never inspected."""
        xy = super().approach(*args, **kwargs)
        if xy is not None and not self._allowed(xy)[0]:
            return None
        return xy

    def navigate(self, xy, yaw, kind, *, near_terminal=True, preserve_viewpoint=False, position_only=False):
        escape = getattr(self, 'bumper_escape', None)
        if escape and escape.hits:
            if not escape.allowed(xy)[0]:
                self.event('bumper_reentry_skipped', kind=kind, xy=list(map(float, xy)))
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
            return
        self.goal_xy = (float(xy[0]), float(xy[1]))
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
        if kind == "explore" and self.pull_choice is not None and np.allclose(self.pull_choice[1], xy):
            mid, goal, left, before = self.pull_choice
            self.pull_choice = None
            track = self.tracks[mid]
            target = self.point_estimate(track)  # Demo tracks are already in map coordinates.
            yaw = math.atan2(target[1] - xy[1], target[0] - xy[0])
            n = self.pulls.dispatched(mid, xy)
            self.event("marker_pull", id=mid, x=self.goal_xy[0], y=self.goal_xy[1], marker_dist_before=round(before, 2),
                       marker_dist_after=round(left, 2), pull=n)
            self.plan.update(goal=dict(x=float(xy[0]), y=float(xy[1]), yaw=yaw, kind="marker_priority", id=mid),
                             waypoints=[(*self.goal_xy, yaw)], scan_sectors=[], scan_skipped=False)
            self._publish_plan()
            super().navigate(xy, yaw, "coverage")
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
        if kind == "explore":
            local, self.local_choice = self.local_choice, None
            glob, self.global_choice = self.global_choice, None
            if glob is not None and np.allclose(glob[0], xy):
                self.frontier_streak = 0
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
        self.sweep_queue.clear()
        stops = []
        near_seq = None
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
                self.event('face_view', x=float(face[0]), y=float(face[1]), angle=angle)
        if not preserve_viewpoint and not (furniture or self.face_goal) and kind in NAV_KINDS and self.goal_start_xy is not None and self.map_msg is not None:
            if self.scan_policy == 'sector' or self.weave:
                grid = self.grid_info()
                half = min(self.scan_half_fov(), math.radians(28))
                if self.scan_policy == 'sector' and kind != 'explore':
                    terminal_input = yaw
                    terminal_rays = self._novel(grid, xy)
                    hs = sweep.headings(terminal_rays, yaw, half)
                    yaw = hs[0] if hs else yaw
                drive_by = getattr(self, 'drive_by_mode', 'off') != 'off'
                if self.weave and not drive_by and not checked:
                    stops = sweep.weave(self.goal_start_xy, xy, self.weave_deg,
                        lambda pts: self._weave_safe(grid, pts),
                        lambda x,y,h: int(np.sum(np.abs(sweep.wrap(self._novel(grid, (x,y))-h)) <= half)))
                if near_terminal and not drive_by and self.near_sector is not None and self.scan_policy == 'sector' and kind == 'coverage' and not stops:
                    hs, near_seq = self.near_sector.choose(self, grid, xy, terminal_input, half, terminal_rays, hs, 'terminal')
                    yaw = hs[0] if hs else terminal_input
        self.plan.update(goal=dict(x=float(xy[0]), y=float(xy[1]), yaw=float(yaw), kind=kind),
                         waypoints=stops+[(float(xy[0]), float(xy[1]), float(yaw))], scan_sectors=[], scan_skipped=False)
        self._publish_plan()
        if stops:
            route = self.plan['waypoints']
            self.sweep_queue = [(kind, p) for p in route[1:]]
            xy, yaw = route[0][:2], route[0][2]
            self.goal_xy = xy
            self.event('weave_leg', stops=stops)
        if transit is not None:
            transit.plain_leg = not preserve_viewpoint and kind in ('explore', 'coverage') and not (checked or furniture or self.face_goal)
        drive_by_transit = (
            getattr(self, 'drive_by_mode', 'off') != 'off'
            and kind == 'coverage'
            and not (checked or preserve_viewpoint or stops or self.face_goal or furniture)
        )
        plain_frontier = (kind == 'explore'
                          and not (checked or preserve_viewpoint or stops or self.face_goal or furniture))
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
        self.plan_pub.publish(String(data=json.dumps(self.plan)))

    def _novel(self, grid, xy):
        angles, pts = self.visibility.surfaces(*grid, np.asarray(xy))
        if not len(pts):
            return np.array([])
        ok = self.visibility.novel_mask(pts) & (np.linalg.norm(pts[:,:2]-xy, axis=1) >= (self.seen_min_distance() if self.face_views else max(1.71,self.seen_min_distance())))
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
                   expired=c.expired, cleared=c.cleared, max_age_s=round(c.max_age, 3))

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
            return
        if d > 0.6 and now - self.prog_t > self.progress_timeout:
            span = now - hist[0][0] if hist else 0.0
            net_disp = math.hypot(pose[0] - hist[0][1], pose[1] - hist[0][2]) if hist else 0.0
            if span >= 8.0 and net_disp >= 0.80 and now - self.action_start < 2.0 * self.progress_timeout:
                return
            moved = math.dist(pose[:2], self.goal_start_xy) if self.goal_start_xy else 0.0
            r = self.blocked.add(self.goal_xy, "no_progress", self.action_kind, trail=list(self.trail.points),
                                 progressed=moved >= 0.3)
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
        if n == 2 and self.retrace_enabled and self.trail.length() >= 0.3:
            self.event("idle_escape", n=n, step="retrace", **({"trigger": "repeated_empty_plans"} if early else {}))
            self._start_recovery("idle", pose, now)
            return
        keep = ("bumped", "stuck") if n == 1 else ("bumped",)
        before = len(self.blocked.zones)
        self.blocked.zones[:] = [z for z in self.blocked.zones if z[2] in keep]
        self.visited.clear()
        self.need_scan = self.force_scan = True
        self._publish_blocked()
        self.event("idle_escape", n=n, step="relax_zones", kept=list(keep), dropped_zones=before - len(self.blocked.zones))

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

    def _on_odom(self, msg):
        twist = msg.twist.twist
        self.odom_w, self.odom_wall = float(twist.angular.z), time.monotonic()
        self._odom_source_s = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if (getattr(self, 'weak_holder', None) is not None or getattr(self, 'transit', None) is not None
                or self.furniture_end_looks or self.abeam_glance or self.surface_route is not None
                or getattr(self, 'adaptive_speed_limit', False)
                or getattr(self, 'drive_by_mode', 'off') != 'off'):
            self.odom_v = math.hypot(twist.linear.x, twist.linear.y)
            if self.batch is not None and self.odom_v > .035:
                self.batch.speeds.append(self.odom_v)
            if abs(self.odom_w) > .12 or self.odom_v > .035:
                stamp = msg.header.stamp
                self.furniture_motion_stamp = stamp.sec + stamp.nanosec * 1e-9 or self.now()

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
                self._collision.observe(ts, mapped, np.asarray(xyz), axes, depth, dk, self.raised_range)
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
        if transit is not None or self.incidence.min_edge_px > 0 or self._faces is not None or self.surface_route is not None:
            self._seen_cam_xy = None
            if self.camera_k is not None:
                self.incidence.set_fx(float(self.camera_k[0, 0]))
            try:
                tr = self.tf.lookup_transform("map", msg.header.frame_id,
                                              rclpy.time.Time.from_msg(msg.header.stamp)).transform
                self._seen_cam_xy = (tr.translation.x, tr.translation.y)
                if transit is not None or self._faces is not None or self.surface_route is not None:
                    q = tr.rotation  # optical +Z projected into map XY
                    self._camera_yaw = math.atan2(2*(q.y*q.z-q.w*q.x),2*(q.x*q.z+q.w*q.y))
            except (TransformException, AttributeError):
                pass        # no camera position: observe_readable keeps the v13 rule for this frame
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
        if self.finished or self.rec is not None or self.step_left <= 0.05:
            self.step_left, self.pending = 0.0, False
            return
        goal = Spin.Goal()
        step = min(self.scan_step, self.step_left)
        self.step_left -= step
        goal.target_yaw = float(self.step_sign * step)
        goal.time_allowance.sec = 25
        super().send(self.spin, goal, "scan")      # Autopilot.send (no re-splitting)

    def result(self, future):
        if self.action_kind == "scan" and self.step_left > 0.05 and not self.finished:
            try:
                status = future.result().status
            except Exception:
                status = -1
            if status == 4:
                # Hold still for scan_dwell s (sharp frames), then the next step.
                self.goal, self.pending = None, True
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
        handoff = getattr(self, 'follow_path_handoff', None)
        if handoff is not None and kind in (*NAV_KINDS, 'approach') and status != 4 and not self.finished:
            handoff.start()
            if handoff.pending:
                self._send_recovery()
        reason = BlockedZones.is_failure(kind, status, elapsed, self.action_timeout)
        leg, self.perimeter_goal = self.perimeter_goal, None
        cancelled, initial_scan = self.cancel_requested, self.perimeter_scan
        ending_scan = initial_scan and not self.perimeter.active
        if leg is not None and cancelled and not self.perimeter.active:
            reason = None  # intentional phase handover, even when near the Nav2 deadline
        if kind == "recovery" and self.rec is not None:
            self.rec["nav_status"] = status
        if self.prog_cancelled and kind in NAV_KINDS:
            reason = None          # already blocked by _watch_progress
        try:
            pose_xy = self._pose()[:2]
            moved_now = math.dist(pose_xy, self.goal_start_xy) if self.goal_start_xy else 1.0
            dist_to_goal = math.dist(pose_xy, self.goal_xy) if self.goal_xy is not None else 0.0
        except TransformException:
            moved_now = 1.0
            dist_to_goal = 0.0
        offline = self._robot_offline()
        if offline:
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
        pull = self.pulls.finished(status, instant or offline, arrived_at=self.now())
        if pull:
            self.event("marker_pull_result", outcome=pull, status=status, instant=instant, robot_offline=offline)
        if instant:
            # Aborted at once without moving: the robot's own spot is the problem (inside lethal
            # cost, e.g. next to a virtual wall), not the goal. No zone; back off after 2 in a row.
            reason = None
            self.instant_aborts += 1
            self.event("instant_abort", n=self.instant_aborts, x=self.goal_xy[0] if self.goal_xy else None,
                       y=self.goal_xy[1] if self.goal_xy else None)
        elif status == 4 or moved_now >= 0.1 or open_spot_plan_fail:
            self.instant_aborts = 0
        if reason and self.goal_xy is not None and not self.finished:
            if not open_spot_plan_fail:
                self.stuck.failed()
            try:
                moved = math.dist(self._pose()[:2], self.goal_start_xy) if self.goal_start_xy else 0.0
            except TransformException:
                moved = 0.0
            if reason == "nav2_aborted" and error_code in (104, 105, 106, 107) and dist_to_goal > 2.0:
                self.event("blocked_zone_skipped", x=self.goal_xy[0], y=self.goal_xy[1],
                           reason="controller_mid_transit", kind=kind, elapsed_sec=round(elapsed, 1),
                           moved_m=round(moved, 2), dist_to_goal_m=round(dist_to_goal, 2),
                           error_code=error_code, radius_m=None, open_spot_plan_fail=False)
            else:
                if self.fast_escape:
                    self.blocked.fail_region(self.goal_xy)
                radius = self.blocked.add(self.goal_xy, reason, kind, trail=list(self.trail.points),
                                          progressed=moved >= 0.3)
                extra = dict(radial=self.guard_radial) if open_spot_plan_fail else {}
                self.event("blocked_zone" if radius else "blocked_zone_skipped", x=self.goal_xy[0], y=self.goal_xy[1],
                           reason=reason, kind=kind, elapsed_sec=round(elapsed, 1), moved_m=round(moved, 2),
                           radius_m=radius, open_spot_plan_fail=open_spot_plan_fail, **extra)
                if radius:
                    self._publish_blocked()
        field_mode = getattr(self, 'visits', None) is not None
        inspection_id = getattr(self, '_inspection_id', None) if kind == 'approach' else None
        self._inspection_id = None
        track_hold = (field_mode and inspection_id is not None and not self.marker_reacquire
                      and status == 4 and not cancelled and not self.finished and self.rec is None)
        if track_hold:
            previous_hold, previously_forced = self.observe_until, self.force_scan
        super().result(future)
        if track_hold:
            # The base approach requests two seconds and a forced sweep. Only
            # retire its own hold, and only when the same marker is confirmed.
            self._inspection_wait = (inspection_id, self.observe_until, previous_hold, previously_forced)
            self.observe_until = max(self.observe_until, previous_hold)
            self._release_confirmed_inspection()
        if marker_view is not None and status == 4 and not cancelled and not self.finished and self.rec is None:
            mid = marker_view[0]
            if not self.tracks[mid]["confirmed"]:
                self.observe_until = max(self.observe_until, self.now() + 2.)
                self.need_scan = self.force_scan
                self.event("marker_priority_dwell", id=mid, seconds=2.)
        transit = getattr(self, 'transit', None)
        if transit is not None:
            transit.result(self, kind, status, cancelled)
        if getattr(self, 'weak_holder', None) is not None:
            self.weak_holder.result(kind, status, cancelled)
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
            self.observe_until = max(self.observe_until, self.now()+DWELL_S)
            self.need_scan = self.force_scan
        if kind == 'arrival_face':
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
        if self.face_goal and status == 4 and kind == 'coverage':
            self.observe_until = max(self.observe_until, self.now()+max(1., self.scan_dwell))
        if (kind in ('coverage', 'explore') and status == 4
                and not cancelled and leg is None and look is None and not self.face_goal and not route_view
                and marker_view is None):
            self._handle_drive_by_arrival(kind)
        self.face_goal = False
        if status != 4 or self.cancel_requested:
            self.sweep_queue.clear()
        elif self.sweep_queue or (kind == 'scan' and self.scan_policy == 'sector'):
            self.observe_until = max(self.observe_until, self.now()+self.scan_dwell)
        if kind == "scan" and not self.sweep_queue and status == 4 and self.strike_limit > 0 and not self.finished:
            try:
                self._strike_at = np.asarray(self.robot(), float).copy()
            except TransformException:
                pass
        if kind == "scan" and status == 6 and not self.finished:
            self._save_scan_abort()
        if (kind == "scan" and status == 6 and not cancelled and not ending_scan and not self.finished and self.rec is None
                and self.scan_repositions < self.repos_max and not (self.goal or self.pending)):
            self._scan_reposition()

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
        mid, deadline, previous_hold, previously_forced = wait
        now = self.now()
        if self.observe_until != deadline:
            self._inspection_wait = None
        elif self.tracks.get(mid, {}).get('confirmed'):
            self.observe_until = max(now, previous_hold)
            self.force_scan = previously_forced
            self.need_scan = previously_forced
            self._inspection_wait = None
            self.event('inspection_complete', id=mid, remaining_hold_s=round(max(0., deadline-now), 3))
        elif now >= deadline:
            self._inspection_wait = None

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

    def _handle_drive_by_arrival(self, kind):
        mode = getattr(self, 'drive_by_mode', 'off')
        if mode == 'off':
            if getattr(self, 'arrival_enabled', False):
                self._arrival_turn()
            return
        if mode == 'pure' or kind == 'explore':
            self.need_scan = self.force_scan
            return
        # Adaptive drive-by on coverage views: only stop to turn if enough novel rays lie outside forward FOV.
        should_scan = False
        if self.map_msg is not None:
            try:
                x, y, yaw = self._pose()
                rays = self._novel(self.grid_info(), (x, y))
                if len(rays):
                    half = min(self.scan_half_fov(), math.radians(28))
                    outside = np.abs(sweep.wrap(rays - yaw)) > half
                    min_rays = int(getattr(self, 'drive_by_scan_min_rays', 14))
                    should_scan = int(np.count_nonzero(outside)) >= min_rays
            except TransformException:
                should_scan = False
        if not should_scan:
            self.need_scan = self.force_scan
            return
        if getattr(self, 'arrival_enabled', False):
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
        goal = Spin.Goal(); goal.target_yaw = delta
        goal.time_allowance.sec = int(self.arrival_budget)
        goal.time_allowance.nanosec = int((self.arrival_budget-int(self.arrival_budget))*1e9)
        self.event('arrival_face',turn_deg=math.degrees(delta),target=target,unseen_cells=count,
                   seconds=abs(delta)/self.scan_w)
        super().send(self.spin,goal,'arrival_face',self.arrival_budget)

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
        self.blocked_pub.publish(String(data=json.dumps(data)))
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

    def _reseed_track(self, mid, xyz, stamp):
        """Restart an unconfirmed track from recent views the parent's gate keeps dropping (reseed_views)."""
        track = self.tracks.get(mid)
        if not getattr(self, "track_reseed", False) or track is None or track["confirmed"]:
            return False
        alt = self.track_alt.setdefault(mid, deque(maxlen=RESEED_VIEWS))
        if not reseed_views(track["points"], alt, xyz, stamp):
            return False
        old = np.median(np.asarray(track["points"]), axis=0)
        track.pop("priority_hold_used", None)
        cluster = [p for _, p in alt]
        history = list(alt)
        if getattr(self, "marker_reacquire", False):
            # The incoming frame goes through the parent's timestamp and quality gates below.
            # Preloading its stamp here would cause the parent to discard its real metadata.
            history.pop()
        track["points"].clear()
        track["points"].extend(point for _, point in history)
        track["stamps"].clear()
        track["stamps"].extend(t for t, _ in history)
        for key in (
            "quality_points", "quality_stamps", "normals", "sizes", "size_ranges", "quality_ranges",
            "point_ranges", "point_reproj", "quality_reproj", "normal_ranges", "normal_reproj",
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
        alt.clear()
        self.track_reseeds += 1
        self.event("track_reseeded", id=int(mid), moved_m=round(float(np.linalg.norm(new - old)), 2),
                   x=float(new[0]), y=float(new[1]), views=len(cluster))
        return True

    def observations(self, msg):
        if self.finished or self.started is None:
            return
        converted = MarkerArray()
        for m in msg.markers:
            if m.id == self.excluded_marker_id:
                self.ignored_observations += 1
                if self.ignored_observations == 1:
                    self.event('marker_ignored', id=m.id, reason='excluded_for_layout')
                continue
            if m.header.frame_id != "odom":
                continue
            try:
                tr = self.tf.lookup_transform("map", "odom", rclpy.time.Time.from_msg(m.header.stamp)).transform
            except TransformException:
                if self.strict_marker_tf:
                    continue
                try:
                    tr = self.tf.lookup_transform("map", "odom", rclpy.time.Time()).transform
                except TransformException:
                    continue
            t, q = tr.translation, tr.rotation
            p = m.pose.position
            xyz = transform_point([p.x, p.y, p.z], [t.x, t.y, t.z], [q.x, q.y, q.z, q.w])
            self._reseed_track(m.id, xyz, m.header.stamp.sec + m.header.stamp.nanosec * 1e-9)
            out = copy.deepcopy(m)
            out.pose.position.x, out.pose.position.y, out.pose.position.z = map(float, xyz)
            try:
                meta = json.loads(m.text)
                if isinstance(meta, dict) and len(meta.get("normal_odom", [])) == 3:
                    meta["normal_odom"] = transform_point(
                        meta["normal_odom"], [0, 0, 0], [q.x, q.y, q.z, q.w]
                    ).tolist()
                    out.text = json.dumps(meta)
            except (TypeError, ValueError):
                pass
            converted.markers.append(out)
        if converted.markers:
            before_confirmed = {mid for mid, tr in self.tracks.items() if tr.get("confirmed")}
            super().observations(converted)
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
        self._tick_beat0 = getattr(self, "exec_beat", -1.0)
        self._tick_stall_logged = False
        try:
            self._tick_once()
        finally:
            self._tick_beat0 = None

    def _tick_once(self):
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
            if getattr(self, "tiers", None):
                self.tiers.tick(self, self.now()-self.started)
            self._check_goal_request()
            handoff = getattr(self, 'follow_path_handoff', None)
            if handoff is not None and self.now() - self.started < self.limit and handoff.wait():
                return
            if (getattr(self,'arrival_enabled',False) and self.goal and self.action_kind=='arrival_face'
                    and not self.cancel_requested and self._arrival_priority()): self.cancel()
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
        if transit is not None and transit.look and transit.tick(self, self.now()):
            return
        if self.abeam_glance and self.started is not None and not self.finished:
            import abeam
            if abeam.tick(self,self.now()): return
        if self.sweep_queue and not (self.goal or self.pending or self.finished or self.rec):
            # Never bypass mission deadline, completion or a fresh marker inspection.
            now = self.now()
            if (self.started is None or now-self.started >= self.limit or
                sum(t['confirmed'] for t in self.tracks.values()) >= self.target_count or
                any(not t['confirmed'] and t['stamps'] and now-t['stamps'][-1]<2 for t in self.tracks.values())):
                self.sweep_queue.clear()
            elif now < self.observe_until:
                return
            else:
                leg = self.sweep_queue.pop(0)
                kind, p = leg[:2]
                try:
                    x,y,h = self._pose()
                except TransformException:
                    self.sweep_queue.clear()
                else:
                    if kind == 'scan':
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
                            super().navigate(p[:2],p[2],kind)
                        return
                    self.sweep_queue.clear()
        if self.mac_view_goal is not None and self.mac_view_goal.dispatch():
            return
        # Let normal marker inspection and navigation timeouts preempt the leg first.
        self._idle_plan_empty = False
        super().tick()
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
            self._guard_at = time.monotonic()
            self.perimeter_guard_hold = (state.get("estop") is True or state.get("mission_stop") is True
                                         or state.get("docked") is True or state.get("wheels") is False)
        except (TypeError, ValueError):
            pass

    def _watch_dead_end(self):
        """Record breadcrumbs, detect a dead end; True while a recovery is running."""
        now = self.now()
        try:
            pose = self._pose()
        except TransformException:
            self._reset_idle_evidence()
            return now < self.started + self.limit and (self.rec is not None or
                getattr(self, '_unlocated_bump', None) is not None or getattr(self, '_bumper_cancel_hold', False))
        escape = getattr(self, 'bumper_escape', None)
        if escape:
            escape.update(pose)
            if self._unlocated_bump is not None and now < self.started + self.limit:
                msg, self._unlocated_bump = self._unlocated_bump, None
                self.last_bump = now
                self._record_bump(msg, pose, now)
            if self._bumper_cancel_hold and now < self.started + self.limit:
                if self.goal or self.pending:
                    return True
                self._bumper_cancel_hold = False
            if self.rec is None and self._bumper_pressed(now) and now < self.started + self.limit:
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
            if why and self.recoveries < self.max_recoveries and self.trail.length() >= 0.3:
                self._start_recovery(why, pose, now)
            elif why:
                self.stuck.reset(pose[:2], now)
            if self.rec is None:
                self._watch_progress(pose, now)
                self._watch_idle(pose, now)
        if self.rec is None and self.instant_aborts >= 2 and self.unblocks < 6 and self.retrace_enabled:
            self.instant_aborts = 0
            self._trim_virtual_near_robot(pose)
            self._start_recovery("start_blocked", pose, now)
        elif self.rec is None and self.instant_aborts >= 2:
            self.instant_aborts = 0
            self._trim_virtual_near_robot(pose)
        if self.rec is not None:
            if now - self.started >= self.limit:
                self._end_recovery("time_limit", pose, now)
                return False
            if now - self.last_status > 2:
                self.report()
                self.last_status = now
            return True
        return False

    def _start_recovery(self, why, pose, now):
        self._reset_idle_evidence()
        if getattr(self, 'transit', None) is not None:
            self.transit.finish(self, self.now(), 'recovery')
        if getattr(self, 'weak_holder', None) is not None:
            self.weak_holder.finish(self.now(), 'recovery')
        self._end_furniture_dwell("recovery")
        self._end_perimeter_dwell(now, "recovery")
        self.sweep_queue.clear()
        if why == "bump":
            self.bump_recoveries += 1
        elif why == "start_blocked":
            self.unblocks += 1
        else:
            self.recoveries += 1
        if (self.goal or self.pending) and not self.cancel_requested:
            self.cancel()
        wps = self.trail.back(pose[:2], self.reverse_max)
        self.rec = dict(phase="reverse" if wps else "retrace", why=why, t0=now, wps=wps, i=0,
                        start=pose[:2], last_xy=pose[:2], last_yaw=pose[2], last_move=now, phase_t=now, sent=False)
        if why not in ("bump", "start_blocked") and self.blocked.add(pose[:2], "stuck", "stuck"):
            self._publish_blocked()
        self.event("recovery_start", why=why, n=self.recoveries + self.bump_recoveries + self.unblocks,
                   x=pose[0], y=pose[1],
                   reverse_waypoints=len(wps), trail_m=round(self.trail.length(), 2), radial=self.guard_radial)

    def _on_reverse_veto(self, stamp):
        # A queued stop from a previous recovery must not cancel this attempt.
        r = self.rec
        ns = stamp.sec * 1_000_000_000 + stamp.nanosec
        if (r and r["phase"] == "reverse" and "first_reverse_ns" in r
                and r["first_reverse_ns"] <= ns <= r["last_reverse_ns"]):
            r["sweep_veto"] = True

    def _send_recovery(self, v=0.0, w=0.0):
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
            backup_limited = ((now - getattr(self, "_backup_limited_at", -math.inf)) <= 1.0
                              and (now - r["last_move"]) > 0.4)
            done = (r["i"] >= len(wps) or now - r["phase_t"] > 30.0 or now - r["last_move"] > 2.5
                    or backup_limited or (moved >= 0.30 and roomy))
            if not done:
                tight = self.guard_radial is not None and self.guard_radial < 0.30
                vmax = 0.08 if self.fast_escape and roomy else 0.06
                waypoint = wps[r["i"]]
                v, w = (-0.06, 0.0) if tight else reverse_command(pose, waypoint, v_max=vmax)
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
        # phase "retrace": Nav2 forward to a breadcrumb further back
        if not r["sent"]:
            if self.goal or self.pending:          # old goal still cancelling
                if now - r["phase_t"] > 6.0:
                    self._end_recovery("old_goal_not_cancelled", pose, now)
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
            elif escape and escape.hits and self.map_msg is not None and self.reposition_turn_radius > 0:
                spot = self._reposition_spot(np.asarray(pose[:2]), *self.grid_info(), lo=.45)
                if spot is None:
                    self._end_recovery("no_clear_departure", pose, now)
                    return
                target, clearance = spot
                r["target_source"] = "reposition"
                self.event("bumper_escape_waypoint", xy=list(map(float, target)), clearance_m=round(clearance, 2))
            else:
                self._end_recovery("no_trail_to_retrace", pose, now)
                return
            r["target"] = (float(target[0]), float(target[1]))
            self.navigate(target, math.atan2(target[1] - r["start"][1], target[0] - r["start"][0]), "recovery",
                          position_only=bool(escape and escape.hits))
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
        self._end_recovery("retraced" if r.get("nav_status") == 4 else f"nav_status_{r.get('nav_status')}", pose, now)

    def _end_recovery(self, outcome, pose, now):
        r, self.rec = self.rec, None
        self._send_recovery()
        self.stuck.reset(pose[:2], now)
        self.observe_until = now + 0.5
        self.event("recovery_end", outcome=outcome, moved_m=round(math.dist(pose[:2], r["start"]), 2),
                   sec=round(now - r["t0"], 1), radial=self.guard_radial)

    def finish(self, reason):
        if getattr(self, 'transit', None) is not None:
            self.transit.finish(self, self.now(), 'mission_end')
        if getattr(self, 'weak_holder', None) is not None:
            self.weak_holder.finish(self.now(), 'mission_end')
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
                pass
            self.event("demo_metrics", depth_frames_skipped_blur=self.depth_skipped_blur,
                       depth_frames_skipped_stale=getattr(self, "depth_skipped_stale", 0),
                       local_views=sum(1 for e in self.events if e.get("event") == "local_view"),
                       blocked_zones=len(self.blocked.zones), skipped_candidates=self.blocked.skipped,
                       scan_angular=self.scan_w, blur_angular=self.blur_w, camera_seen_range=self.seen_range, seen_min_edge_px=self.seen_edge,
                       scan_goal_clearance=self.scan_clearance, virtual_goal_clearance=self.virtual_clearance,
                       view_rules=self.view_rules, seen_min_distance_m=round(self.seen_min_distance(), 2),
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
                       bump_walls=self.bump_walls.as_list() if self.bump_walls else [])
        if getattr(self, "hang_after", 0) > 0:
            faulthandler.cancel_dump_traceback_later()
        super().finish(reason)

    def destroy_node(self):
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
        return super().destroy_node()

    # --- speed-aware timeouts -----------------------------------------------
    # --- goal request bookkeeping: lost responses, Nav2 outages -----------------------------------
    def _wrap_send(self, client):
        send_before = client.send_goal_async

        def send_goal_async(goal, *args, **kwargs):
            self._reset_idle_evidence()
            fut = send_before(goal, *args, **kwargs)
            self._req_future, self._req_wall, self._req_kind = fut, time.monotonic(), self.action_kind
            if self.near_sector is not None:
                self.near_sector.request(self, client, goal)
            return fut

        client.send_goal_async = send_goal_async

    def _undo_visited(self):
        if self.goal_xy is not None and self.visited and np.allclose(np.asarray(self.visited[-1], float)[:2],
                                                                     self.goal_xy, atol=1e-6):
            self.visited.pop()

    def accepted(self, future):
        if future in self._abandoned:
            self._abandoned.discard(future)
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
        super().accepted(future)
        if handle is None or not handle.accepted:
            self.pulls.active = None
            self._surface_route_result("request_error" if handle is None else "rejected")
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
        self.need_scan = False
        self.sweep_queue.clear()
        self.step_left = 0.0
        self.sweep_initial = False
        self.event('scan_deferred', reason='pre_spin_turn_clearance', kind='scan')
        if self.scan_repositions < self.repos_max and not (self.goal or self.pending):
            self._scan_reposition()
        return True

    def _sector_turn(self, delta):
        if abs(delta) >= .07 and self._defer_blocked_scan():
            return
        if abs(delta)<.07:
            self.need_scan = False
            self.observe_until = self.now()+self.scan_dwell
            return
        goal = Spin.Goal()
        goal.target_yaw = float(delta)
        goal.time_allowance.sec = int(max(8, math.ceil(abs(delta)/max(.1,self.scan_w)*1.6+6)))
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
                hs = sweep.headings(angles,h,half)
                seq = None
                if self.near_sector is not None:
                    hs, seq = self.near_sector.choose(self, grid, (x,y), h, half, angles, hs, 'sector')
                memory = getattr(self, 'visits', None)
                if memory is not None and hs:
                    requested = len(hs)
                    hs = memory.fresh_headings((x, y), hs, half, self.now())[:1]
                    if len(hs) < requested:
                        self.event('scan_limited', requested=requested, kept=len(hs), xy=[x, y])
                self.scan_is_full = False
                if not hs:
                    self.need_scan = False
                    self.observed.append(np.array([x,y]))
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
            goal.target_yaw = float(self.step_sign * self.scan_step)
        if client is self.spin and kind not in ('transit_surface_glance', 'weak_visual_cue'):
            need = abs(goal.target_yaw) / max(self.scan_w, 0.1) * 1.6 + 6.0
            goal.time_allowance.sec = int(max(goal.time_allowance.sec, math.ceil(need)))
        elif client is self.nav:
            timeout *= max(1.0, ISAAC_PLANNING_SPEED / self.travel_speed)
            if self.surface_route is not None and self.surface_route.active is not None:
                view = self.surface_route.active
                available = self.limit - (self.now() - self.started)
                timeout = max(1., min(timeout, view.seconds + 6., available))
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
        super().send(client, goal, kind, timeout)


def main():
    from rclpy.executors import ExternalShutdownException

    rclpy.init()
    node = DemoAutopilot()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        if rclpy.ok() and node.started is not None:
            node.finish("interrupted")
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
