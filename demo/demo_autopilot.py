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
    zones and rescan (at most `idle_escape_max` times). SIL: an enclosed start
    looped on scan_skipped 233 times.
"""

import copy
import faulthandler
import json
import math
import os
import sys
import time

import autopilot_package.autopilot as v13
import cv2
import numpy as np
import rclpy
from autopilot_package.autopilot import Autopilot
from osp_tb4.core import cells_to_world, geodesic_field, safe_grid, transform_point, world_to_cell
from geometry_msgs.msg import TwistStamped
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2
from std_msgs.msg import Header
from nav_msgs.msg import OccupancyGrid, Odometry
from nav2_msgs.action import Spin
from rclpy.clock import Clock, ClockType
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from std_msgs.msg import String
from tf2_ros import TransformException
from visualization_msgs.msg import Marker, MarkerArray

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from blocked_zones import BlockedZones  # noqa: E402
from camera_framing import CAM_Z, MAX_STANDOFF, framed_standoff, framing_distance  # noqa: E402
from raised_surfaces import RaisedLayer  # noqa: E402
from view_incidence import ViewIncidence  # noqa: E402
from bump_walls import BumpWalls  # noqa: E402
from local_views import (camera_view_goals, coverage_view_goals, frontier_goals_outside,  # noqa: E402
                         local_camera_views, marker_pull_goal)
from retrace import StuckMonitor, Trail, reverse_command  # noqa: E402
from prior_room import PriorRoom  # noqa: E402

NAV_KINDS = ("explore", "coverage", "structure_view")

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


class DemoAutopilot(Autopilot):
    def __init__(self):
        super().__init__()
        self.travel_speed = float(self.declare_parameter("travel_speed", 0.15).value)
        self.max_w = float(self.declare_parameter("max_angular", 0.5).value)
        self.origin_checked = False
        self.scan_w = float(self.declare_parameter("scan_angular", 0.0).value) or self.max_w
        self.blur_w = float(self.declare_parameter("blur_angular", 0.35).value)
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
        self.raised = RaisedLayer(max_range=self.raised_range) if self.raised_range > 0 else None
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
                if len(points) and self._seen_cam_xy is not None and self.incidence.min_edge_px > 0:
                    points = points[self.incidence.keep(points[:, :2], self._seen_cam_xy)]
                    dmin = self.seen_min_distance()
                    if len(points) and dmin > 0:
                        cx, cy = self._seen_cam_xy
                        points = points[np.hypot(points[:, 0] - cx, points[:, 1] - cy) >= dmin]
                if getattr(self, "face_bins", 0) > 0 and len(points):
                    self._face_observe(points, self._seen_cam_xy if self.incidence.min_edge_px > 0 else None)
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
        self.global_after = float(self.declare_parameter("global_view_after", 90.0).value)
        # 0 = off: no gain in the SIL field replica (A 2,2,2 / D 3,2 / E 3 vs 2,2,3 / 2,3 / 3,3 without)
        self.global_every = int(self.declare_parameter("global_view_every", 0).value)
        self.global_min_gain = int(self.declare_parameter("global_view_min_gain", 15).value)
        self.frontier_streak, self.global_choice = 0, None
        self.blocked = BlockedZones(float(self.declare_parameter("blocked_zone_radius", 2.5).value),
                                    float(self.declare_parameter("blocked_zone_timeout_radius", 1.0).value))
        self.goal_start_xy = None
        self.goal_xy = None
        self.local_choice = None
        self.local_streak = 0
        self.odom_w, self.odom_wall = 0.0, -1.0
        self.depth_skipped_blur = 0
        self.create_subscription(Odometry, "/odom", self._on_odom, qos_profile_sensor_data)
        latch = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                           durability=DurabilityPolicy.TRANSIENT_LOCAL)
        # dead-end recovery
        self.retrace_enabled = bool(self.declare_parameter("retrace_enabled", True).value)
        self.reverse_max = float(self.declare_parameter("retrace_reverse_max", 1.2).value)
        self.retrace_distance = float(self.declare_parameter("retrace_distance", 1.5).value)
        self.max_recoveries = int(self.declare_parameter("retrace_max", 4).value)
        self.force_recovery_at = float(self.declare_parameter("debug_force_recovery_at", -1.0).value)
        self.trail = Trail(0.15)
        self.stuck = StuckMonitor(0.30, 2, float(self.declare_parameter("stuck_no_progress_sec", 40.0).value))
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
        self.face_bins = max(int(self.declare_parameter("seen_face_bins", 0).value), 0)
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
        self.create_subscription(OccupancyGrid, "/local_costmap/costmap", self._on_local_costmap, 1)
        self.progress_timeout = float(self.declare_parameter("progress_timeout", 30.0).value)
        self.progress_gain = float(self.declare_parameter("progress_min_gain", 0.25).value)
        self.prog_best, self.prog_t, self.prog_cancelled, self.no_progress = None, None, False, 0
        self.idle_sec = float(self.declare_parameter("idle_escape_sec", 30.0).value)
        self.idle_max = int(self.declare_parameter("idle_escape_max", 4).value)
        self.last_nav, self.idle_escapes = None, 0
        self.virtual = bool(self.declare_parameter("virtual_obstacles", True).value)
        self.bumps, self.last_bump = [], -100.0
        self.room_ring_pts = []
        self.virtual_pub = self.create_publisher(PointCloud2, "/demo/virtual_obstacles", 1)
        self.create_timer(1.0, self._publish_virtual, clock=Clock(clock_type=ClockType.STEADY_TIME))
        try:
            from irobot_create_msgs.msg import HazardDetectionVector
            self.create_subscription(HazardDetectionVector, "/hazard_detection", self._on_hazard, qos_profile_sensor_data)
        except ImportError:
            pass
        self.scan_mode = str(self.declare_parameter("scan_mode", "stepped").value)
        self.scan_step = float(self.declare_parameter("scan_step", 0.9).value)
        self.scan_dwell = float(self.declare_parameter("scan_dwell", 0.8).value)
        self.step_left, self.step_timer, self.step_sign = 0.0, None, 1.0
        self.create_subscription(String, "/demo/prior_room", self._on_prior_room, latch)
        self.pull_count, self.pull_choice = {}, None
        self.recovery_pub = self.create_publisher(TwistStamped, "/demo/recovery_cmd", 10)
        self.guard_radial = None
        self.create_subscription(String, "/demo/guard_state", self._on_guard, latch)
        self.create_timer(0.1, self._recovery_tick, clock=Clock(clock_type=ClockType.STEADY_TIME))
        self.blocked_pub = self.create_publisher(String, "/demo/blocked_zones", latch)
        self.blocked_viz = self.create_publisher(MarkerArray, "/demo/blocked_zones_markers", latch)
        self._install_candidate_filter()
        self._publish_blocked()   # clear zones left on the dashboard by a previous run

    # --- run-local blocked zones --------------------------------------------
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
            if self._prefilter_active():
                out = self._eligible_first(lambda elig: coverage_view_goals(
                    grid, res, origin, robot, observed, attempted, eligible=elig), grid, res, origin)
            else:
                out = coverage(grid, res, origin, robot, observed, attempted)
            return self._in_room(self.blocked.filter(out))

        def viewpoint_goals(grid, res, origin, robot, attempted=()):
            if self._prefilter_active():
                out = self._eligible_first(lambda elig: camera_view_goals(
                    self.visibility, grid, res, origin, robot, attempted, eligible=elig), grid, res, origin)
            else:
                out = viewpoints(grid, res, origin, robot, attempted)
            return self._off_raised(self._in_room(self.blocked.filter(out)))

        v13.coverage_goals = lambda *a, **k: coverage_goals(*a, **k)
        self.visibility.goals = lambda *a, **k: viewpoint_goals(*a, **k)

    def _prefilter_active(self):
        if self.goal_prefilter == "all":
            return True
        return self.goal_prefilter == "restricted" and self._restricting()

    def _eligible_first(self, plan, grid, res, origin):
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
        a, b = np.zeros(len(r)), np.zeros(len(r))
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
        mask = self._goal_mask(pts, grid, res, origin, max(self.scan_clearance, 0.45),
                               max(self.virtual_clearance, 0.45), soft=True)
        if not mask.any():
            return None
        pts, d = pts[mask], d[mask]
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
        self.repos_from.append(here)
        grid, res, origin = self.grid_info()
        spot = self._reposition_spot(here, grid, res, origin)
        if spot is None:
            self.event("scan_reposition_none", x=float(here[0]), y=float(here[1]))
            return
        xy, clr = spot
        self.scan_repositions += 1
        self.event("scan_reposition", n=self.scan_repositions, x=float(xy[0]), y=float(xy[1]),
                   from_x=float(here[0]), from_y=float(here[1]), clearance_m=round(clr, 2),
                   here_clearance_m=round(float(self._clearance_at(here[None], grid, res, origin)[0]), 2))
        self.visited.append(np.asarray(xy, float))
        self.navigate(xy, pose[2], "coverage")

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
        return (self.room_reg is not None or self._zone_waiting()
                or bool(self.bump_walls and self.bump_walls.walls))

    def _allowed(self, points):
        pts = np.atleast_2d(np.asarray(points, float))
        if self._zone_waiting():
            if not self._zone_wait_logged and self.started is not None:
                self._zone_wait_logged = True
                self.event("zone_waiting_for_lock", prelock_radius_m=self.zone_prelock)
            return np.hypot(pts[:, 0], pts[:, 1]) <= self.zone_prelock    # map origin = start pose
        ok = np.ones(len(pts), bool)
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
    def _frontier_then_local(self, grid, res, origin, robot, visited=()):
        points = frontier_goals_outside(self.blocked.zones, grid, res, origin, robot, visited,
                                        allowed=self._allowed if self._restricting() else None)
        self.local_choice = self.pull_choice = self.global_choice = None
        pull = self._marker_pull(grid, res, origin, robot)
        if pull is not None:
            self.pull_choice = pull
            return [pull[1]] + list(points)
        if (points and self.global_every > 0 and self.frontier_streak >= self.global_every
                and self.started is not None and self.now() - self.started >= self.global_after):
            views = self.measured("global_view_planning", lambda: local_camera_views(
                self.visibility, grid, res, origin, robot, visited, max_path=1e9,
                min_gain=self.global_min_gain, limit=8, eligible=self._view_eligible(grid, res, origin)))
            views = [v for v in views if not self.blocked.blocks(v[1]) and self._allowed(v[1])[0]]
            views = self._off_raised(views, key=lambda v: v[1])
            if views:
                score, xy, path_m, gain = views[0]
                self.global_choice = (xy, path_m, gain)
                return [xy] + list(points)
        if self.local_radius <= 0 or (points and self.local_streak >= self.local_max_streak):
            return points
        views = self.measured("local_view_planning", lambda: local_camera_views(
            self.visibility, grid, res, origin, robot, visited, max_path=self.local_radius,
            min_gain=self.local_min_gain, eligible=self._view_eligible(grid, res, origin)))
        views = [v for v in views if not self.blocked.blocks(v[1]) and self._allowed(v[1])[0]]
        views = self._off_raised(views, key=lambda v: v[1])
        if not views:
            return points
        score, xy, path_m, gain = views[0]
        self.local_choice = (xy, path_m, gain)
        return [xy] + list(points)

    def _marker_pull(self, grid, res, origin, robot):
        if not self.marker_pull:
            return None
        for mid, track in sorted(self.tracks.items()):
            if track["confirmed"] or self.pull_count.get(mid, 0) >= 2 or mid in self.too_high_skip:
                continue
            try:
                target = np.asarray(self.tf_point(self.point_estimate(track)))[:2]
            except TransformException:
                continue
            goal = self.measured("marker_pull_planning", lambda: marker_pull_goal(
                grid, res, origin, robot, target,
                blocked=lambda xy: self.blocked.blocks(xy) or not self._allowed(xy)[0]))
            if goal is not None:
                return mid, goal[0], goal[1], float(np.linalg.norm(np.asarray(robot) - target))
        return None

    def camera_info(self, msg):
        super().camera_info(msg)
        self.camera_height_px = int(msg.height) or None
        self.camera_width_px = int(msg.width) or None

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
        if self.incidence.min_edge_px <= 0 or self.seen_min_param == 0:
            return 0.0
        if self.seen_min_param > 0:
            return self.seen_min_param
        k = self.camera_k
        fy, cy = (float(k[1, 1]), float(k[1, 2])) if k is not None else (509.28, 193.78)
        img_h = float(self.camera_height_px or 2 * cy) if k is not None else 360.0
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
        if not self.real_framing:
            return position, normal, standoff, bearing
        size = float(np.median(track["sizes"])) if track["sizes"] else 0.0
        new, too_high = framed_standoff(standoff, float(position[2]), size, self.camera_k, self.camera_height_px)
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

    def navigate(self, xy, yaw, kind):
        if self._strike_at is not None:
            self._evaluate_strikes()          # robot is still at the pose of the last scan
        if (kind == "structure_view" and self.blocked.blocks(xy)) or \
                (kind in ("structure_view", "approach") and not self._allowed(xy)[0]):
            # v13 queues structure views / marker approach points without the candidate filters;
            # SIL start A drove into the mirror for a structure view behind it.
            self.event("goal_skipped", kind=kind, x=float(xy[0]), y=float(xy[1]))
            return
        self.goal_xy = (float(xy[0]), float(xy[1]))
        self.prog_best, self.prog_t, self.prog_cancelled = None, None, False
        self.last_nav = self.now()
        try:
            self.goal_start_xy = self._pose()[:2]
        except TransformException:
            self.goal_start_xy = None
        if kind == "explore" and self.pull_choice is not None and np.allclose(self.pull_choice[1], xy):
            mid, goal, left, before = self.pull_choice
            self.pull_choice = None
            self.pull_count[mid] = self.pull_count.get(mid, 0) + 1
            self.event("marker_pull", id=mid, x=self.goal_xy[0], y=self.goal_xy[1], marker_dist_before=round(before, 2),
                       marker_dist_after=round(left, 2), pull=self.pull_count[mid])
            super().navigate(xy, yaw, "coverage")
            return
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
        super().navigate(xy, yaw, kind)

    # --- bumps and virtual obstacles ------------------------------------------
    def _on_hazard(self, msg):
        if self.started is None or self.finished or not self.virtual:
            return
        if not any(int(d.type) == 1 for d in msg.detections):          # BUMP
            return
        now = self.now()
        if now - self.last_bump < 1.5:
            return
        self.last_bump = now
        try:
            x, y, yaw = self._pose()
        except TransformException:
            return
        front = None
        try:
            front = json.loads(self.guard_state_raw).get("front") if getattr(self, "guard_state_raw", None) else None
        except (TypeError, ValueError):
            front = None
        c, s_ = math.cos(yaw), math.sin(yaw)
        hit = (x + 0.22 * c, y + 0.22 * s_)
        # LiDAR said the way ahead was open: treat it as a planar invisible wall (mirror/glass).
        half = 0.6 if (front is None or front > 0.6) else 0.15
        seg = [(hit[0] - k * s_, hit[1] + k * c) for k in np.arange(-half, half + 1e-6, 0.05)]
        self.bumps.append(seg)
        self.event("bump", x=hit[0], y=hit[1], lidar_front=front, wall_half_m=half)
        if half > 0.3 and self.bump_walls is not None:
            wall = self.bump_walls.add(hit, yaw, occupied=self._occupied, trail=list(self.trail.points),
                                       solid=lambda p: self._occupied(p, outside=False))
            if wall is not None:
                self.event("bump_wall", p0=[round(float(v), 2) for v in wall["p0"]],
                           p1=[round(float(v), 2) for v in wall["p1"]], length_m=round(wall["length"], 2),
                           members=wall["members"])
        if self.goal_xy is not None and self.rec is None:
            gx, gy = self.goal_xy
            if (gx - x) * c + (gy - y) * s_ > 0.3:            # goal lies beyond the bump
                r = self.blocked.add(self.goal_xy, "bumped", self.action_kind or "explore",
                                     trail=list(self.trail.points))
                if r:
                    self.event("blocked_zone", x=gx, y=gy, reason="bumped", kind=self.action_kind, radius_m=r)
                    self._publish_blocked()
        self._publish_virtual()
        if self.retrace_enabled and self.rec is None and self.bump_recoveries < 8:
            self._start_recovery("bump", (x, y, yaw), now)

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

    def _publish_virtual(self):
        if not self.virtual:
            return
        pts = [(float(p[0]), float(p[1]), 0.1) for seg in self.bumps for p in seg]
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
        d = math.dist(pose[:2], self.goal_xy)
        if self.prog_best is None or d < self.prog_best - self.progress_gain:
            self.prog_best, self.prog_t = d, now
            return
        if d > 0.6 and now - self.prog_t > self.progress_timeout:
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

    def _watch_idle(self, pose, now):
        if self.idle_sec <= 0 or self.idle_escapes >= self.idle_max:
            return
        if self.last_nav is None or self.goal or self.pending:
            self.last_nav = now
            return
        if now - self.last_nav < self.idle_sec:
            return
        self.idle_escapes += 1
        self.last_nav = now
        n = self.idle_escapes
        if n == 2 and self.retrace_enabled and self.trail.length() >= 0.3:
            self.event("idle_escape", n=n, step="retrace")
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
    def _on_odom(self, msg):
        self.odom_w, self.odom_wall = float(msg.twist.twist.angular.z), time.monotonic()

    def _observe_raised(self, msg):
        """Depth points 0.30-1.00 m high up to raised_view_range into the raised layer (every 0.4 s)."""
        ts = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if self.raised is None or self.camera_k is None or ts - self.last_raised_depth < 0.4 or self.finished:
            return
        self.last_raised_depth = ts
        try:
            tr = self.tf.lookup_transform("map", msg.header.frame_id, rclpy.time.Time.from_msg(msg.header.stamp)).transform
        except TransformException:
            return
        depth = self.bridge.imgmsg_to_cv2(msg, desired_encoding="passthrough")
        if msg.encoding == "16UC1":
            depth = depth.astype(np.float32) * 0.001
        elif msg.encoding != "32FC1":
            return
        stride = max(12, round(depth.shape[1] / 640 * 12))
        row, col = np.mgrid[stride // 2:depth.shape[0]:stride, stride // 2:depth.shape[1]:stride]
        z = depth[row, col]
        valid = np.isfinite(z) & (z > 0.2) & (z < self.raised_range)
        k = self.camera_k
        pts = np.column_stack(((col[valid] - k[0, 2]) * z[valid] / k[0, 0],
                               (row[valid] - k[1, 2]) * z[valid] / k[1, 1], z[valid]))
        t, q = tr.translation, tr.rotation
        pts = transform_point(pts, [t.x, t.y, t.z], [q.x, q.y, q.z, q.w])
        self.raised.add(pts, camera_xy=(t.x, t.y))

    def observe_depth(self, msg):
        fresh = time.monotonic() - self.odom_wall < 0.5
        if self.blur_w > 0 and fresh and abs(self.odom_w) > self.blur_w:
            self.depth_skipped_blur += 1
            return
        try:
            self._observe_raised(msg)
        except Exception as exc:  # noqa: BLE001 - the raised layer must never stop the depth/seen path
            self.get_logger().warn(f"raised layer skipped: {exc}", throttle_duration_sec=10.0)
        if self.incidence.min_edge_px > 0:
            self._seen_cam_xy = None
            if self.camera_k is not None:
                self.incidence.set_fx(float(self.camera_k[0, 0]))
            try:
                tr = self.tf.lookup_transform("map", msg.header.frame_id,
                                              rclpy.time.Time.from_msg(msg.header.stamp)).transform
                self._seen_cam_xy = (tr.translation.x, tr.translation.y)
            except (TransformException, AttributeError):
                pass        # no camera position: observe_readable keeps the v13 rule for this frame
        planner_range = self.visibility.max_range
        still = fresh and abs(self.odom_w) < self.still_w
        self.visibility.max_range = planner_range if still else self.moving_range
        try:
            super().observe_depth(msg)
        finally:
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
            status = future.result().status
        except Exception:
            status = -1
        kind, elapsed = self.action_kind, self.now() - self.action_start
        reason = BlockedZones.is_failure(kind, status, elapsed, self.action_timeout)
        if kind == "recovery" and self.rec is not None:
            self.rec["nav_status"] = status
        if self.prog_cancelled and kind in NAV_KINDS:
            reason = None          # already blocked by _watch_progress
        try:
            moved_now = math.dist(self._pose()[:2], self.goal_start_xy) if self.goal_start_xy else 1.0
        except TransformException:
            moved_now = 1.0
        if kind in NAV_KINDS and status == 6 and elapsed < 4.0 and moved_now < 0.05 and not self.finished:
            # Aborted at once without moving: the robot's own spot is the problem (inside lethal
            # cost, e.g. next to a virtual wall), not the goal. No zone; back off after 2 in a row.
            reason = None
            self.instant_aborts += 1
            self.event("instant_abort", n=self.instant_aborts, x=self.goal_xy[0] if self.goal_xy else None,
                       y=self.goal_xy[1] if self.goal_xy else None)
        elif status == 4 or moved_now >= 0.1:
            self.instant_aborts = 0
        if reason and self.goal_xy is not None and not self.finished:
            self.stuck.failed()
            try:
                moved = math.dist(self._pose()[:2], self.goal_start_xy) if self.goal_start_xy else 0.0
            except TransformException:
                moved = 0.0
            radius = self.blocked.add(self.goal_xy, reason, kind, trail=list(self.trail.points),
                                      progressed=moved >= 0.3)
            self.event("blocked_zone" if radius else "blocked_zone_skipped", x=self.goal_xy[0], y=self.goal_xy[1],
                       reason=reason, kind=kind, elapsed_sec=round(elapsed, 1), moved_m=round(moved, 2),
                       radius_m=radius)
            if radius:
                self._publish_blocked()
        super().result(future)
        if kind == "scan" and status == 4 and self.strike_limit > 0 and not self.finished:
            try:
                self._strike_at = np.asarray(self.robot(), float).copy()
            except TransformException:
                pass
        if kind == "scan" and status == 6 and not self.finished:
            self._save_scan_abort()
        if (kind == "scan" and status == 6 and not self.finished and self.rec is None
                and self.scan_repositions < self.repos_max and not (self.goal or self.pending)):
            self._scan_reposition()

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
        (self.out / "blocked_zones.json").write_text(json.dumps(data, indent=2))

    # --- marker tracks in the map frame -------------------------------------
    def tf_point(self, xyz, source="odom", target="map"):
        # The parent treats track coordinates as 'odom'. Here they are already
        # in 'map', so 'odom' maps to 'map' for every track-related call.
        source = "map" if source == "odom" else source
        target = "map" if target == "odom" else target
        if source == target:
            return np.asarray(xyz, dtype=float)
        return super().tf_point(xyz, source, target)

    def observations(self, msg):
        if self.finished or self.started is None:
            return
        converted = MarkerArray()
        for m in msg.markers:
            if m.header.frame_id != "odom":
                continue
            try:
                tr = self.tf.lookup_transform("map", "odom", rclpy.time.Time.from_msg(m.header.stamp)).transform
            except TransformException:
                try:
                    tr = self.tf.lookup_transform("map", "odom", rclpy.time.Time()).transform
                except TransformException:
                    continue
            t, q = tr.translation, tr.rotation
            p = m.pose.position
            xyz = transform_point([p.x, p.y, p.z], [t.x, t.y, t.z], [q.x, q.y, q.z, q.w])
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
            super().observations(converted)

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

    def tick(self):
        # Hang watchdog: if the executor stops calling tick() for `hang_dump_after` s, write every
        # thread's stack to hang_traceback.txt in the run dir (C-level timer, no effect otherwise).
        if self.hang_after > 0:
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
        if self.started is not None and not self.finished:
            self._check_goal_request()
            if self._watch_dead_end():
                return          # recovery owns the robot; v13 planning pauses
            if self.now() - self.started < self.limit and self._nav_unavailable():
                return          # Nav2 is being reset: wait (v13 checks the time limit itself)
        super().tick()

    # --- dead-end recovery: retrace the way in ---------------------------------
    def _pose(self):
        tr = self.tf.lookup_transform("map", "base_link", rclpy.time.Time()).transform
        return tr.translation.x, tr.translation.y, _yaw_from_quat(tr.rotation)

    def _on_guard(self, msg):
        self.guard_state_raw = msg.data
        try:
            self.guard_radial = json.loads(msg.data).get("radial")
        except (TypeError, ValueError):
            pass

    def _watch_dead_end(self):
        """Record breadcrumbs, detect a dead end; True while a recovery is running."""
        now = self.now()
        try:
            pose = self._pose()
        except TransformException:
            return self.rec is not None
        if self.rec is None:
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
        if why == "bump":
            self.bump_recoveries += 1
        elif why == "start_blocked":
            self.unblocks += 1
        else:
            self.recoveries += 1
        if self.goal or self.pending:
            self.cancel()
        wps = self.trail.back(pose[:2], self.reverse_max)
        self.rec = dict(phase="reverse" if wps else "retrace", why=why, t0=now, wps=wps, i=0,
                        start=pose[:2], last_xy=pose[:2], last_yaw=pose[2], last_move=now, phase_t=now, sent=False)
        self.blocked.add(pose[:2], "stuck", "stuck")
        self._publish_blocked()
        self.event("recovery_start", why=why, n=self.recoveries + self.bump_recoveries + self.unblocks,
                   x=pose[0], y=pose[1],
                   reverse_waypoints=len(wps), trail_m=round(self.trail.length(), 2), radial=self.guard_radial)

    def _send_recovery(self, v=0.0, w=0.0):
        m = TwistStamped()
        m.header.stamp = self.get_clock().now().to_msg()
        m.header.frame_id = "base_link"
        m.twist.linear.x, m.twist.angular.z = float(v), float(w)
        self.recovery_pub.publish(m)

    def _recovery_tick(self):
        r = self.rec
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
        # Turning in place to line the rear up with the trail is progress too
        # (run 4: the reverse phase gave up after 5 s while it was still turning).
        if math.dist(pose[:2], r["last_xy"]) > 0.03 or abs(math.remainder(pose[2] - r["last_yaw"], 2 * math.pi)) > 0.1:
            r["last_xy"], r["last_yaw"], r["last_move"] = pose[:2], pose[2], now
        if r["phase"] == "reverse":
            wps = r["wps"]
            while r["i"] < len(wps) and math.dist(pose[:2], wps[r["i"]]) < 0.08:
                r["i"] += 1
            moved = math.dist(pose[:2], r["start"])
            roomy = self.guard_radial is not None and self.guard_radial >= 0.30
            done = (r["i"] >= len(wps) or now - r["phase_t"] > 30.0 or now - r["last_move"] > 6.0
                    or (moved >= 0.30 and roomy))
            if not done:
                tight = self.guard_radial is not None and self.guard_radial < 0.30
                # No room to turn: back straight out the way the robot drove in.
                self._send_recovery(*((-0.06, 0.0) if tight else reverse_command(pose, wps[r["i"]])))
                return
            self._send_recovery()
            self.event("recovery_reversed", moved_m=round(moved, 2), reached=r["i"], of=len(wps),
                       sec=round(now - r["phase_t"], 1), radial=self.guard_radial)
            if r["why"] == "bump" and roomy and moved >= 0.15:
                # Hit an invisible wall in open space: backing off is enough (the wall is now a
                # virtual obstacle). Retracing 1.5 m is for dead ends.
                self._end_recovery("backed_off", pose, now)
                return
            r["phase"], r["phase_t"] = "retrace", now
            return
        # phase "retrace": Nav2 forward to a breadcrumb further back
        if not r["sent"]:
            if self.goal or self.pending:          # old goal still cancelling
                if now - r["phase_t"] > 6.0:
                    self._end_recovery("old_goal_not_cancelled", pose, now)
                return
            back = self.trail.back(pose[:2], self.retrace_distance)
            if not back or math.dist(pose[:2], back[-1]) < 0.5:
                self._end_recovery("no_trail_to_retrace", pose, now)
                return
            target = back[-1]
            self.navigate(target, math.atan2(target[1] - r["start"][1], target[0] - r["start"][0]), "recovery")
            r["sent"] = True
            return
        if self.goal or self.pending:
            if now - self.action_start > self.action_timeout:
                self.cancel()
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
        if not self.finished:
            try:
                (self.out / "trail.json").write_text(json.dumps([list(p) for p in self.trail.points]))
            except OSError:
                pass
            self.event("demo_metrics", depth_frames_skipped_blur=self.depth_skipped_blur,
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
                       bump_walls=self.bump_walls.as_list() if self.bump_walls else [])
        super().finish(reason)

    # --- speed-aware timeouts -----------------------------------------------
    # --- goal request bookkeeping: lost responses, Nav2 outages -----------------------------------
    def _wrap_send(self, client):
        send_before = client.send_goal_async

        def send_goal_async(goal, *args, **kwargs):
            fut = send_before(goal, *args, **kwargs)
            self._req_future, self._req_wall, self._req_kind = fut, time.monotonic(), self.action_kind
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
        waited = time.monotonic() - self._req_wall
        if waited < self.goal_response_timeout:
            return False
        self._abandoned.add(fut)
        self._req_future = None
        self.pending, self.goal = False, None
        self.step_left = 0.0
        self.goals_lost += 1
        if self.action_kind in NAV_KINDS:
            self._undo_visited()
        self.observe_until = self.now() + 1.0
        self.event("goal_response_lost", kind=self._req_kind, waited_s=round(waited, 1))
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
        self.last_nav = self.now()            # an outage is not "nothing to do": no idle escape
        return True

    def send(self, client, goal, kind, timeout=45.0):
        if client is self.spin and kind == "scan" and self.scan_mode == "stepped" \
                and abs(goal.target_yaw) > 1.2 * self.scan_step:
            self.step_sign = 1.0 if goal.target_yaw > 0 else -1.0
            self.step_left = abs(goal.target_yaw) - self.scan_step
            goal.target_yaw = float(self.step_sign * self.scan_step)
        if client is self.spin:
            need = abs(goal.target_yaw) / max(self.scan_w, 0.1) * 1.6 + 6.0
            goal.time_allowance.sec = int(max(goal.time_allowance.sec, math.ceil(need)))
        elif client is self.nav:
            timeout *= max(1.0, ISAAC_PLANNING_SPEED / self.travel_speed)
        super().send(client, goal, kind, timeout)


def main():
    rclpy.init()
    node = DemoAutopilot()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        if rclpy.ok() and node.started is not None:
            node.finish("interrupted")
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
