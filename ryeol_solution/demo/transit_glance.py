"""Bounded side views at actual transit poses. Only Nav2 owns the interrupted leg and Spin."""
import math
import time
from dataclasses import dataclass

import numpy as np
from tf2_ros import TransformException

from abeam import wrap

ACTION = 'transit_surface_glance'
MAX_LOOKS = 5
LOOK_S = 8.0
CANCEL_S = 2.0
TURN_S = 4
HOLD_S = 1.65
COOLDOWN_S = 32.0
RANGE_M = 1.85
HISTORY_S = 120.
# The outer rays estimate the tangent of the first surface on either side of each candidate.
OFFSETS = np.radians(np.arange(-120, 121, 5))


@dataclass
class Look:
    xy: tuple
    heading: float
    start: float
    phase: str = 'cancel'
    settle_started: float = 0.
    held: float = 0.
    frames: int = 0
    stamp: float = -math.inf


class TransitGlance:
    credit_in_motion = False
    look_budget = LOOK_S
    settle_budget = None
    turn_budget = TURN_S
    turn_limit = math.radians(110)
    offsets = OFFSETS
    candidate_turn = math.radians(105)
    probe_interval = 1.2

    def __init__(self):
        self.look = None
        self.attempts = []
        self.seen = {}
        self.last_frame = self.last_probe = self.last_end = -math.inf
        self.plain_leg = False

    def observe(self, points, camera, yaw, stamp, still):
        """Only measured close, centered depth returns credit a surface/view direction."""
        if camera is None or yaw is None or not len(points) or stamp <= self.last_frame:
            return
        self.last_frame = stamp
        if not still and not self.credit_in_motion:
            return
        xy = points[(points[:, 2] >= .15) & (points[:, 2] <= 1.0), :2]
        delta = xy - camera
        axis = np.array([math.cos(yaw), math.sin(yaw)])
        forward = delta @ axis
        keep = ((forward > .35) & (np.linalg.norm(delta, axis=1) <= RANGE_M)
                & (np.abs(delta @ np.array([-axis[1], axis[0]])) <= forward * math.tan(math.radians(20))))
        xy = xy[keep]
        if not len(xy):
            return
        sectors = np.rint(np.arctan2(xy[:, 1]-camera[1], xy[:, 0]-camera[0])/(math.pi/4)) % 8
        keys = np.unique(np.column_stack((np.floor(xy/.30), sectors)).astype(int), axis=0)
        self.record_seen(keys, stamp)
        look = self.look
        if (still and look and look.phase == 'hold' and stamp > max(look.held, look.stamp)
                and np.min(np.linalg.norm(xy-look.xy, axis=1)) <= .30):
            look.frames += 1
            look.stamp = stamp

    def record_seen(self, keys, stamp):
        self.seen.update((tuple(k), stamp) for k in keys)

    def seen_recently(self, cell, sector, now):
        return any(now-self.seen.get((*cell,(sector+k)%8),-math.inf)<HISTORY_S for k in (-1,0,1))

    def worth_turning(self, scene, res, origin, surface):
        return True

    marker_size = .05

    def select(self, scene, res, origin, pose, fx, now):
        return self.rank_surface(scene, res, origin, pose, fx, now)[0]

    def rank_surface(self, scene, res, origin, pose, fx, now):
        """First opaque hit on a known-free ray; adjacent hits estimate local planar incidence."""
        x, y, yaw = pose
        headings = yaw + self.offsets
        steps = np.arange(res/2, RANGE_M, res/2)
        angles = headings-origin[2]
        dx, dy = x-origin[0], y-origin[1]
        c, s = math.cos(origin[2]), math.sin(origin[2])
        col = np.floor((c*dx+s*dy + np.cos(angles)[:, None]*steps)/res).astype(int)
        row = np.floor((-s*dx+c*dy + np.sin(angles)[:, None]*steps)/res).astype(int)
        h,w = scene.shape
        inside = (col>=0)&(col<w)&(row>=0)&(row<h)
        samples = scene[np.clip(row,0,h-1),np.clip(col,0,w-1)]
        stop = ~inside | (samples<0) | (samples>=65)
        first = stop.argmax(axis=1)
        idx = np.arange(len(headings))
        d = steps[first]
        hit = stop.any(axis=1) & inside[idx,first] & (samples[idx,first]>=65)
        direction = np.column_stack((np.cos(headings),np.sin(headings)))
        points = np.array([x,y])+direction*d[:,None]
        tangent = points[2:]-points[:-2]
        length = np.linalg.norm(tangent,axis=1)
        # A frontal continuous patch yields similar ranges and a tangent perpendicular to the ray.
        cosine = np.abs(tangent[:,0]*direction[1:-1,1]-tangent[:,1]*direction[1:-1,0])/np.maximum(length,1e-8)
        edge = fx*self.marker_size*cosine/(d[1:-1]+.06)
        ok = (hit[1:-1]&hit[:-2]&hit[2:]&(length<=.40)&(cosine>=.60)&(d[1:-1]>=.52)
              &(edge>=19)&(np.abs(self.offsets[1:-1])>=math.radians(40))
              &(np.abs(self.offsets[1:-1])<=self.candidate_turn))
        best, score = None, -math.inf
        for j in np.flatnonzero(ok)+1:
            xy=points[j]
            if any(math.dist(xy,p)<.80 and abs(wrap(headings[j]-a))<math.pi/3 for p,a in self.attempts):
                continue
            sector = round(headings[j]/(math.pi/4)) % 8
            cell = tuple(np.floor(xy/.30).astype(int))
            if self.seen_recently(cell, sector, now) or not self.worth_turning(scene, res, origin, xy):
                continue
            # Favor readable frontal patches at modest rotation cost.
            utility = min(edge[j-1],42)/42 + cosine[j-1] - .36*abs(self.offsets[j])
            if utility > score:
                best, score = tuple(map(float,xy)), utility
        return best, score

    def finish(self, n, now, reason):
        look=self.look
        if look is None:
            return
        if n.action_kind==ACTION and (n.goal or n.pending) and not n.cancel_requested:
            n.cancel()
        n.event('transit_glance_end', reason=reason, phase=look.phase, seconds=now-look.start,
                frames=look.frames, surface=list(look.xy))
        self.look=None
        self.last_end=now

    def result(self, n, kind, status, cancelled):
        look=self.look
        if not look:
            return
        now=n.now()
        if look.phase=='cancel' and kind in ('explore','coverage'):
            if status==5 and cancelled:
                look.phase='settle'
                look.settle_started = now
                n._undo_visited()
                n.need_scan=n.force_scan
            else:
                self.finish(n,now,'leg_result')
        elif look.phase=='spin' and kind==ACTION:
            if status==4 and not cancelled:
                look.phase='hold'
                look.held=now
            else:
                self.finish(n,now,'spin_result')

    @staticmethod
    def safe(n, pose, grid, now):
        wall=time.monotonic()
        cost=n.sweep_cost
        if (cost is None or n.perimeter_guard_hold or n.guard_radial is None or not n.guard_radial>=.34
                or wall-getattr(n,'_guard_at',-math.inf)>=1.5 or wall-n.odom_wall>=.5):
            return False
        ts=cost.header.stamp
        if not -.1 <= now-(ts.sec+ts.nanosec*1e-9) <= 3.0:
            return False
        return bool(n._weave_safe(grid,np.array([pose[:2]])))

    @staticmethod
    def priority(n, now):
        return (n.finished or n.rec is not None or n.force_scan or n.pulls.active is not None
                or n.furniture_goal is not None or n.face_goal or n.perimeter_goal is not None
                or sum(t['confirmed'] for t in n.tracks.values())>=n.target_count
                or any(not t['confirmed'] and t['stamps'] and now-t['stamps'][-1]<3.
                       for t in n.tracks.values()))

    def valid_settled_view(self, node, grid, pose, target):
        return True

    def tick(self, n, now):
        look=self.look
        if not look:
            if (not self.plain_leg or not n.goal or n.pending or n.cancel_requested
                    or n.action_kind not in ('explore','coverage') or n.odom_v < .045
                    or now-n.action_start<2. or now-n.action_start+self.look_budget>=n.action_timeout
                    or now-self.last_probe<self.probe_interval or len(self.attempts)>=MAX_LOOKS
                    or now-self.last_end<COOLDOWN_S or now+self.look_budget>=n.started+n.limit):
                return False
            self.last_probe=now
        if (now>=n.started+n.limit or self.priority(n,now) or n.camera_k is None or n.map_msg is None
                or (not look and now-self.last_frame>1.5) or (look and now-look.start>=self.look_budget)):
            self.finish(n,now,'priority_or_deadline')
            return False
        try:
            pose=n._pose()
        except TransformException:
            self.finish(n,now,'pose_unavailable')
            return False
        grid=n.grid_info()
        if (not self.safe(n,pose,grid,now) or not n.spin.server_is_ready()):
            self.finish(n,now,'clearance_or_server')
            return False
        if not look:
            if n.goal_xy is not None and math.dist(pose[:2],n.goal_xy)<.65:
                return False
            scene=n.raised.augment(*grid,key=n.map_version) if n.raised is not None else grid[0]
            xy=self.select(scene,*grid[1:],pose,float(n.camera_k[0,0]),now)
            if xy is None or n._perimeter_focus_ready(now):
                return False
            heading=math.atan2(xy[1]-pose[1],xy[0]-pose[0])
            if abs(wrap(heading-pose[2]))> min(self.turn_limit, n.scan_w*(self.turn_budget-1)):
                return False
            self.attempts.append((xy,heading))
            self.look=Look(xy,heading,now)
            self.plain_leg=False
            n.event('transit_glance_start',surface=list(xy),pose=list(pose),leg=n.action_kind,
                    turn_rad=wrap(heading-pose[2]),attempt=len(self.attempts))
            n.cancel()
            return True
        if look.phase in ('cancel','settle'):
            if self.settle_budget is None:
                timeout = 'cancel_or_settle_timeout' if now-look.start >= CANCEL_S else None
            elif look.phase == 'cancel':
                timeout = 'cancel_timeout' if now-look.start >= CANCEL_S else None
            else:
                timeout = 'settle_timeout' if now-look.settle_started >= self.settle_budget else None
            if timeout:
                self.finish(n, now, timeout)
                return False
            if look.phase=='settle' and not (n.goal or n.pending) and n.odom_v<.035 and abs(n.odom_w)<.12:
                heading=math.atan2(look.xy[1]-pose[1],look.xy[0]-pose[0])
                turn=wrap(heading-pose[2])
                if abs(turn)>min(self.turn_limit,n.scan_w*(self.turn_budget-1)) or n._perimeter_focus_ready(now):
                    self.finish(n,now,'turn_or_marker_priority')
                    return False
                if not self.valid_settled_view(n, grid, pose, look.xy):
                    self.finish(n, now, 'settled_view_occluded')
                    return False
                look.heading=heading
                look.phase='spin'
                from nav2_msgs.action import Spin
                goal=Spin.Goal()
                goal.target_yaw=float(turn)
                goal.time_allowance.sec=self.turn_budget
                n.send(n.spin,goal,ACTION,self.turn_budget)
        elif look.phase=='spin':
            if not (n.goal or n.pending) or now-n.action_start>=self.turn_budget:
                self.finish(n,now,'spin_unavailable_or_timeout')
                return False
        elif look.phase=='hold':
            if abs(wrap(look.heading-pose[2]))>.20 or now-look.held>=HOLD_S or look.frames>=3:
                self.finish(n,now,'observed' if look.frames>=3 else 'hold_ended')
                return False
        return True


CUE_ACTION = 'weak_visual_cue'
CUE_TTL = .9
CUE_WINDOW = 7.5
CUE_TURN_S = 3
CUE_HOLD_S = 2.2
CUE_LIMIT = 4
CUE_COOLDOWN = 18.


@dataclass
class CueHold:
    heading: float
    origin: tuple
    stamp: float
    start: float
    wall_start: float
    interrupted: str
    phase: str = 'cancel'
    held: float = 0.
    last_frame: float = -math.inf
    frames: int = 0


def _stamp_seconds(stamp):
    return stamp.sec + stamp.nanosec * 1e-9


class WeakCueHolder:
    """An anonymous optical direction can request one Nav2 stop and a relative Spin."""

    combined_limit = MAX_LOOKS

    def __init__(self, node):
        from geometry_msgs.msg import Vector3Stamped

        self.node = node
        self.offer = None
        self.latest_stamp = self.last_end = -math.inf
        self.active = None
        self.attempts = []
        self.subscription = node.create_subscription(
            Vector3Stamped, '/aruco/weak_visual_cue', self.receive, 1)

    def receive(self, msg):
        now = self.node.now()
        stamp = _stamp_seconds(msg.header.stamp)
        if (self.active or self.node.started is None or self.node.finished
                or stamp <= 0 or stamp <= self.latest_stamp or not 0 <= now - stamp <= CUE_TTL
                or not msg.header.frame_id or now - self.last_end < CUE_COOLDOWN):
            return
        # Keep the first fresh exposure while its exact-time TF catches up.
        if self.offer is not None and now - self.latest_stamp <= CUE_TTL:
            return
        v = msg.vector
        ray = (v.x, v.y, v.z)
        if not .98 <= math.hypot(*ray) <= 1.02 or v.z <= 0:
            return
        self.latest_stamp = stamp
        self.offer = (msg.header, ray)

    def observe(self, stamp, still):
        hold = self.active
        if (hold and hold.phase == 'hold' and still and stamp is not None
                and stamp > max(hold.held, hold.last_frame)):
            hold.frames += 1
            hold.last_frame = stamp

    def _current_pose(self, now):
        from rclpy.time import Time

        tf = self.node.tf.lookup_transform('odom', 'base_link', Time())
        if not 0 <= now - _stamp_seconds(tf.header.stamp) <= .5:
            return None
        p, q = tf.transform.translation, tf.transform.rotation
        yaw = math.atan2(2 * (q.w*q.z + q.x*q.y), 1 - 2 * (q.y*q.y + q.z*q.z))
        if all(map(math.isfinite, (p.x, p.y, yaw))):
            return (p.x, p.y, yaw)
        return None

    def _bearing(self):
        from osp_tb4.core import transform_point
        from rclpy.time import Time

        header, ray = self.offer
        tf = self.node.tf.lookup_transform('odom', header.frame_id, Time.from_msg(header.stamp))
        q = tf.transform.rotation
        direction = transform_point(ray, (0., 0., 0.), (q.x, q.y, q.z, q.w))
        if not np.isfinite(direction).all() or math.hypot(*direction[:2]) < .35:
            return None
        p = tf.transform.translation
        return (math.atan2(direction[1], direction[0]), (p.x, p.y))

    def finish(self, now, reason):
        self.offer = None
        hold = self.active
        if hold is None:
            return
        n = self.node
        if n.action_kind == CUE_ACTION and (n.goal or n.pending) and not n.cancel_requested:
            n.cancel()
        n.event('weak_cue_end', reason=reason, phase=hold.phase, seconds=now-hold.start,
                frames=hold.frames, cue_stamp=hold.stamp)
        self.active = None
        self.last_end = now

    def result(self, kind, status, cancelled):
        hold = self.active
        if hold is None:
            return
        n = self.node
        if hold.phase == 'cancel' and kind == hold.interrupted:
            if status == 5 and cancelled:
                if kind in ('explore', 'coverage'):
                    n._undo_visited()
                n.need_scan = kind == 'scan' or n.force_scan
                hold.phase = 'settle'
            else:
                self.finish(n.now(), 'interrupted_action_result')
        elif kind == CUE_ACTION and hold.phase == 'spin':
            if status == 4 and not cancelled:
                hold.phase, hold.held = 'hold', n.now()
                n.event('weak_cue_hold', cue_stamp=hold.stamp, turned=True)
            else:
                self.finish(n.now(), 'spin_result')

    def tick(self, now):
        n = self.node
        hold = self.active
        if hold is None:
            if self.offer is None:
                return False
            if not 0 <= now - self.latest_stamp <= CUE_TTL:
                self.offer = None
                return False
            transit = getattr(n, 'transit', None)
            if (n.started is None or now + CUE_WINDOW >= n.started + n.limit
                    or len(self.attempts) >= CUE_LIMIT
                    or (transit and (transit.look or len(transit.attempts)+len(self.attempts) >= MAX_LOOKS))
                    or not n.goal or n.pending or n.cancel_requested
                    or n.action_kind not in ('explore', 'coverage', 'scan')
                    or now - n.action_start + CANCEL_S >= n.action_timeout):
                return False
        if (n.finished or now >= n.started+n.limit or TransitGlance.priority(n, now)
                or n._glance or n.perimeter_scan or n.step_timer or n.camera_k is None
                or n.map_msg is None or getattr(n.surface_route, 'active', None)
                or (hold and (now-hold.start >= CUE_WINDOW
                              or time.monotonic()-hold.wall_start >= CUE_WINDOW))):
            self.finish(now, 'priority_or_deadline')
            return False
        try:
            pose = self._current_pose(now)
            clear = (pose is not None and n.spin.server_is_ready()
                     and TransitGlance.safe(n, n._pose(), n.grid_info(), now))
            if hold is None and clear:
                bearing = self._bearing()
        except TransformException:
            if hold:
                self.finish(now, 'tf_unavailable')
            return False  # An exact-time transform may arrive on the next tick.
        if not clear:
            self.finish(now, 'pose_or_clearance')
            return False
        if hold is None:
            if bearing is None:
                self.offer = None
                return False
            heading, origin = bearing
            if (not math.dist(pose[:2], origin) <= .35
                    or abs(wrap(heading-pose[2])) > min(math.radians(65), n.scan_w*2)
                    or any(math.dist(pose[:2], xy) < .85 and abs(wrap(heading-h)) < .48
                           for xy, h in self.attempts)
                    or n._perimeter_focus_ready(now)):
                self.offer = None
                return False
            self.attempts.append((pose[:2], heading))
            self.active = CueHold(heading, origin, self.latest_stamp, now, time.monotonic(), n.action_kind)
            self.offer = None
            n.event('weak_cue_stop', cue_stamp=self.latest_stamp, heading_odom=heading,
                    leg=n.action_kind, attempt=len(self.attempts))
            n.cancel()
            return True
        turn = wrap(hold.heading - pose[2])
        if not math.dist(pose[:2], hold.origin) <= .35:
            self.finish(now, 'moved_from_acquisition')
            return False
        if hold.phase in ('cancel', 'settle'):
            if now-hold.start >= CANCEL_S:
                self.finish(now, 'cancel_timeout')
                return False
            if hold.phase == 'settle' and not (n.pending or n.goal) and n.odom_v < .035 and abs(n.odom_w) < .12:
                if abs(turn) > min(math.radians(65), n.scan_w*2) or n._perimeter_focus_ready(now):
                    self.finish(now, 'turn_or_marker_priority')
                    return False
                if abs(turn) <= math.radians(5):
                    hold.phase, hold.held = 'hold', now
                    n.event('weak_cue_hold', cue_stamp=hold.stamp, turned=False)
                else:
                    from nav2_msgs.action import Spin

                    goal = Spin.Goal()
                    goal.target_yaw = float(turn)
                    goal.time_allowance.sec = CUE_TURN_S
                    hold.phase = 'spin'
                    n.event('weak_cue_spin', cue_stamp=hold.stamp, turn_rad=float(turn))
                    n.send(n.spin, goal, CUE_ACTION, CUE_TURN_S)
        elif hold.phase == 'spin':
            if not (n.pending or n.goal) or now-n.action_start >= CUE_TURN_S:
                self.finish(now, 'spin_unavailable_or_timeout')
                return False
        elif hold.phase == 'hold':
            if abs(turn) > math.radians(12) or n.odom_v >= .035:
                self.finish(now, 'pose_drift')
                return False
            if now-hold.held >= CUE_HOLD_S or (hold.frames >= 3 and now-hold.held >= 1.4):
                self.finish(now, 'frames' if hold.frames >= 3 else 'dwell_timeout')
                return False
        return True
