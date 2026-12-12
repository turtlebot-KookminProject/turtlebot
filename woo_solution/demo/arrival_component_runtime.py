"""One optional W22B explore-arrival turn using only live, public measurements."""
import math
import time

from geometry_msgs.msg import PolygonStamped
from nav2_msgs.action import Spin
from rclpy.clock import Clock, ClockType
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Header

from arrival_bearings import bearings
from arrival_guards import DATA_ERRORS, Veto, guard, map_pose, require

KIND = 'frontier_arrival_component'
CAP_S = 4
RESERVE_S = 24


def priority(n):
    if n.finished or n.started is None or n.started+n.limit-n.now() <= CAP_S+RESERVE_S:
        return 'mission_or_budget'
    if sum(bool(t['confirmed']) for t in n.tracks.values()) != 2:
        return 'confirmation_count'
    # Preserve ordinary pull/reacquisition even for an older, unresolved track.
    if any(not t['confirmed'] and t.get('stamps') for t in n.tracks.values()):
        return 'pending_track'
    if (n.rec is not None or n.force_scan or n.observe_until > n.now() or n._arrival_priority()
            or getattr(n,'_priority_marker',None) is not None or n.pulls.active is not None
            or getattr(n,'_inspection_wait',None) is not None or getattr(n,'_inspection_id',None) is not None
            or n.perimeter_guard_hold or getattr(n.perimeter,'active',False) or n.sweep_queue or n.local_views
            or n.pending_structures or getattr(n.surface_route,'active',None) is not None
            or getattr(n.surface_route,'waiting',None) is not None):
        return 'native_priority'
    return None


class Component:
    def __init__(self, n, mode):
        if mode not in ('observe','active'):
            raise ValueError('expected observe or active')
        self.mode = mode
        self.used = self.running = self.plain = False
        self.stopped = None
        self.scan = self.footprint = self.pair = None
        self.subscriptions = []
        for cls, topic, field in ((LaserScan,'/scan','scan'),
                                  (PolygonStamped,'/local_costmap/published_footprint','footprint'),
                                  (Header,'/demo/corner_rgbd_pair','pair')):
            self.subscriptions.append(n.create_subscription(cls,topic,
                lambda msg, key=field: setattr(self,key,msg), qos_profile_sensor_data))
        self.timer = n.create_timer(.1, lambda: self.watch(n), clock=Clock(clock_type=ClockType.STEADY_TIME))

    @staticmethod
    def unconfirmed_stamps(n):
        return {key:t['stamps'][-1] for key,t in n.tracks.items() if not t['confirmed'] and t['stamps']}

    def record(self, n, phase, **fields):
        n.event(KIND, phase=phase, mode=self.mode, **fields)

    def bind(self, n, handle, kind, result_future):
        """Bind once at native acceptance, before the result callback is registered."""
        if kind != KIND and (kind != 'explore' or self.used):
            return n.result
        protected = False
        def completed(future):
            nonlocal protected
            if protected:
                return
            if future is not result_future or n.goal is not handle or n.action_kind != kind:
                if kind != KIND and not self.running:
                    n.result(future)
                return
            eligible = (not self.used and kind == 'explore' and not n.cancel_requested
                        and not n.need_scan and priority(n) is None)
            self.plain = False
            if kind == KIND and self.running:
                protected = True
                self.end(n, future)
            n.result(future)
            # Only W22B's successful ordinary-arrival branch sets plain.
            if eligible and self.plain and not self.used:
                protected = True
                self.arrive(n)
            self.plain = False
        return completed

    def evidence(self, n, fields, choose=False):
        pose = map_pose(n, fields)
        fields['pose'] = pose
        if choose:
            grid, res, origin = n.grid_info()
            require(.01 <= res <= .2 and all(map(math.isfinite,origin)), 'invalid_map')
            choices = bearings(grid,res,origin,pose)
            aim = next((c for c in choices if c['first_hit_same']),None)
            require(aim is not None, 'no_direct_component')
            fields['aim'] = dict(center_xy=list(map(float,aim['center'])), range_m=aim['range_m'],
                                 signed_yaw_rad=aim['turn'], map_heading_rad=aim['yaw'])
        guard(n,self,pose,fields)

    def arrive(self, n):
        if (self.used or n.goal is not None or n.pending or n.need_scan or n.cancel_requested
                or priority(n) is not None):
            return
        fields = {}
        try:
            self.evidence(n,fields,choose=True)
        except DATA_ERRORS as exc:
            self.record(n,'veto',reason=str(exc),**fields)
            return
        self.used = True
        self.record(n,'selected',cap_s=CAP_S,**fields)
        if self.mode == 'observe':
            return
        goal = Spin.Goal()
        goal.target_yaw = fields['aim']['signed_yaw_rad']
        goal.time_allowance.sec = CAP_S
        if hasattr(goal,'disable_collision_checks'):
            goal.disable_collision_checks = False
        self.ros_start, self.wall_start = n.now(), time.monotonic()
        self.initial_pose = fields['pose']
        self.running = True
        # Use ordinary async ownership / late-accept cancellation, with a bounded allowance.
        n.send(n.spin,goal,KIND,CAP_S)

    def stop(self,n,reason,**fields):
        if self.running and self.stopped is None and n.action_kind == KIND and (n.pending or n.goal):
            self.stopped = reason
            self.record(n,'cancel',reason=reason,**fields)
            if not n.cancel_requested:
                n.cancel()  # native accepted() also observes this latch for an outstanding request

    def watch(self,n):
        if not self.running:
            return
        if n.action_kind != KIND or (not n.pending and n.goal is None):
            self.record(n,'retired',reason='native_request_closed',stop_reason=self.stopped)
            self.running = False
            return
        if self.stopped is not None:
            return
        fields = {}
        try:
            require(0 <= n.now()-self.ros_start < CAP_S and time.monotonic()-self.wall_start < CAP_S,
                    'time_cap')
            reason = priority(n)
            require(reason is None and not n.need_scan and not n.cancel_requested,reason or 'native_preempt')
            self.evidence(n,fields)
            require(math.dist(fields['pose'][:2],self.initial_pose[:2]) <= .08,'base_displacement')
        except DATA_ERRORS as exc:
            self.stop(n,str(exc),**fields)

    def end(self,n,future):
        fields = {}
        try:
            reply = future.result()
            fields.update(status=reply.status,error_code=getattr(reply.result,'error_code',None))
        except Exception:
            fields['status'] = 'result_error'
        try:
            self.evidence(n,fields)
            fields['post_guard'] = 'pass'
        except DATA_ERRORS as exc:
            fields['post_guard'] = str(exc)
        pose = fields.get('pose')
        if pose is not None:
            fields['measured_yaw_change_rad'] = math.remainder(pose[2]-self.initial_pose[2], math.tau)
            fields['measured_displacement_m'] = math.dist(pose[:2],self.initial_pose[:2])
        self.running = False
        self.record(n,'result',elapsed_ros_s=n.now()-self.ros_start,elapsed_wall_s=time.monotonic()-self.wall_start,
                    stop_reason=self.stopped,**fields)
