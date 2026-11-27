"""Nav2로 미탐색 경계와 관측점을 방문하고, 필요하면 충돌을 확인하며 회전하거나 목표를 취소한다."""
import json,math,time
from pathlib import Path
from ament_index_python.packages import get_package_share_directory
import numpy as np
from rclpy.node import Node
from rclpy.action import ActionClient
from rclpy.qos import QoSProfile,DurabilityPolicy
from rclpy.time import Time
from rclpy.clock import Clock,ClockType
from nav_msgs.msg import OccupancyGrid
from action_msgs.msg import GoalStatus
from nav2_msgs.action import DriveOnHeading,NavigateToPose,Spin
from std_msgs.msg import String
from sensor_msgs.msg import LaserScan
from rclpy.qos import qos_profile_sensor_data
from tf2_ros import Buffer,TransformListener,TransformException
from .core import TravelHistory,grid_travel_distances,frontier_goals,inspection_goals,NavigationProgress,footprint_cells,forward_escape_clear,scan_clears_cells,navigation_region,world_to_cell,reliable_marker_hint
from .inspection import marker_view_goal
from .wall_prior import long_wall_points
from .search_views import SurfaceReadability,coverage_route,transit_camera_view,visible_surfaces,sector_key
from .ros_utils import yaw_of,main_node


class Explorer(Node):
    def __init__(self):
        super().__init__('explorer')
        for k,v in {'clearance_radius':.32,'progress_timeout':20.0,'retry_cooldown':45.0,'scan_interval':60.0,'capture_timeout':6.0,'mapping_min_duration':45.0,'mapping_settle_duration':15.0,'min_frontier_length':.6,'mapping_growth_area':.25,'search_sector_size':4.0,'prior_enabled':False,'mapping_budget_seconds':150.0,'coarse_mapping_min_seconds':60.0,'coarse_mapping_known_fraction':.90,'camera_view_range':1.0,'camera_face_bins':8,'minimum_search_marker_m':0.0,'coverage_dispersion_weight':.18,'revisit_weight':0.0}.items():self.declare_parameter(k,v)
        self.declare_parameter('drive_by_search', False)
        self.declare_parameter('forward_escape', False)
        self.forward_escape = self.get_parameter('forward_escape').value
        self.forward_escape_used = False
        self.escape_scan = None
        self.declare_parameter('revisit_radius_m', 5.)
        self.declare_parameter('revisit_sigma_m', 5./3.)
        self.declare_parameter('captured_marker_radius_m', 3.)
        self.declare_parameter('captured_marker_weight', .25)
        self.capture_positions = {}
        self.capture_repositioned = False
        self.pending_small_goal = None
        self.capture_failures = {}
        self.last_blocked_scan = -math.inf
        self.frontier_arrivals = []
        self.frontier_focus = None
        self.frontier_focus_remaining = 0
        self.coverage_legs_since_frontier = 0
        self.coverage_sector_visits = {}
        self.completed_transits = []
        self.small_hints = []
        self.small_retry = {}
        self.unread_checked = []
        self.drive_by_search = self.get_parameter('drive_by_search').value
        self.running=False;self.map=None;self.goal_handle=None;self.pending=False;self.kind=None;self.action_started=0.;self.visits=[];self.need_spin=False;self.last_spin=-math.inf;self.inspected=[];self.cues=[];self.run_id='';self.progress=None;self.cancel_requested=False;self.marker_preempt=False;self.scan_after_goal=False;self.inspection_target=None;self.inspection_stage='';self.inspection_started=0.;self.inspection_goal=None;self.capture_retry={};self.captured=set();self.capture_enabled=True;self.capture_failed=set();self.first_pass_complete=False;self.last_robot_xy=None
        self.coverage_sweep=None;self.active_sweep=None;self.completed_views=[];self.sector_visits={};self.output=None;self.goal_sequence=0;self.elapsed_wall=0.
        self.map_resolution_for_completion=.05
        self.last_camera_evidence=None;self.camera_evidence_count=0
        self.bt_directory=Path(get_package_share_directory('osp_exploration'))/'config'
        self.observed_surfaces=set();self.active_goal=None;self.failed_views=[];self.view_hold_until=0.
        self.prior_locked=False;self.prior_status={}
        self.travel_history=TravelHistory();self.readability_cache=None;self.surface_route=[];self.transit_observation=None;self.pending_view=None;self.pending_view_since=0.;self.capture_feedback=None;self.alignment_attempts=0;self.capture_arrived=0.
        self.phase='MAPPING';self.mapping_started=None;self.frontiers_empty_since=None;self.mapping_known_peak=0
        self.tf=Buffer();self.listener=TransformListener(self.tf,self)
        self.nav=ActionClient(self,NavigateToPose,'navigate_to_pose');self.spin=ActionClient(self,Spin,'spin')
        self.forward = ActionClient(self, DriveOnHeading, 'drive_on_heading')
        qos=QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(OccupancyGrid,'map',self.on_map,qos)
        if self.forward_escape:
            self.create_subscription(LaserScan, 'scan', self.on_escape_scan, qos_profile_sensor_data)
        self.create_subscription(String,'camera/observations',self.on_camera_observation,10)
        self.create_subscription(String,'mission/status',self.on_state,qos)
        self.create_subscription(String,'/prior/status',self.on_prior,qos)
        self.create_subscription(String,'detected_markers',self.on_detections,qos)
        self.create_subscription(String,'marker_captures',self.on_captures,qos)
        self.create_subscription(String,'marker/capture_feedback',self.on_capture_feedback,10)
        self.phase_pub=self.create_publisher(String,'mission/exploration_phase',qos)
        self.inspection_pub=self.create_publisher(String,'mission/inspection',10)
        self.create_timer(.5,self.tick,clock=Clock(clock_type=ClockType.STEADY_TIME))

    def on_escape_scan(self, scan):
        self.escape_scan = scan, time.monotonic()

    def escape_scan_clear(self, xs, ys, resolution):
        if self.escape_scan is None:
            return False
        scan, received = self.escape_scan
        age = (self.get_clock().now().nanoseconds - Time.from_msg(scan.header.stamp).nanoseconds) / 1e9
        if time.monotonic() - received > .35 or not -.05 <= age <= .35:
            return False
        try:
            transform = self.tf.lookup_transform('base_link', scan.header.frame_id, Time()).transform
        except TransformException:
            return False
        origin = transform.translation
        return scan_clears_cells(xs, ys, resolution, (origin.x, origin.y, yaw_of(transform.rotation)),
                                 scan.ranges, scan.angle_min, scan.angle_increment,
                                 scan.range_min, scan.range_max)

    def on_map(self,msg):
        self.map=msg;self.map_resolution_for_completion=msg.info.resolution

    def on_state(self,msg):
        state=json.loads(msg.data);self.run_id=state['run_id'];self.elapsed_wall=state.get('elapsed',0.);self.output=Path(state['output_dir']) if state.get('output_dir') else None;running=state['state']=='RUNNING';self.capture_enabled=state.get('require_captures',True)
        if self.running and not running and self.goal_handle:self.goal_handle.cancel_goal_async()
        if running and not self.running:
            self.travel_history=TravelHistory();self.surface_route.clear();self.capture_failed.clear();self.first_pass_complete=False;self.last_robot_xy=None
            self.last_camera_evidence=None;self.camera_evidence_count=0
            self.capture_positions.clear()
            self.pending_small_goal = None
            self.capture_failures.clear()
            self.last_blocked_scan = -math.inf
            self.forward_escape_used = False
            self.frontier_arrivals.clear()
            self.frontier_focus = None
            self.frontier_focus_remaining = 0
            self.coverage_legs_since_frontier = 0
            self.coverage_sector_visits.clear()
            self.completed_transits.clear()
            self.small_hints.clear()
            self.small_retry.clear()
            self.unread_checked.clear()
            self.completed_views.clear();self.sector_visits.clear();self.observed_surfaces.clear();self.failed_views.clear()
            self.mapping_started=self.now();self.phase='WALL_MAPPING' if self.get_parameter('prior_enabled').value else 'MAPPING';self.publish_phase()
        self.running=running

    def on_prior(self,msg):
        data=json.loads(msg.data)
        if not self.get_parameter('prior_enabled').value or data.get('run_id')!=self.run_id:return
        was_locked=self.prior_locked;self.prior_status=data;self.prior_locked=data['locked']
        if self.running and self.prior_locked and self.phase in ('WALL_MAPPING','MAPPING'):
            self.phase='INTERIOR_MAPPING';self.frontiers_empty_since=None;self.mapping_known_peak=0;self.visits=[];self.publish_phase()
            self.planning_event('wall_prior_loaded',{'registration':data['registration'],'known_interior_fraction':data['known_interior_fraction']})
        elif self.running and was_locked and not self.prior_locked and self.phase=='INTERIOR_MAPPING':
            self.phase='MAPPING';self.frontiers_empty_since=None;self.publish_phase()

    def publish_phase(self):
        self.phase_pub.publish(String(data=json.dumps({'run_id':self.run_id,'phase':self.phase})))

    def mapping_complete(self,grid,actionable_frontiers):
        now=self.now()
        known=int(np.count_nonzero(grid>=0))
        # 도달 가능한 프런티어가 없고 관측된 면적이 안정됐을 때 완료로 본다.
        if actionable_frontiers or known>self.mapping_known_peak+max(20,int(self.get_parameter('mapping_growth_area').value/self.map_resolution_for_completion**2)):
            self.frontiers_empty_since=None
        self.mapping_known_peak=max(self.mapping_known_peak,known)
        if actionable_frontiers:return False
        if self.frontiers_empty_since is None:self.frontiers_empty_since=now
        return (self.mapping_started is not None and
                now-self.mapping_started>=self.get_parameter('mapping_min_duration').value and
                now-self.frontiers_empty_since>=self.get_parameter('mapping_settle_duration').value)

    def mapping_search_transition(self):
        # 카메라 탐색을 시작한 뒤에도 SLAM은 계속 갱신한다.
        # 전체 지도가 완성되기 전에 전환해 카메라 탐색 시간을 확보한다.
        if self.elapsed_wall>=self.get_parameter('mapping_budget_seconds').value:return 'mapping_time_budget'
        if (self.prior_locked and self.elapsed_wall>=self.get_parameter('coarse_mapping_min_seconds').value
            and self.prior_status.get('known_interior_fraction',0.)>=self.get_parameter('coarse_mapping_known_fraction').value):return 'coarse_interior_observed'
        return None

    def surface_readability(self, grid, focal_px):
        size = self.get_parameter('minimum_search_marker_m').value
        if size <= 0. or not focal_px:
            return None
        cached = self.readability_cache
        if cached is None or cached[0] is not self.map or cached[1] != focal_px:
            model = SurfaceReadability(grid, self.map.info.resolution, size, focal_px)
            cached = self.readability_cache = (self.map, focal_px, model)
        return cached[2]

    def on_camera_observation(self,msg):
        data=json.loads(msg.data)
        if not self.running or data.get('run_id')!=self.run_id or self.map is None:return
        age=self.now()-data['stamp']
        if not 0.<=age<=.75:return
        pose=data['pose'];m=self.map;o=m.info.origin
        grid=np.asarray(m.data,dtype=np.int16).reshape(m.info.height,m.info.width)
        hits = visible_surfaces(
            grid, m.info.resolution, (o.position.x,o.position.y,yaw_of(o.orientation)),
            pose, fov=data['fov'], view_range=self.get_parameter('camera_view_range').value,
            face_bins=self.get_parameter('camera_face_bins').value,
            readability=self.surface_readability(grid, data.get('focal_px')))
        new_bins = len(hits - self.observed_surfaces)
        self.observed_surfaces.update(hits)
        self.last_camera_evidence=data;self.camera_evidence_count+=1
        if self.output is not None:
            record = dict(data, mission_elapsed_s=self.elapsed_wall, phase=self.phase,
                          new_surface_bins=new_bins, total_surface_bins=len(self.observed_surfaces),
                          goal_id=(self.active_goal or {}).get('goal_id'))
            try:
                with (self.output/'camera_observations.jsonl').open('a') as log:
                    log.write(json.dumps(record)+'\n')
            except OSError as exc:
                self.get_logger().warning(f'Camera observation log failed: {exc}', throttle_duration_sec=30.)

    def has_camera_arrival(self,goal):
        data=self.last_camera_evidence
        if not data or not 0.<=self.now()-data['stamp']<=.75:return False
        x,y,yaw=data['pose']
        return (math.hypot(x-goal['x'],y-goal['y'])<.4 and
                abs(math.atan2(math.sin(yaw-goal['yaw']),math.cos(yaw-goal['yaw'])))<.2)

    def on_detections(self,msg):
        data=json.loads(msg.data)
        if data.get('run_id')!=self.run_id:return
        self.cues=[]
        self.small_hints=data.get('small_hints', [])
        positions = dict(self.capture_positions)
        for m in data['markers']:
            if self.running and m['confirmed'] and math.isfinite(m['x']) and math.isfinite(m['y']):
                positions.setdefault(m['id'], [m['x'], m['y']])
            if m['observations']<2 or m.get('captured',False):continue
            age=self.now()-m.get('last_seen',0.)
            persistent=reliable_marker_hint(m) and 0.<=age<=600.
            if m['confirmed'] or 0.<=age<3. or persistent:self.cues.append(m)
        # 현재 관측을 먼저 사용한다. 저장된 힌트는 다시 관측할 후보이며
        # 새 촬영 증거나 마커 확정으로 사용하지 않는다.
        self.cues.sort(key=lambda m:self.now()-m.get('last_seen',0.))
        self.update_marker_costs(positions)

    def on_capture_feedback(self,msg):
        data=json.loads(msg.data)
        if data.get('run_id')==self.run_id:self.capture_feedback=data

    def on_captures(self,msg):
        data=json.loads(msg.data)
        if data.get('run_id')!=self.run_id:return
        captures = data.get('captures', [])
        self.captured = {c['id'] for c in captures}
        positions = dict(self.capture_positions)
        positions.update({c['id']: c['marker_map_xy'] for c in captures if 'marker_map_xy' in c})
        self.update_marker_costs(positions)

    def update_marker_costs(self, positions):
        if positions != self.capture_positions:
            self.capture_positions = positions
            self.surface_route.clear()
            self.planning_event('capture_cost_updated', {'marker_ids': sorted(positions)})

    def inspection_status(self,stage):
        self.inspection_pub.publish(String(data=json.dumps({'run_id':self.run_id,'id':self.inspection_target,
            'stage':stage,'not_before':self.inspection_started,'goal':self.inspection_goal})))

    def now(self):return self.get_clock().now().nanoseconds/1e9

    def feedback(self,msg):
        pose=getattr(msg.feedback,'current_pose',None)
        if pose is not None and pose.header.frame_id=='map':
            self.last_robot_xy=(pose.pose.position.x,pose.pose.position.y)
            if self.running:self.travel_history.update(*self.last_robot_xy)
        if self.kind=='navigate' and self.progress is not None:
            distance=float(msg.feedback.distance_remaining)
            # Nav2는 첫 경로가 나오기 전에 남은 거리를 기본값 0으로 보낼 수 있다.
            if distance>0.:self.progress.update(distance,self.now())

    def send(self,client,goal,kind):
        self.pending=True;self.kind=kind;self.action_started=self.now();self.cancel_requested=False;self.marker_preempt=False;self.progress=NavigationProgress(self.action_started)
        future=client.send_goal_async(goal,feedback_callback=self.feedback) if kind=='navigate' else client.send_goal_async(goal)
        future.add_done_callback(self.accepted)

    def accepted(self,future):
        self.pending=False
        try:self.goal_handle=future.result()
        except Exception as exc:self.get_logger().warning(str(exc));self.goal_handle=None;return
        if not self.goal_handle.accepted:
            self.get_logger().warning(f'{self.kind} goal rejected; retrying after navigation activation.')
            self.goal_handle=None;self.kind=None;return
        if self.running and self.kind=='navigate' and self.active_goal:
            p=self.active_goal
            self.visits.append((p['x'],p['y'],self.now()))
            if p['reason'] in ('frontier','search_frontier'):
                self.coverage_legs_since_frontier = 0
            elif p['reason'] in ('surface_transit','surface_coverage'):
                self.coverage_legs_since_frontier += 1
                sector = tuple(p['sector'])
                self.coverage_sector_visits[sector] = self.coverage_sector_visits.get(sector,0)+1
        if not self.running:self.goal_handle.cancel_goal_async()
        self.goal_handle.get_result_async().add_done_callback(self.finished)

    def finished(self,future):
        succeeded=False
        try:
            result=future.result();succeeded=result.status==GoalStatus.STATUS_SUCCEEDED
            self.get_logger().info(f'{self.kind}: status={result.status}, error={result.result.error_code}')
        except Exception as exc:self.get_logger().warning(str(exc))
        if self.kind=='navigate' and self.active_goal:
            p=self.active_goal
            if not succeeded:self.surface_route.clear()
            if succeeded and p.get('reason')=='search_frontier':
                self.frontier_arrivals.append((p['x'],p['y'],p['gain']))
                self.frontier_focus=(p['x'],p['y'])
                self.frontier_focus_remaining=2
                self.surface_route.clear()
            elif succeeded and self.frontier_focus_remaining and p.get('reason') in ('surface_transit','surface_coverage'):
                self.frontier_focus_remaining-=1
            if p.get('reason')=='surface_transit' and self.transit_observation:
                original, unseen = self.transit_observation
                observed = len(unseen & self.observed_surfaces)
                self.planning_event('transit_camera_result', {'goal_id':p['goal_id'],
                    'observed_bins':observed,'remaining_bins':len(unseen)-observed})
                if succeeded and self.drive_by_search:
                    self.completed_transits.append((p['x'], p['y']))
                elif succeeded and unseen-self.observed_surfaces:
                    # 순회를 계속하고, 남은 관측 면은 해당 목표를 다시 꺼낼 때 확인한다.
                    self.surface_route.append(dict(original, directed_only=True))
                self.transit_observation=None
            is_view=p.get('search_view') or self.inspection_target is not None
            if succeeded and is_view and self.map is not None and self.has_camera_arrival(p):
                m=self.map;o=m.info.origin;grid=np.asarray(m.data,dtype=np.int16).reshape(m.info.height,m.info.width)
                self.complete_camera_view(p)
            elif succeeded and p.get('search_view'):
                self.pending_view=dict(p);self.pending_view_since=self.now();self.view_hold_until=self.now()+2.
                self.planning_event('view_waiting_for_camera',p)
            elif not succeeded and p.get('search_view') and not self.marker_preempt:
                self.failed_views.append((p['x'],p['y'],p['yaw'],self.now()))
            self.planning_event('result',dict(p,succeeded=succeeded))
        if self.kind=='sweep' and self.active_sweep is not None:
            sweep=self.active_sweep;self.active_sweep=None
            # 회전 중 실제 RGB-D 프레임으로 확인한 면만 기록한다.
            # 자세 사이를 보간해 관측한 것으로 처리하지 않는다.
            self.planning_event('sweep_result',dict(sweep,succeeded=succeeded))
        # 필요한 카메라 관측에서만 스캔을 요청한다.
        # 프런티어 이동이 끝나거나 실패·취소될 때마다 한 바퀴 돌 필요는 없다.
        if self.kind=='navigate' and self.inspection_target is not None:
            if succeeded:
                self.inspection_stage='capture';self.inspection_started=self.now();
                if not self.capture_arrived:self.capture_arrived=self.now()
                self.inspection_status('capture')
                self.get_logger().info(f'Stopped for frontal RGB capture: marker {self.inspection_target}')
            else:
                self.capture_failed.add(self.inspection_target)
                self.capture_failures[self.inspection_target]=self.capture_failures.get(self.inspection_target,0)+1
                self.capture_retry[self.inspection_target]=self.now()+10.;self.inspection_status('idle')
                self.inspection_target=None;self.inspection_stage=''
        elif self.kind=='navigate':
            self.need_spin=succeeded and self.scan_after_goal and self.now()-self.last_spin>=self.get_parameter('scan_interval').value
        self.goal_handle=None;self.kind=None;self.progress=None

    def reachable_marker_preemption(self,cues):
        if self.map is None:return None
        try:t=self.tf.lookup_transform('map','base_link',Time()).transform.translation
        except TransformException:return None
        m=self.map;o=m.info.origin;grid=np.asarray(m.data,dtype=np.int16).reshape(m.info.height,m.info.width)
        for cue in cues:
            goal=marker_view_goal(grid,m.info.resolution,(o.position.x,o.position.y,yaw_of(o.orientation)),(t.x,t.y),cue,self.get_parameter('clearance_radius').value)
            if goal is not None:return {'marker_id':cue['id'],'goal':goal}
            self.capture_retry[cue['id']]=self.now()+5.
        return None

    def small_hint_goal(self, grid, resolution, origin, robot_xy):
        now = self.now()
        strong_ids = {cue['id'] for cue in self.cues}
        for hint in self.small_hints:
            mid = hint['id']
            if (mid in self.captured or mid in strong_ids or now < self.small_retry.get(mid,0.)
                    or not 0. <= now-hint['last_seen'] < 3.):
                continue
            if hint.get('unread'):
                x,y = hint['point']
                known_positions = list(self.capture_positions.values()) + [
                    (cue['x'], cue['y']) for cue in self.cues
                    if cue.get('confirmed') and 'x' in cue and 'y' in cue
                ]
                if (self.phase!='SEARCHING' or len(self.unread_checked)>=6 or
                        any(math.hypot(x-px,y-py)<.6 for px,py in self.unread_checked) or
                        any(math.hypot(x-px,y-py)<.8 for px,py in known_positions)):
                    continue
                dx,dy = hint['direction']
                bearing_normal = (-dx,-dy)
                surface = hint.get('surface_normal')
                directions = [surface,bearing_normal] if surface is not None else [bearing_normal]
                for normal in directions:
                    proxy = {'x':x,'y':y,'normal_x':normal[0],'normal_y':normal[1],
                             'desired_camera_distance':.60}
                    goal = marker_view_goal(grid,resolution,origin,robot_xy,proxy,
                                            self.get_parameter('clearance_radius').value)
                    if goal and goal['distance'] >= .2:
                        return dict(goal,reason='small_marker_reobserve',marker_id=mid,
                                    unread_point=hint['point'],short_edge_px=hint['short_edge_px'],
                                    uses_surface_normal=normal is surface)
                continue
            dx,dy = hint['direction']
            x,y = hint['origin']
            # 방위선 위의 가까운 자유 공간을 먼저 확인한다.
            for distance in (4.,3.,2.):
                proxy = {'x':x+dx*distance,'y':y+dy*distance,'normal_x':-dx,'normal_y':-dy}
                goal = marker_view_goal(grid,resolution,origin,robot_xy,proxy,
                                        self.get_parameter('clearance_radius').value)
                if goal and goal['distance'] >= .6:
                    return dict(goal,reason='small_marker_reobserve',marker_id=mid,
                                short_edge_px=hint['short_edge_px'])
        return None

    def complete_camera_view(self,p):
        self.completed_views.append((p['x'],p['y'],p['yaw']))
        sector=sector_key(p['x'],p['y'],self.get_parameter('search_sector_size').value)
        self.sector_visits[sector]=self.sector_visits.get(sector,0)+1
        self.pending_view=None
        if p.get('search_view'):
            self.view_hold_until=self.now()+(0. if p.get('reason')=='surface_coverage' else 1.)
            if p.get('sector_visits',0)==0 and p.get('reason')!='surface_coverage':
                size=self.get_parameter('search_sector_size').value
                bearing=math.atan2((sector[1]+.5)*size-p['y'],(sector[0]+.5)*size-p['x'])
                delta=math.atan2(math.sin(bearing-p['yaw']),math.cos(bearing-p['yaw']))
                self.coverage_sweep={'pose':(p['x'],p['y'],p['yaw']),'angle':math.copysign(math.pi/2,delta)}

    def retry_is_useful(self,cue):
        if cue['id'] not in self.capture_failed:return True
        # 촬영 실패 때문에 방을 가로질러 같은 지점으로 계속 돌아가지 않게 한다.
        return (self.capture_failures.get(cue['id'], 0) < 2 and
                self.last_robot_xy is not None and 'x' in cue and 'y' in cue and
                0. <= self.now()-cue.get('last_seen', 0.) < 3. and
                math.hypot(cue['x']-self.last_robot_xy[0],cue['y']-self.last_robot_xy[1])<2.5)

    def tick(self):
        if not self.running:return
        if self.pending_view is not None:
            p=self.pending_view
            if (self.has_camera_arrival(p) and self.last_camera_evidence['stamp']>=self.pending_view_since-.05):
                self.complete_camera_view(p)
                self.planning_event('view_observed_after_arrival',dict(p,camera_stamp=self.last_camera_evidence['stamp'],camera_pose=self.last_camera_evidence['pose']))
            elif self.now()-self.pending_view_since<2.:return
            else:
                self.failed_views.append((p['x'],p['y'],p['yaw'],self.now()));self.pending_view=None
                self.planning_event('view_observation_timeout',p)
        if self.now()<self.view_hold_until:return
        if self.inspection_stage=='capture':
            f=self.capture_feedback
            if (self.inspection_target not in self.captured and not self.capture_repositioned and
                    self.map is not None and f and f.get('id')==self.inspection_target and
                    0<=self.now()-f['stamp']<.75 and 'view_geometry' in f and
                    f['quality']['stationary_seconds']>=.75 and
                    abs(f['quality']['center_fraction'][0]-.5)<=.1 and
                    f['quality']['frontal_angle_deg']>15.):
                m=self.map;o=m.info.origin
                grid=np.asarray(m.data,dtype=np.int16).reshape(m.info.height,m.info.width)
                p=marker_view_goal(grid,m.info.resolution,
                    (o.position.x,o.position.y,yaw_of(o.orientation)),f['robot_pose'][:2],
                    f['view_geometry'],self.get_parameter('clearance_radius').value)
                self.capture_repositioned=True
                if p is not None and p['distance']>=.10:
                    p.update(reason='frontal_reposition',marker_id=self.inspection_target)
                    self.inspection_stage='approach';self.inspection_goal=p
                    self.inspection_status('approach')
                    self.planning_event('frontal_reposition',p);self.navigate(p);return
            if (self.inspection_target not in self.captured and f and f.get('id')==self.inspection_target and 0<=self.now()-f['stamp']<.75
                and self.alignment_attempts<2 and self.now()-self.inspection_started>.5 and self.now()-self.capture_arrived<10.
                and abs(f['quality']['center_fraction'][0]-.5)>.06 and .025<abs(f['yaw_correction'])<.4):
                x,y,yaw=f['robot_pose'];p={'x':x,'y':y,'yaw':yaw+f['yaw_correction'],'distance':0.,'reason':'visual_alignment'}
                self.alignment_attempts+=1;self.inspection_stage='approach';self.inspection_goal=p;self.inspection_status('approach')
                self.planning_event('visual_alignment',dict(p,marker_id=self.inspection_target));self.navigate(p);return
            if self.inspection_target in self.captured or self.now()-self.inspection_started>self.get_parameter('capture_timeout').value:
                if self.inspection_target not in self.captured:
                    self.get_logger().warning(f'Frontal capture not yet valid for {self.inspection_target}; repositioning later.')
                    self.capture_failed.add(self.inspection_target)
                    self.capture_failures[self.inspection_target]=self.capture_failures.get(self.inspection_target,0)+1
                    self.capture_retry[self.inspection_target]=self.now()+60.
                self.inspection_status('idle');self.inspection_stage='';self.inspection_target=None
            else:
                self.inspection_status('capture');return
        # 새로 관측한 마커를 프런티어 이동보다 우선한다.
        available=[m for m in self.cues if m['id'] not in self.captured
                   and ('normal_x' in m or ('observer_xy' in m and 0. <= self.now()-m.get('last_seen',0.) < 3.))
                   and self.now()>=self.capture_retry.get(m['id'],0.) and self.retry_is_useful(m)]
        if self.goal_handle and self.inspection_target is None and available and not self.cancel_requested:
            preemption=self.reachable_marker_preemption(available)
            if preemption is not None:
                self.planning_event('marker_preemption',preemption);self.marker_preempt=True
                self.goal_handle.cancel_goal_async();self.cancel_requested=True
        if (self.goal_handle and self.kind=='navigate' and self.inspection_target is None
                and not self.cancel_requested and self.pending_small_goal is None and self.small_hints and self.map is not None
                and (self.active_goal or {}).get('reason')!='small_marker_reobserve'):
            try:
                position=self.tf.lookup_transform('map','base_link',Time()).transform.translation
            except TransformException:
                position=None
            if position is not None:
                m=self.map;o=m.info.origin
                grid=np.asarray(m.data,dtype=np.int16).reshape(m.info.height,m.info.width)
                hint_goal=self.small_hint_goal(grid,m.info.resolution,
                    (o.position.x,o.position.y,yaw_of(o.orientation)),(position.x,position.y))
                if hint_goal is not None:
                    self.planning_event('small_marker_preemption',hint_goal)
                    self.pending_small_goal = hint_goal
                    self.goal_handle.cancel_goal_async()
                    self.cancel_requested=True
        if self.goal_handle or self.pending:
            if self.goal_handle and not self.cancel_requested:
                stalled=self.kind=='navigate' and self.progress.stalled(self.now(),self.get_parameter('progress_timeout').value)
                scan_expired=self.kind in ('spin','sweep') and self.now()-self.action_started>45.
                if stalled or scan_expired:
                    self.get_logger().warning(f'Cancelling {self.kind}: '+('no path progress' if stalled else 'scan timeout'))
                    self.goal_handle.cancel_goal_async();self.cancel_requested=True
            return
        if self.map is None or not self.nav.server_is_ready():return
        if available:self.coverage_sweep=None
        if self.coverage_sweep is not None and not self.drive_by_search and not available and self.spin.server_is_ready():
            self.active_sweep=self.coverage_sweep;self.coverage_sweep=None
            g=Spin.Goal();g.target_yaw=self.active_sweep['angle'];g.time_allowance.sec=15
            self.planning_event('sweep',self.active_sweep);self.send(self.spin,g,'sweep');return
        if self.need_spin and not available and self.spin.server_is_ready():
            # 이동 중 관측 모드에서도 목표가 없으면 짧게 회전해 새 관측을 얻는다.
            g=Spin.Goal()
            g.target_yaw=math.pi/2 if self.drive_by_search else 2*math.pi
            g.time_allowance.sec=15 if self.drive_by_search else 40
            self.planning_event('idle_scan_recovery', {'angle':g.target_yaw})
            self.send(self.spin,g,'spin');self.need_spin=False;self.last_spin=self.now();return
        try:
            base_tf=self.tf.lookup_transform('map','base_link',Time()).transform;t=base_tf.translation;robot_yaw=yaw_of(base_tf.rotation)
        except TransformException:return
        self.last_robot_xy=(t.x,t.y)
        m=self.map;o=m.info.origin
        grid=np.asarray(m.data,dtype=np.int16).reshape(m.info.height,m.info.width)
        origin=(o.position.x,o.position.y,yaw_of(o.orientation))
        cell=world_to_cell(t.x,t.y,origin,m.info.resolution)
        safe, seed = navigation_region(grid, m.info.resolution, cell, self.get_parameter('clearance_radius').value)
        if seed is None:
            self.frontiers_empty_since=None
            rr,cc=cell
            if not (0<=rr<grid.shape[0] and 0<=cc<grid.shape[1]):return
            radius=max(.20,self.get_parameter('clearance_radius').value-.07)
            local=footprint_cells(grid,m.info.resolution,cell,radius)
            if np.any(local>25):
                self.get_logger().warning('SLAM shows an obstacle inside the robot footprint. Check the area and reposition the robot before restarting.',throttle_duration_sec=10.)
                return
            self.get_logger().warning('Current pose lacks a collision-safe escape; mapping is not complete.',throttle_duration_sec=10.)
            if self.forward_escape:
                if not self.forward_escape_used and self.forward.server_is_ready():
                    for distance in (.20, .10, .05):
                        if not forward_escape_clear(grid, m.info.resolution, origin,
                                                    (t.x, t.y, robot_yaw), radius, distance,
                                                    self.escape_scan_clear):
                            continue
                        self.forward_escape_used = True
                        goal = DriveOnHeading.Goal()
                        goal.target.x = distance
                        goal.speed = .08
                        goal.time_allowance.sec = 6
                        self.planning_event('forward_escape', {'distance': distance, 'speed': .08})
                        self.send(self.forward, goal, 'forward_escape')
                        break
                return
            if (np.any(local<0) and self.spin.server_is_ready() and
                    time.monotonic()-self.last_blocked_scan>=8.):
                self.last_blocked_scan=time.monotonic()
                g=Spin.Goal();g.target_yaw=math.pi/2;g.time_allowance.sec=12
                self.planning_event('blocked_pose_scan',{'angle':g.target_yaw})
                self.send(self.spin,g,'spin')
            return
        cell = seed
        for cue in available:
            p=marker_view_goal(grid,m.info.resolution,(o.position.x,o.position.y,yaw_of(o.orientation)),(t.x,t.y),cue,self.get_parameter('clearance_radius').value)
            if p is not None:
                self.capture_repositioned=False;self.inspection_target=cue['id'];self.inspection_stage='approach';self.inspection_goal=p;self.alignment_attempts=0;self.capture_arrived=0.
                self.need_spin=False;self.inspection_status('approach')
                self.inspected.append((p['x'],p['y']))
                self.get_logger().info(f'Approaching marker {cue["id"]} front at ({p["x"]:.2f}, {p["y"]:.2f})')
                self.navigate(p);return
            self.capture_retry[cue['id']]=self.now()+5.
        self.pending_small_goal = None
        reobserve = self.small_hint_goal(grid,m.info.resolution,origin,(t.x,t.y))
        if reobserve is not None:
            self.small_retry[reobserve['marker_id']] = self.now()+15.
            if 'unread_point' in reobserve:
                self.unread_checked.append(reobserve['unread_point'])
            self.scan_after_goal=False
            self.navigate(reobserve)
            return
        self.travel_history.update(t.x,t.y)
        multipliers=self.travel_history.multipliers(grid.shape,origin,m.info.resolution,
            self.get_parameter('revisit_weight').value,
            radius=self.get_parameter('revisit_radius_m').value,
            sigma=self.get_parameter('revisit_sigma_m').value,
            captured_xy=list(self.capture_positions.values()),
            capture_radius=self.get_parameter('captured_marker_radius_m').value,
            capture_weight=self.get_parameter('captured_marker_weight').value)
        options=frontier_goals(grid,m.info.resolution,(o.position.x,o.position.y,yaw_of(o.orientation)),(t.x,t.y),radius=self.get_parameter('clearance_radius').value,
                               min_cells=max(4,math.ceil(self.get_parameter('min_frontier_length').value/m.info.resolution)),
                               multipliers=multipliers, min_distance=.35)
        now=self.now();cooldown=self.get_parameter('retry_cooldown').value
        idle_scan_interval=15. if self.drive_by_search else self.get_parameter('scan_interval').value
        self.visits=[v for v in self.visits if now-v[2]<cooldown]
        raw_options=[p for p in options if p['distance']>.35]
        if self.phase=='WALL_MAPPING' and not self.prior_locked and self.mapping_started is not None and now-self.mapping_started>75.:
            self.phase='MAPPING';self.publish_phase();self.planning_event('prior_unavailable_fallback',{})
        if self.phase in ('MAPPING','WALL_MAPPING','INTERIOR_MAPPING'):
            ready=self.mapping_search_transition()
            if ready or (self.phase!='WALL_MAPPING' and self.mapping_complete(grid,raw_options)):
                self.phase='SEARCHING';self.inspected=[];self.visits=[];self.need_spin=False;self.publish_phase()
                self.planning_event('camera_search_started',{'reason':ready or 'frontiers_exhausted','mission_elapsed_s':self.elapsed_wall,'known_interior_fraction':self.prior_status.get('known_interior_fraction'),'remaining_frontiers':len(raw_options),'slam_continues':True});self.get_logger().info('Starting camera search; live SLAM continues.')
            elif not raw_options:
                self.need_spin=now-self.last_spin>=idle_scan_interval
                return
        if self.phase=='WALL_MAPPING' and options:
            from scipy.spatial import cKDTree
            walls,_=long_wall_points(grid,m.info.resolution,origin)
            if len(walls):
                tree=cKDTree(walls)
                for option in options:
                    d=float(tree.query([option['x'],option['y']])[0]);option['score']*=1.5 if d<1.8 else 1.;option['reason']='wall_scout'
                options.sort(key=lambda p:p['score'],reverse=True)
        options=[p for p in options if p['distance']>.35 and not any(math.hypot(p['x']-x,p['y']-y)<.7 for x,y,_ in self.visits)]
        # 카메라에서 추정한 부분 검출을 힌트로 사용한다. 시뮬레이터 정답 좌표는 읽지 않는다.
        views=inspection_goals(grid,m.info.resolution,(o.position.x,o.position.y,yaw_of(o.orientation)),(t.x,t.y),radius=self.get_parameter('clearance_radius').value) if self.cues else []
        cue_goals=[]
        for cue in self.cues:
            if not self.retry_is_useful(cue):continue
            if cue['id'] in self.captured or now<self.capture_retry.get(cue['id'],0.):continue
            for view in views:
                d=math.hypot(view['x']-cue['x'],view['y']-cue['y'])
                if .6<d<1.4 and view['distance']>.3 and not any(math.hypot(view['x']-x,view['y']-y)<.6 for x,y,_ in self.visits):
                    candidate=dict(view);candidate['yaw']=math.atan2(cue['y']-view['y'],cue['x']-view['x']);cue_goals.append(candidate)
        frontier_fallback=options
        if self.phase=='SEARCHING':
            # 경계 위치가 조금 달라져도 새로 볼 경계가 두 배가 되기 전에는 다시 가지 않는다.
            frontier_fallback=[p for p in options if not any(
                math.hypot(p['x']-x,p['y']-y)<1.5 and p['gain']<2*gain
                for x,y,gain in self.frontier_arrivals)]
        if self.phase=='SEARCHING':options=[]
        self.scan_after_goal=bool(cue_goals) and not self.drive_by_search
        if cue_goals:options=sorted(cue_goals,key=lambda p:p['distance'])
        elif self.phase=='SEARCHING' and frontier_fallback and self.coverage_legs_since_frontier>=4:
            options=[dict(frontier_fallback[0],reason='search_frontier')]
        if not options and self.phase in ('MAPPING','WALL_MAPPING','INTERIOR_MAPPING'):
            self.need_spin=now-self.last_spin>=idle_scan_interval
            return  # 제외된 후보는 재시도 대기 시간이 지나면 다시 평가한다.
        if not options:
            self.failed_views=[v for v in self.failed_views if now-v[3]<cooldown]
            view_planning_started=time.monotonic()
            camera=self.last_camera_evidence or {}
            readability=self.surface_readability(grid,camera.get('focal_px'))
            from scipy.ndimage import label
            from scipy.spatial import cKDTree
            spacing = self.travel_history.spacing
            trail = [((col+.5)*spacing,(row+.5)*spacing)
                     for col,row in self.travel_history.counts] if self.drive_by_search else []
            trail_tree = cKDTree(trail) if trail else None
            reachable, _ = label(safe)
            def usable(view):
                r,c=world_to_cell(view['x'],view['y'],origin,m.info.resolution)
                if self.drive_by_search and (
                    math.hypot(view['x'] - t.x, view['y'] - t.y) < .45
                    or any(math.hypot(view['x'] - x, view['y'] - y) < .45
                           for x, y, _ in self.visits)
                    or any(math.hypot(view['x'] - x, view['y'] - y) < .45
                           for x, y in self.completed_transits)
                ):
                    return False
                if view.get('space_probe') and trail_tree is not None:
                    if trail_tree.query((view['x'],view['y']))[0]<1.6:
                        return False
                return (0<=r<grid.shape[0] and 0<=c<grid.shape[1]
                        and reachable[r,c]==reachable[cell] and
                        (view.get('space_probe') or bool(view['surface_keys']-self.observed_surfaces)))

            while self.surface_route and not usable(self.surface_route[0]):
                self.surface_route.pop(0)
            if not self.surface_route:
                camera=self.last_camera_evidence or {}
                self.surface_route, metrics=coverage_route(
                    grid,m.info.resolution,origin,(t.x,t.y),self.observed_surfaces,
                    safe=safe,start_cell=cell,multipliers=multipliers,dispersion_weight=self.get_parameter('coverage_dispersion_weight').value,radius=self.get_parameter('clearance_radius').value,
                    blocked=[v[:3] for v in self.failed_views],completed=self.completed_views,
                    excluded_xy=self.completed_transits,region_visits=self.coverage_sector_visits,
                    trail=trail,
                    focus_xy=self.frontier_focus if self.frontier_focus_remaining else None,
                    view_range=self.get_parameter('camera_view_range').value,
                    face_bins=self.get_parameter('camera_face_bins').value,spacing=.45,
                    camera_offset=camera.get('camera_offset_xy',(0.,0.)),
                    camera_yaw_offset=camera.get('camera_yaw_offset',0.),readability=readability,
                    fov=camera.get('fov',math.radians(65)) if readability is not None else math.radians(65))
                self.planning_event('coverage_route',dict(metrics,wall_seconds=time.monotonic()-view_planning_started))
            options=[]
            while self.surface_route and not usable(self.surface_route[0]):
                self.surface_route.pop(0)
            if self.drive_by_search:
                self.surface_route = [view for view in self.surface_route if usable(view)]
            if self.surface_route:
                if self.drive_by_search and multipliers is not None:
                    distance_grid = grid_travel_distances(
                        safe,cell,m.info.resolution,multipliers=multipliers)
                    for view in self.surface_route:
                        dest=world_to_cell(view['x'],view['y'],origin,m.info.resolution)
                        travel_cost=float(distance_grid[dest])
                        local_cost=float(multipliers[dest]-1.)
                        gain=len(view['surface_keys']-self.observed_surfaces)
                        gap=float(trail_tree.query((view['x'],view['y']))[0]) if trail_tree is not None else 0.
                        visits=self.coverage_sector_visits.get(tuple(view['sector']),0)
                        # An unvisited free-space probe has value even without a predicted wall observation.
                        benefit=gain+4.*min(gap,3.)
                        view.update(travel_cost=travel_cost, local_revisit_cost=local_cost,
                                    trail_gap_m=gap, coverage_sector_visits=visits,
                                    score=benefit/(1.+.20*travel_cost+2.*local_cost+.5*visits))
                    self.surface_route.sort(key=lambda view:view['score'],reverse=True)
                index=0
                if self.frontier_focus_remaining:
                    fx,fy=self.frontier_focus
                    index=next((i for i,v in enumerate(self.surface_route)
                                if usable(v) and math.hypot(v['x']-fx,v['y']-fy)<=4.),None)
                    if index is None:
                        self.frontier_focus_remaining=0
                        index=0
                stop=self.surface_route.pop(index)
                options=[{key:value for key,value in stop.items() if key!='surface_keys'}]
                camera=self.last_camera_evidence or {}
                unseen=stop['surface_keys']-self.observed_surfaces
                if self.drive_by_search or not stop.get('directed_only'):
                    heading,hits,distance=transit_camera_view(
                        grid,m.info.resolution,origin,safe,cell,stop,
                        camera_offset=camera.get('camera_offset_xy',(0.,0.)),
                        camera_yaw_offset=camera.get('camera_yaw_offset',0.),
                        view_range=self.get_parameter('camera_view_range').value,
                        face_bins=self.get_parameter('camera_face_bins').value,fov=camera.get('fov',1.1),readability=readability)
                    if self.drive_by_search:
                        unseen = (unseen | hits) - self.observed_surfaces
                        if heading is None:
                            heading = math.atan2(stop['y'] - t.y, stop['x'] - t.x)
                            distance = stop['distance']
                    overlap=len(unseen & hits)
                    if heading is not None and (self.drive_by_search or overlap>=max(1,math.ceil(.5*len(unseen)))):
                        options[0].update(yaw=heading,distance=distance,search_view=False,
                                          reason='surface_transit',predicted_transit_bins=overlap)
                        self.transit_observation=(stop,unseen)

            if options and options[0].get('reason')=='coverage_revisit' and not self.first_pass_complete:
                self.first_pass_complete=True
                self.planning_event('first_pass_complete',{'deferred_capture_ids':sorted(self.capture_failed)})
            if not options:
                self.first_pass_complete=True
                options=frontier_fallback
            if not options:
                self.need_spin=now-self.last_spin>=idle_scan_interval;return
            self.scan_after_goal=False  # 목표 방향에 카메라 방향이 포함돼 있으므로 별도로 한 바퀴 돌지 않는다.
        self.inspected.append((t.x,t.y))
        p=options[0]
        self.navigate(p)

    def planning_event(self,event,p):
        record={'event':event,'elapsed_wall':self.elapsed_wall,'phase':self.phase,
                'goal':p,'visited_sectors':len(self.sector_visits),'completed_views':len(self.completed_views),'camera_evidence_frames':self.camera_evidence_count,
                'tracked_travel_m':self.travel_history.distance,
                'tracked_revisited_m':self.travel_history.revisited_distance}
        self.get_logger().info('Planning '+json.dumps(record))
        if self.output is None:return
        try:
            self.output.mkdir(parents=True,exist_ok=True)
            with (self.output/'planning_decisions.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
            if event in ('selected', 'capture_cost_updated'):
                history = self.travel_history
                snapshot = {'time': self.elapsed_wall, 'goal_id': p.get('goal_id'),
                            'radius_m': self.get_parameter('revisit_radius_m').value,
                            'sigma_m': self.get_parameter('revisit_sigma_m').value,
                            'capture_radius_m': self.get_parameter('captured_marker_radius_m').value,
                            'capture_weight': self.get_parameter('captured_marker_weight').value,
                            'captures': [{'id': mid, 'xy': xy} for mid, xy in self.capture_positions.items()],
                            'sample_spacing_m': history.sample_spacing, 'samples': history.samples,
                            'cell_m': history.spacing, 'weight': self.get_parameter('revisit_weight').value,
                            'visits': [[x, y, min(count, 3)]
                                       for (x, y), count in history.counts.items()]}
                with (self.output/'travel_weights.jsonl').open('a') as f:
                    f.write(json.dumps(snapshot, separators=(',', ':')) + '\n')
            state={'completed_views':self.completed_views,'sector_visits':[{'sector':list(k),'visits':v} for k,v in self.sector_visits.items()]}
            (self.output/'coverage_state.json').write_text(json.dumps(state,indent=2))
        except OSError as exc:self.get_logger().warning(f'Planning log could not be saved: {exc}')

    def navigate(self,p):
        self.goal_sequence+=1;p=dict(p,goal_id=self.goal_sequence)
        p.setdefault('reason','marker_front' if self.inspection_target is not None else 'frontier')
        self.active_goal=dict(p);self.planning_event('selected',p)
        g=NavigateToPose.Goal()
        g.behavior_tree=str(self.bt_directory/('navigate_inspect.xml' if self.inspection_target is not None or p.get('search_view') or p.get('reason')=='small_marker_reobserve' or self.scan_after_goal else 'navigate_transit.xml'))
        g.pose.header.frame_id='map';g.pose.header.stamp=self.get_clock().now().to_msg();g.pose.pose.position.x=p['x'];g.pose.pose.position.y=p['y'];g.pose.pose.orientation.z=math.sin(p['yaw']/2);g.pose.pose.orientation.w=math.cos(p['yaw']/2)
        self.get_logger().info(f'Navigation goal ({p["x"]:.2f}, {p["y"]:.2f}), distance {p["distance"]:.2f} m')
        self.send(self.nav,g,'navigate')

    def close(self):
        if self.goal_handle:self.goal_handle.cancel_goal_async()


def main():main_node(Explorer)
