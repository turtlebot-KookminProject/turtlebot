"""Frontier navigation with Nav2 collision-aware scan rotations and action cancellation."""
import json,math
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
from nav2_msgs.action import NavigateToPose,Spin
from std_msgs.msg import String
from tf2_ros import Buffer,TransformListener,TransformException
from .core import frontier_goals,inspection_goals,NavigationProgress,navigation_mask,world_to_cell,reliable_marker_hint
from .inspection import marker_view_goal
from .wall_prior import long_wall_points
from .search_views import search_view_goals,visible_surfaces,sector_key
from .ros_utils import yaw_of,main_node


class Explorer(Node):
    def __init__(self):
        super().__init__('explorer')
        for k,v in {'clearance_radius':.32,'progress_timeout':20.0,'retry_cooldown':45.0,'scan_interval':60.0,'capture_timeout':3.0,'mapping_min_duration':45.0,'mapping_settle_duration':15.0,'min_frontier_length':.6,'mapping_growth_area':.25,'search_sector_size':4.0,'prior_enabled':False}.items():self.declare_parameter(k,v)
        self.running=False;self.map=None;self.goal_handle=None;self.pending=False;self.kind=None;self.action_started=0.;self.visits=[];self.need_spin=False;self.last_spin=-math.inf;self.inspected=[];self.cues=[];self.run_id='';self.progress=None;self.cancel_requested=False;self.scan_after_goal=False;self.inspection_target=None;self.inspection_stage='';self.inspection_started=0.;self.inspection_goal=None;self.capture_retry={};self.captured=set();self.capture_enabled=True;self.capture_failed=set();self.first_pass_complete=False;self.last_robot_xy=None
        self.coverage_sweep=None;self.active_sweep=None;self.completed_views=[];self.sector_visits={};self.output=None;self.goal_sequence=0;self.elapsed_wall=0.
        self.map_resolution_for_completion=.05
        self.last_camera_evidence=None;self.camera_evidence_count=0
        self.bt_directory=Path(get_package_share_directory('osp_exploration'))/'config'
        self.observed_surfaces=set();self.active_goal=None;self.failed_views=[];self.view_hold_until=0.
        self.prior_locked=False;self.prior_status={}
        self.phase='MAPPING';self.mapping_started=None;self.frontiers_empty_since=None;self.mapping_known_peak=0
        self.tf=Buffer();self.listener=TransformListener(self.tf,self)
        self.nav=ActionClient(self,NavigateToPose,'navigate_to_pose');self.spin=ActionClient(self,Spin,'spin')
        qos=QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(OccupancyGrid,'map',self.on_map,qos)
        self.create_subscription(String,'camera/observations',self.on_camera_observation,10)
        self.create_subscription(String,'mission/status',self.on_state,qos)
        self.create_subscription(String,'/prior/status',self.on_prior,qos)
        self.create_subscription(String,'detected_markers',self.on_detections,qos)
        self.create_subscription(String,'marker_captures',self.on_captures,qos)
        self.phase_pub=self.create_publisher(String,'mission/exploration_phase',qos)
        self.inspection_pub=self.create_publisher(String,'mission/inspection',10)
        self.create_timer(.5,self.tick,clock=Clock(clock_type=ClockType.STEADY_TIME))

    def on_map(self,msg):
        self.map=msg;self.map_resolution_for_completion=msg.info.resolution

    def on_state(self,msg):
        state=json.loads(msg.data);self.run_id=state['run_id'];self.elapsed_wall=state.get('elapsed',0.);self.output=Path(state['output_dir']) if state.get('output_dir') else None;running=state['state']=='RUNNING';self.capture_enabled=state.get('require_captures',True)
        if self.running and not running and self.goal_handle:self.goal_handle.cancel_goal_async()
        if running and not self.running:
            self.capture_failed.clear();self.first_pass_complete=False;self.last_robot_xy=None
            self.last_camera_evidence=None;self.camera_evidence_count=0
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
        # Require both exhausted reachable frontiers and stable known area.
        if actionable_frontiers or known>self.mapping_known_peak+max(20,int(self.get_parameter('mapping_growth_area').value/self.map_resolution_for_completion**2)):
            self.frontiers_empty_since=None
        self.mapping_known_peak=max(self.mapping_known_peak,known)
        if actionable_frontiers:return False
        if self.frontiers_empty_since is None:self.frontiers_empty_since=now
        return (self.mapping_started is not None and
                now-self.mapping_started>=self.get_parameter('mapping_min_duration').value and
                now-self.frontiers_empty_since>=self.get_parameter('mapping_settle_duration').value)

    def on_camera_observation(self,msg):
        data=json.loads(msg.data)
        if not self.running or data.get('run_id')!=self.run_id or self.map is None:return
        age=self.now()-data['stamp']
        if not 0.<=age<=.75:return
        pose=data['pose'];m=self.map;o=m.info.origin
        grid=np.asarray(m.data,dtype=np.int16).reshape(m.info.height,m.info.width)
        self.observed_surfaces.update(visible_surfaces(grid,m.info.resolution,
            (o.position.x,o.position.y,yaw_of(o.orientation)),pose,fov=data['fov']))
        self.last_camera_evidence=data;self.camera_evidence_count+=1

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
        for m in data['markers']:
            if m['observations']<2 or m.get('captured',False):continue
            age=self.now()-m.get('last_seen',0.)
            persistent=reliable_marker_hint(m) and 0.<=age<=600.
            if m['confirmed'] or 0.<=age<3. or persistent:self.cues.append(m)
        # Current observations first; persistent hints are reobserved, not
        # promoted to confirmed or treated as fresh capture evidence.
        self.cues.sort(key=lambda m:self.now()-m.get('last_seen',0.))

    def on_captures(self,msg):
        data=json.loads(msg.data)
        if data.get('run_id')==self.run_id:self.captured={c['id'] for c in data.get('captures',[])}

    def inspection_status(self,stage):
        self.inspection_pub.publish(String(data=json.dumps({'run_id':self.run_id,'id':self.inspection_target,
            'stage':stage,'not_before':self.inspection_started,'goal':self.inspection_goal})))

    def now(self):return self.get_clock().now().nanoseconds/1e9

    def feedback(self,msg):
        pose=getattr(msg.feedback,'current_pose',None)
        if pose is not None and pose.header.frame_id=='map':
            self.last_robot_xy=(pose.pose.position.x,pose.pose.position.y)
        if self.kind=='navigate' and self.progress is not None:
            distance=float(msg.feedback.distance_remaining)
            # Nav2 can publish a default zero before its first path is available.
            if distance>0.:self.progress.update(distance,self.now())

    def send(self,client,goal,kind):
        self.pending=True;self.kind=kind;self.action_started=self.now();self.cancel_requested=False;self.progress=NavigationProgress(self.action_started)
        future=client.send_goal_async(goal,feedback_callback=self.feedback) if kind=='navigate' else client.send_goal_async(goal)
        future.add_done_callback(self.accepted)

    def accepted(self,future):
        self.pending=False
        try:self.goal_handle=future.result()
        except Exception as exc:self.get_logger().warning(str(exc));self.goal_handle=None;return
        if not self.goal_handle.accepted:
            self.get_logger().warning(f'{self.kind} goal rejected; retrying after navigation activation.')
            self.goal_handle=None;self.kind=None;return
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
            is_view=p.get('search_view') or self.inspection_target is not None
            if succeeded and is_view and self.map is not None and self.has_camera_arrival(p):
                m=self.map;o=m.info.origin;grid=np.asarray(m.data,dtype=np.int16).reshape(m.info.height,m.info.width)
                self.completed_views.append((p['x'],p['y'],p['yaw']))
                sector=sector_key(p['x'],p['y'],self.get_parameter('search_sector_size').value)
                self.sector_visits[sector]=self.sector_visits.get(sector,0)+1
                if p.get('search_view'):
                    self.view_hold_until=self.now()+1.0
                    if p.get('sector_visits',0)==0:
                        size=self.get_parameter('search_sector_size').value
                        bearing=math.atan2((sector[1]+.5)*size-p['y'],(sector[0]+.5)*size-p['x'])
                        delta=math.atan2(math.sin(bearing-p['yaw']),math.cos(bearing-p['yaw']))
                        self.coverage_sweep={'pose':(p['x'],p['y'],p['yaw']),'angle':math.copysign(math.pi/2,delta)}
            elif not succeeded and p.get('search_view'):
                self.failed_views.append((p['x'],p['y'],p['yaw'],self.now()))
            self.planning_event('result',dict(p,succeeded=succeeded))
        if self.kind=='sweep' and self.active_sweep is not None:
            sweep=self.active_sweep;self.active_sweep=None
            # Surface coverage is received from actual RGB-D frames during
            # the sweep; never synthesize observations at interpolated poses.
            self.planning_event('sweep_result',dict(sweep,succeeded=succeeded))
        # Camera inspection needs a scan; frontier travel does not need a full
        # revolution after every arrival, failure, or cancellation.
        if self.kind=='navigate' and self.inspection_target is not None:
            if succeeded:
                self.inspection_stage='capture';self.inspection_started=self.now();self.inspection_status('capture')
                self.get_logger().info(f'Stopped for frontal RGB capture: marker {self.inspection_target}')
            else:
                self.capture_failed.add(self.inspection_target);self.capture_retry[self.inspection_target]=self.now()+10.;self.inspection_status('idle')
                self.inspection_target=None;self.inspection_stage=''
        elif self.kind=='navigate':
            self.need_spin=succeeded and self.scan_after_goal and self.now()-self.last_spin>=self.get_parameter('scan_interval').value
        self.goal_handle=None;self.kind=None;self.progress=None

    def retry_is_useful(self,cue):
        if cue['id'] not in self.capture_failed or self.first_pass_complete:return True
        # Failed capture must not pull the robot across the room repeatedly.
        return (self.last_robot_xy is not None and 'x' in cue and 'y' in cue and
                math.hypot(cue['x']-self.last_robot_xy[0],cue['y']-self.last_robot_xy[1])<2.5)

    def tick(self):
        if not self.running:return
        if self.now()<self.view_hold_until:return
        if self.inspection_stage=='capture':
            if self.inspection_target in self.captured or self.now()-self.inspection_started>self.get_parameter('capture_timeout').value:
                if self.inspection_target not in self.captured:
                    self.get_logger().warning(f'Frontal capture not yet valid for {self.inspection_target}; repositioning later.')
                    self.capture_failed.add(self.inspection_target)
                    self.capture_retry[self.inspection_target]=self.now()+60.
                self.inspection_status('idle');self.inspection_stage='';self.inspection_target=None
            else:
                self.inspection_status('capture');return
        # A newly observed target takes priority over frontier travel.
        available=[m for m in (self.cues if self.phase=='SEARCHING' else []) if m['id'] not in self.captured and 'normal_x' in m and self.now()>=self.capture_retry.get(m['id'],0.) and self.retry_is_useful(m)]
        if self.goal_handle and self.inspection_target is None and available and not self.cancel_requested:
            self.goal_handle.cancel_goal_async();self.cancel_requested=True
        if self.goal_handle or self.pending:
            if self.goal_handle and not self.cancel_requested:
                stalled=self.kind=='navigate' and self.progress.stalled(self.now(),self.get_parameter('progress_timeout').value)
                scan_expired=self.kind in ('spin','sweep') and self.now()-self.action_started>45.
                if stalled or scan_expired:
                    self.get_logger().warning(f'Cancelling {self.kind}: '+('no path progress' if stalled else 'scan timeout'))
                    self.goal_handle.cancel_goal_async();self.cancel_requested=True
            return
        if self.map is None or not self.nav.server_is_ready() or not self.spin.server_is_ready():return
        if available:self.coverage_sweep=None
        if self.coverage_sweep is not None and not available:
            self.active_sweep=self.coverage_sweep;self.coverage_sweep=None
            g=Spin.Goal();g.target_yaw=self.active_sweep['angle'];g.time_allowance.sec=15
            self.planning_event('sweep',self.active_sweep);self.send(self.spin,g,'sweep');return
        if self.need_spin and not available:
            g=Spin.Goal();g.target_yaw=2*math.pi;g.time_allowance.sec=40
            self.send(self.spin,g,'spin');self.need_spin=False;self.last_spin=self.now();return
        try:t=self.tf.lookup_transform('map','base_link',Time()).transform.translation
        except TransformException:return
        self.last_robot_xy=(t.x,t.y)
        m=self.map;o=m.info.origin
        grid=np.asarray(m.data,dtype=np.int16).reshape(m.info.height,m.info.width)
        origin=(o.position.x,o.position.y,yaw_of(o.orientation))
        cell=world_to_cell(t.x,t.y,origin,m.info.resolution)
        safe=navigation_mask(grid,m.info.resolution,cell,self.get_parameter('clearance_radius').value)
        if not (0<=cell[0]<grid.shape[0] and 0<=cell[1]<grid.shape[1]) or not safe[cell]:
            self.frontiers_empty_since=None
            self.get_logger().warning('Current pose lacks a collision-safe escape; mapping is not complete.',throttle_duration_sec=10.)
            return
        for cue in available:
            p=marker_view_goal(grid,m.info.resolution,(o.position.x,o.position.y,yaw_of(o.orientation)),(t.x,t.y),cue,self.get_parameter('clearance_radius').value)
            if p is not None:
                self.inspection_target=cue['id'];self.inspection_stage='approach';self.inspection_goal=p
                self.need_spin=False;self.inspection_status('approach')
                self.visits.append((p['x'],p['y'],self.now()));self.inspected.append((p['x'],p['y']))
                self.get_logger().info(f'Approaching marker {cue["id"]} front at ({p["x"]:.2f}, {p["y"]:.2f})')
                self.navigate(p);return
            self.capture_retry[cue['id']]=self.now()+5.
        options=frontier_goals(grid,m.info.resolution,(o.position.x,o.position.y,yaw_of(o.orientation)),(t.x,t.y),radius=self.get_parameter('clearance_radius').value,
                               min_cells=max(4,math.ceil(self.get_parameter('min_frontier_length').value/m.info.resolution)))
        now=self.now();cooldown=self.get_parameter('retry_cooldown').value
        self.visits=[v for v in self.visits if now-v[2]<cooldown]
        raw_options=[p for p in options if p['distance']>.35]
        if self.phase=='WALL_MAPPING' and not self.prior_locked and self.mapping_started is not None and now-self.mapping_started>75.:
            self.phase='MAPPING';self.publish_phase();self.planning_event('prior_unavailable_fallback',{})
        if self.phase in ('MAPPING','WALL_MAPPING','INTERIOR_MAPPING'):
            if self.phase!='WALL_MAPPING' and self.mapping_complete(grid,raw_options):
                self.phase='SEARCHING';self.inspected=[];self.visits=[];self.need_spin=False;self.publish_phase()
                self.get_logger().info('Mapping complete: starting map-based target search.')
            elif not raw_options:
                self.need_spin=now-self.last_spin>=self.get_parameter('scan_interval').value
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
        # Use camera-estimated partial detections as cues, never scenario truth.
        views=inspection_goals(grid,m.info.resolution,(o.position.x,o.position.y,yaw_of(o.orientation)),(t.x,t.y),radius=self.get_parameter('clearance_radius').value) if self.cues and self.phase=='SEARCHING' else []
        cue_goals=[]
        for cue in (self.cues if self.phase=='SEARCHING' else []):
            if not self.retry_is_useful(cue):continue
            if cue['id'] in self.captured or now<self.capture_retry.get(cue['id'],0.):continue
            for view in views:
                d=math.hypot(view['x']-cue['x'],view['y']-cue['y'])
                if .6<d<1.4 and view['distance']>.3 and not any(math.hypot(view['x']-x,view['y']-y)<.6 for x,y,_ in self.visits):
                    candidate=dict(view);candidate['yaw']=math.atan2(cue['y']-view['y'],cue['x']-view['x']);cue_goals.append(candidate)
        frontier_fallback=options
        if self.phase=='SEARCHING':options=[]
        self.scan_after_goal=bool(cue_goals)
        if cue_goals:options=sorted(cue_goals,key=lambda p:p['distance'])
        if not options and self.phase in ('MAPPING','WALL_MAPPING','INTERIOR_MAPPING'):
            return  # Cooldown is not mapping completion; retry frontiers later.
        if not options:
            self.failed_views=[v for v in self.failed_views if now-v[3]<cooldown]
            options=search_view_goals(grid,m.info.resolution,origin,(t.x,t.y),self.observed_surfaces,
                                      radius=self.get_parameter('clearance_radius').value,
                                      blocked=[v[:3] for v in self.failed_views],
                                      completed=self.completed_views,sector_visits=self.sector_visits,
                                      sector_size=self.get_parameter('search_sector_size').value)
            if options and options[0].get('reason')=='coverage_revisit' and not self.first_pass_complete:
                self.first_pass_complete=True
                self.planning_event('first_pass_complete',{'deferred_capture_ids':sorted(self.capture_failed)})
            if not options:
                self.first_pass_complete=True
                options=frontier_fallback
            if not options:
                self.need_spin=now-self.last_spin>=self.get_parameter('scan_interval').value;return
            self.scan_after_goal=False  # Goal yaw already points the camera; no full spin.
        self.inspected.append((t.x,t.y))
        p=options[0];self.visits.append((p['x'],p['y'],now))
        self.navigate(p)

    def planning_event(self,event,p):
        record={'event':event,'elapsed_wall':self.elapsed_wall,'phase':self.phase,
                'goal':p,'visited_sectors':len(self.sector_visits),'completed_views':len(self.completed_views),'camera_evidence_frames':self.camera_evidence_count}
        self.get_logger().info('Planning '+json.dumps(record))
        if self.output is None:return
        try:
            self.output.mkdir(parents=True,exist_ok=True)
            with (self.output/'planning_decisions.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
            state={'completed_views':self.completed_views,'sector_visits':[{'sector':list(k),'visits':v} for k,v in self.sector_visits.items()]}
            (self.output/'coverage_state.json').write_text(json.dumps(state,indent=2))
        except OSError as exc:self.get_logger().warning(f'Planning log could not be saved: {exc}')

    def navigate(self,p):
        self.goal_sequence+=1;p=dict(p,goal_id=self.goal_sequence)
        p.setdefault('reason','marker_front' if self.inspection_target is not None else 'frontier')
        self.active_goal=dict(p);self.planning_event('selected',p)
        g=NavigateToPose.Goal()
        g.behavior_tree=str(self.bt_directory/('navigate_inspect.xml' if self.inspection_target is not None or p.get('search_view') or self.scan_after_goal else 'navigate_transit.xml'))
        g.pose.header.frame_id='map';g.pose.header.stamp=self.get_clock().now().to_msg();g.pose.pose.position.x=p['x'];g.pose.pose.position.y=p['y'];g.pose.pose.orientation.z=math.sin(p['yaw']/2);g.pose.pose.orientation.w=math.cos(p['yaw']/2)
        self.get_logger().info(f'Navigation goal ({p["x"]:.2f}, {p["y"]:.2f}), distance {p["distance"]:.2f} m')
        self.send(self.nav,g,'navigate')

    def close(self):
        if self.goal_handle:self.goal_handle.cancel_goal_async()


def main():main_node(Explorer)
