"""Explicit start, 600-second deadline, map/marker files, RViz annotations."""
import csv,json,math,time,uuid
from pathlib import Path
import numpy as np
import yaml
from ament_index_python.packages import get_package_share_directory
from rclpy.node import Node
from rclpy.clock import Clock,ClockType
from rclpy.qos import QoSProfile,DurabilityPolicy
from std_srvs.srv import Trigger
from std_msgs.msg import String
from nav_msgs.msg import OccupancyGrid
from visualization_msgs.msg import Marker,MarkerArray
from tf2_ros import Buffer,TransformListener,TransformException
from rclpy.time import Time
from .core import save_grid,atomic_json,reliable_marker_hint,same_marker_position,footprint_cells,world_to_cell
from .ros_utils import yaw_of,main_node
from .target_visualization import target_annotations
from .experiment_paths import allocate_experiment_directory
from .rollout_viewer import export_rollout


class Mission(Node):
    def __init__(self):
        super().__init__('mission')
        for k,v in {'duration':600.0,'target_count':3,'output_dir':'results','auto_start':False,'require_captures':True,'start_footprint_radius':0.0,'start_delay':0.0,'marker_backend':'opencv'}.items():self.declare_parameter(k,v)
        self.seen_markers={};self.last_visual=0.;self.perception_pipeline={}
        self.phase='MAPPING';self.mapping_snapshot_saved=False;self.state='WAITING';self.reason='';self.run_id=uuid.uuid4().hex[:12];self.started=None;self.finished_elapsed=None;self.start_pose=None;self.map=None;self.markers={};self.captures={};self.last_save=0
        self.output=allocate_experiment_directory(self.get_parameter('output_dir').value,self.run_id)
        self.qos=QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.pub=self.create_publisher(String,'mission/status',self.qos)
        self.visual=self.create_publisher(MarkerArray,'target_markers',self.qos)
        self.tf=Buffer();self.listener=TransformListener(self.tf,self)
        self.create_subscription(OccupancyGrid,'map',self.on_map,self.qos)
        self.create_subscription(String,'mission/exploration_phase',self.on_phase,self.qos)
        self.create_subscription(String,'detected_markers',self.on_markers,self.qos)
        self.create_subscription(String,'marker_captures',self.on_captures,self.qos)
        self.nav_active_client=self.create_client(Trigger,'lifecycle_manager_navigation/is_active')
        self.nav_active_future=None
        self.nav_check_at=-float('inf')
        self.nav_active=False
        self.create_service(Trigger,'mission/start',self.start)
        self.create_service(Trigger,'mission/stop',self.stop)
        self.create_service(Trigger,'mission/save',self.save_service)
        # Real time matches the PDF's demonstration deadline even if /clock pauses.
        self.timer=self.create_timer(.1,self.tick,clock=Clock(clock_type=ClockType.STEADY_TIME))
        self.wait_reason='Waiting for SLAM /map.'
        self.last_wait_log=0.
        self.last_readiness_check=-float('inf')
        self.start_deadline = None
        self.get_logger().info('Automatic start enabled; waiting for SLAM and TF.' if self.get_parameter('auto_start').value else 'Waiting for /mission/start; movement is disabled.')

    def on_map(self,msg):self.map=msg

    def on_phase(self,msg):
        data=json.loads(msg.data)
        if data.get('run_id')!=self.run_id or self.state!='RUNNING':return
        phase=data.get('phase')
        if phase not in ('MAPPING','WALL_MAPPING','INTERIOR_MAPPING','SEARCHING'):return
        if phase=='SEARCHING' and not self.mapping_snapshot_saved:
            if self.map is None:return
            m=self.map;o=m.info.origin
            try:
                save_grid(self.output/'mapping',np.array(m.data).reshape(m.info.height,m.info.width),
                          m.info.resolution,(o.position.x,o.position.y,yaw_of(o.orientation)))
                self.mapping_snapshot_saved=True
            except OSError as exc:
                self.get_logger().error(f'Mapping snapshot failed: {exc}')
        self.phase=phase;self.publish_status();self.maybe_complete()

    def on_markers(self,msg):
        data=json.loads(msg.data)
        if data.get('run_id')!=self.run_id or data.get('frame_id')!='map' or self.state!='RUNNING':return
        self.perception_pipeline=data.get('frame_pipeline',{})
        now=self.get_clock().now().nanoseconds/1e9
        self.seen_markers={mid:m for mid,m in self.seen_markers.items() if m.get('confirmed',False) or mid in self.captures or now-m.get('last_seen',now)<=5. or (reliable_marker_hint(m) and now-m.get('last_seen',now)<=600.)}
        for m in data['markers']:
            if not m.get('confirmed',False) and (m.get('observations',0)<3 or (now-m.get('last_seen',now)>5. and not (reliable_marker_hint(m) and now-m.get('last_seen',now)<=600.))):continue
            if all(np.isfinite(m[k]) for k in ['x','y','z']):
                self.seen_markers[m['id']]=dict(m,last_seen=m.get('last_seen',now))
                if m['confirmed'] and not any(
                    other_id!=m['id'] and same_marker_position(
                        [m[k] for k in ('x','y','z')],[other[k] for k in ('x','y','z')])
                    for other_id,other in self.markers.items()
                ):
                    self.markers[m['id']]=m
        self.draw()
        self.maybe_complete()

    def on_captures(self,msg):
        data=json.loads(msg.data)
        if data.get('run_id')!=self.run_id or self.state!='RUNNING':return
        for record in data.get('captures',[]):
            if record['id'] in self.markers and Path(record.get('image','')).is_file() and Path(record.get('metadata','')).is_file():self.captures[record['id']]=record
        self.draw();self.maybe_complete()

    def maybe_complete(self):
        if self.phase!='SEARCHING':return
        required=self.get_parameter('target_count').value
        if len(self.markers)>=required and (not self.get_parameter('require_captures').value or len(self.markers.keys() & self.captures.keys())>=required):
            self.finish('all_targets_captured' if self.get_parameter('require_captures').value else 'all_targets_found')

    def update_nav_readiness(self):
        now=time.monotonic()
        if self.nav_active_future is not None:
            if self.nav_active_future.done():
                try:
                    self.nav_active=bool(self.nav_active_future.result().success)
                except Exception:
                    self.nav_active=False
                self.nav_active_future=None
            elif now-self.nav_check_at>=1.:
                self.nav_active_future.cancel()
                self.nav_active_future=None
                self.nav_active=False
        if not self.nav_active_client.service_is_ready():
            self.nav_active=False
        elif self.nav_active_future is None and now-self.nav_check_at>=.25:
            self.nav_active_future=self.nav_active_client.call_async(Trigger.Request())
            self.nav_check_at=now

    def start_readiness(self):
        if self.map is None:
            return None, 'Waiting for SLAM /map.'
        try:
            transform = self.tf.lookup_transform('map', 'base_link', Time()).transform
        except TransformException:
            return None, 'Waiting for map->base_link TF.'
        pose = transform.translation
        yaw = yaw_of(transform.rotation)
        if abs(pose.x) > .35 or abs(pose.y) > .35 or abs(yaw) > .35:
            return None, 'Map origin must be initial robot pose. Restart fresh SLAM and keep robot stationary.'
        radius = self.get_parameter('start_footprint_radius').value
        if radius > 0:
            info = self.map.info
            origin = info.origin
            cell = world_to_cell(pose.x, pose.y,
                                 (origin.position.x, origin.position.y, yaw_of(origin.orientation)),
                                 info.resolution)
            if not (0 <= cell[0] < info.height and 0 <= cell[1] < info.width):
                return None, 'Robot pose is outside the SLAM map.'
            grid = np.asarray(self.map.data).reshape(info.height, info.width)
            if np.any(footprint_cells(grid, info.resolution, cell, radius) > 25):
                return None, 'SLAM 지도에서 로봇 외곽 안에 장애물이 감지됐습니다. 주변을 확인하고, 위치를 옮긴 뒤 새 SLAM 세션으로 시작하세요.'
        if not self.nav_active or not self.nav_active_client.service_is_ready():
            return None, 'Waiting for Nav2 lifecycle to become active.'
        return {'x': pose.x, 'y': pose.y, 'yaw': yaw}, ''

    def start(self,request,response):
        if self.state != 'WAITING':
            response.message = 'Run already started; restart launch for a new run.'
            return response
        delay = self.get_parameter('start_delay').value
        if delay > 0 and not self.get_parameter('auto_start').value:
            if self.start_deadline is None:
                self.start_deadline = time.monotonic() + delay
                self.publish_status()
            response.success = True
            response.message = f'출발 예약 · {self.start_remaining()}초 안에 로봇 주변에서 물러나세요.'
            return response
        response.success = self.begin()
        response.message = str(self.output) if response.success else self.wait_reason
        return response

    def start_remaining(self):
        if self.start_deadline is None:
            return None
        return max(1, math.ceil(self.start_deadline - time.monotonic()))

    def begin(self):
        self.start_pose, self.wait_reason = self.start_readiness()
        if self.start_pose is None:
            return False
        self.started = time.monotonic()
        self.state = 'RUNNING'
        self.publish_status()
        return True

    def stop(self,request,response):
        if self.start_deadline is not None:
            self.start_deadline = None
            self.wait_reason = '출발 예약을 취소했습니다.'
            response.message = self.wait_reason
        elif self.state == 'RUNNING':
            self.finish('operator_stop')
            response.message = self.state
        else:
            response.message = self.state
        response.success = True
        return response

    def save_service(self,request,response):
        try:self.save();response.success=True;response.message=str(self.output)
        except OSError as e:response.message=str(e)
        return response

    def elapsed(self):return self.finished_elapsed if self.finished_elapsed is not None else 0. if self.started is None else time.monotonic()-self.started

    def publish_status(self):
        self.pub.publish(String(data=json.dumps({'state':self.state,'phase':self.phase,'reason':self.reason,'run_id':self.run_id,
            'waiting_reason':self.wait_reason if self.state=='WAITING' else '',
            'start_in_s':self.start_remaining(),
            'elapsed':self.elapsed(),'duration':self.get_parameter('duration').value,'target_count':self.get_parameter('target_count').value,'seen':len(self.seen_markers),'found':len(self.markers),'captured':len(self.captures),'require_captures':self.get_parameter('require_captures').value,'output_dir':str(self.output)})))

    def tick(self):
        if time.monotonic()-self.last_visual>1.:
            self.draw();self.last_visual=time.monotonic()
        if self.state=='WAITING':
            self.update_nav_readiness()
            now = time.monotonic()
            if self.start_deadline is not None and now >= self.start_deadline:
                self.start_deadline = None
                self.last_readiness_check = now
                if not self.begin():
                    self.get_logger().warning(f'Scheduled start blocked: {self.wait_reason}')
            elif self.start_deadline is None and now - self.last_readiness_check >= 1.:
                self.last_readiness_check = now
                _, self.wait_reason = self.start_readiness()
        if self.get_parameter('auto_start').value and self.state=='WAITING':
            response=self.start(None,Trigger.Response())
            self.wait_reason=response.message
            if response.success:self.get_logger().info(f'Mission started automatically; results: {self.output}')
            elif time.monotonic()-self.last_wait_log>5:
                self.get_logger().info(f'Automatic start waiting: {response.message}')
                self.last_wait_log=time.monotonic()
        if self.state=='RUNNING' and self.elapsed()>=self.get_parameter('duration').value:self.finish('timeout')
        if self.state=='RUNNING' and time.monotonic()-self.last_save>5:
            self.safe_save();self.last_save=time.monotonic()
        self.publish_status()

    def finish(self,reason):
        self.finished_elapsed=self.elapsed();self.state='FINISHED';self.reason=reason
        try:self.publish_status()
        except Exception:pass  # ROS context may already be stopped on SIGINT.
        self.safe_save()
        if (self.output / 'map.yaml').is_file():
            template = Path(get_package_share_directory('osp_exploration')) / 'web' / 'rollout_viewer.html'
            try:
                export_rollout(self.output, template_path=template)
            except (OSError, ValueError, yaml.YAMLError, TypeError, KeyError) as exc:
                self.get_logger().warning(f'Rollout map export failed: {exc}')
        self.get_logger().info(f'Mission finished: {reason}; results: {self.output}')

    def safe_save(self):
        try:self.save()
        except OSError as exc:self.get_logger().error(f'Result save failed (mission remains stopped): {exc}')

    def save(self):
        self.output.mkdir(parents=True,exist_ok=True)
        if self.map is not None:
            m=self.map;o=m.info.origin
            save_grid(self.output,np.array(m.data).reshape(m.info.height,m.info.width),m.info.resolution,(o.position.x,o.position.y,yaw_of(o.orientation)))
        atomic_json(self.output/'observed_markers.json',{'frame_id':'map','markers':list(self.seen_markers.values())})
        records=sorted(self.markers.values(),key=lambda m:m['id'])
        atomic_json(self.output/'markers.json',{'frame_id':'map','markers':records})
        temp=self.output/'markers.csv.tmp'
        with temp.open('w',newline='') as f:
            writer=csv.writer(f);writer.writerow(['ID','x','y']);writer.writerows((m['id'],m['x'],m['y']) for m in records)
        temp.replace(self.output/'markers.csv')
        atomic_json(self.output/'mission.json',{'run_id':self.run_id,'state':self.state,'phase':self.phase,'mapping_snapshot_saved':self.mapping_snapshot_saved,'reason':self.reason,
                    'elapsed_seconds':self.elapsed(),'start_pose_map':self.start_pose,'found':len(records),
                    'captured':len(self.captures),'captures':list(self.captures.values()),
                    'target_count':self.get_parameter('target_count').value,'time_basis':'steady_wall_clock',
                    'map_available':self.map is not None,'marker_backend':self.get_parameter('marker_backend').value,'perception_pipeline':self.perception_pipeline})

    def draw(self):
        self.visual.publish(target_annotations(self.seen_markers,set(self.captures),self.get_clock().now().to_msg()))

    def close(self):
        if self.state=='RUNNING':self.finish('shutdown')


def main():main_node(Mission)
