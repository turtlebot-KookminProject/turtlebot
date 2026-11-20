"""Asynchronous wall registration and conservative planning-map fusion."""
import copy,json,math,time,hashlib,shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from rclpy.node import Node
from rclpy.qos import QoSProfile,DurabilityPolicy
from nav_msgs.msg import OccupancyGrid
from std_msgs.msg import String
from ament_index_python.packages import get_package_share_directory
from .wall_prior import WallPrior,long_wall_points,grid_points
from .ros_utils import yaw_of,main_node
from .core import atomic_json,save_grid


class PriorMapper(Node):
    def __init__(self):
        super().__init__('prior_mapper')
        self.declare_parameter('prior_yaml',str(Path(get_package_share_directory('osp_exploration'))/'config/studio_wall_prior.yaml'))
        self.declare_parameter('yaw_hint','')
        text=self.get_parameter('yaw_hint').value;self.hint=float(text) if text else None
        self.prior_path=Path(self.get_parameter('prior_yaml').value);self.prior=WallPrior(self.prior_path);self.mission_elapsed=0.;self.state_received=time.monotonic();self.first_applied=None;self.fused=None;self.pending_events=[];self.last_attempt=None;self.live=None;self.running=False;self.run_id='';self.output=None
        self.reg=None;self.candidate=None;self.stable=0;self.failures=0;self.coverage=0.;self.last_job=-math.inf;self.future=None;self.latest={'ok':False,'reason':'Waiting for wall observations'}
        self.pool=ThreadPoolExecutor(max_workers=1);q=QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.pub=self.create_publisher(OccupancyGrid,'/map',q);self.status=self.create_publisher(String,'/prior/status',q)
        self.create_subscription(OccupancyGrid,'/slam/live_map',self.on_map,q)
        self.create_subscription(String,'/mission/status',self.on_state,q)
        self.create_timer(1.,self.tick)

    def on_state(self,msg):
        s=json.loads(msg.data);self.mission_elapsed=s.get('elapsed',0.);self.state_received=time.monotonic();self.running=s['state']=='RUNNING';self.run_id=s['run_id'];self.output=Path(s['output_dir']) if s.get('output_dir') else None

    def on_map(self,msg):
        self.live=msg;self.publish_map()

    def publish_map(self):
        if self.live is None:return
        msg=self.live
        if self.reg is not None:
            g=np.asarray(msg.data,np.int16).reshape(msg.info.height,msg.info.width);o=msg.info.origin
            fused,origin,self.coverage=self.prior.fuse(g,msg.info.resolution,(o.position.x,o.position.y,yaw_of(o.orientation)),self.reg)
            msg=copy.deepcopy(msg);msg.info.width=fused.shape[1];msg.info.height=fused.shape[0];msg.info.origin.position.x=origin[0];msg.info.origin.position.y=origin[1];msg.info.origin.orientation.x=0.;msg.info.origin.orientation.y=0.;msg.info.origin.orientation.z=0.;msg.info.origin.orientation.w=1.;msg.data=fused.ravel().tolist()
        self.fused=msg
        self.pub.publish(msg)

    def tick(self):
        now=self.get_clock().now().nanoseconds/1e9
        if self.future is not None and self.future.done():
            try:self.latest=self.future.result()
            except Exception as exc:self.latest={'ok':False,'reason':str(exc)}
            self.future=None
            self.last_attempt={'mission_elapsed_s':self.elapsed(),'ros_time_s':now,'registration':copy.deepcopy(self.latest)}
            self.pending_events.append(dict(self.last_attempt,event='registration_attempt'))
            if self.latest.get('ok'):
                self.failures=0
                self.stable=self.stable+1 if self.candidate and self.prior.agree(self.candidate,self.latest) else 1
                self.candidate=self.latest
                if self.stable>=3:
                    if self.reg is None:
                        self.get_logger().info('Wall prior locked after three consistent registrations.')
                        self.pending_events.append({'event':'prior_applied','mission_elapsed_s':self.elapsed(),'ros_time_s':now,'registration':copy.deepcopy(self.latest),'stable_observations':self.stable})
                    self.reg=self.latest;self.publish_map()
            else:
                self.failures+=1;self.stable=0;self.candidate=None
                if self.reg is not None and self.failures>=3:
                    self.get_logger().warning('Wall registration lost; reverting to live SLAM only.');self.pending_events.append({'event':'prior_withdrawn','mission_elapsed_s':self.elapsed(),'ros_time_s':now});self.reg=None;self.publish_map()
        if self.running and self.live is not None and self.future is None and now-self.last_job>=5.:
            m=self.live;o=m.info.origin;grid=np.asarray(m.data,np.int16).reshape(m.info.height,m.info.width)
            pts,axes=long_wall_points(grid,m.info.resolution,(o.position.x,o.position.y,yaw_of(o.orientation)))
            self.future=self.pool.submit(self.prior.register,pts,axes,self.hint,grid_points(grid,m.info.resolution,(o.position.x,o.position.y,yaw_of(o.orientation))));self.last_job=now
        data={'run_id':self.run_id,'locked':self.reg is not None,'stable_observations':self.stable,'required_observations':3,'known_interior_fraction':self.coverage,'registration':self.latest,'source':'wall-only prior; unseen interior remains unknown','heading_hint_rad':self.hint,'mission_elapsed_s':self.elapsed(),'first_applied':self.first_applied}
        self.status.publish(String(data=json.dumps(data)))
        if self.running and self.output:
            try:
                for event in self.pending_events:
                    if event['event']=='prior_applied' and self.first_applied is None:
                        self.first_applied=dict(event,known_interior_fraction=self.coverage,prior_yaml=str(self.prior_path),prior_yaml_sha256=hashlib.sha256(self.prior_path.read_bytes()).hexdigest(),method='FFT coarse rotation/translation + trimmed ICP; 3 consistent accepted registrations; import occupied fixed walls only into /map, live SLAM continues on /slam/live_map')
                        d=self.output/'prior_application';d.mkdir(exist_ok=True)
                        shutil.copy2(self.prior_path,d/self.prior_path.name)
                        import yaml
                        prior_meta=yaml.safe_load(self.prior_path.read_text());shutil.copy2(self.prior_path.parent/prior_meta['image'],d/prior_meta['image'])
                        self.first_applied['thresholds']={'min_wall_cells':120,'nonparallel_axes':2,'min_inlier_fraction':.65,'max_median_error_m':.1,'min_ambiguity_ratio':1.03,'min_contained_fraction':.93,'consecutive_accepts':3,'max_translation_change_m':.25,'max_yaw_change_deg':3}
                        self.first_applied['source_map_sha256']=prior_meta.get('source_map_sha256')
                        for name,msg in [('live_before',self.live),('fused_after',self.fused)]:
                            if msg is not None:
                                o=msg.info.origin;save_grid(d/name,np.asarray(msg.data).reshape(msg.info.height,msg.info.width),msg.info.resolution,(o.position.x,o.position.y,yaw_of(o.orientation)))
                        atomic_json(d/'first_application.json',self.first_applied)
                    with (self.output/'prior_alignment_events.jsonl').open('a') as f:f.write(json.dumps(event)+'\n')
                self.pending_events=[];data['first_applied']=self.first_applied
                atomic_json(self.output/'prior_alignment.json',data)
            except OSError as exc:self.get_logger().warning(str(exc))

    def elapsed(self):return self.mission_elapsed+(time.monotonic()-self.state_received if self.running else 0.)

    def close(self):self.pool.shutdown(wait=True,cancel_futures=True)


def main():main_node(PriorMapper)
