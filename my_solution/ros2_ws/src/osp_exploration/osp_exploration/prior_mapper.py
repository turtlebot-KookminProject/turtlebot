"""Asynchronous wall registration and conservative planning-map fusion."""
import copy,json,math,time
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
from .core import atomic_json


class PriorMapper(Node):
    def __init__(self):
        super().__init__('prior_mapper')
        self.declare_parameter('prior_yaml',str(Path(get_package_share_directory('osp_exploration'))/'config/studio_wall_prior.yaml'))
        self.declare_parameter('yaw_hint','')
        text=self.get_parameter('yaw_hint').value;self.hint=float(text) if text else None
        self.prior=WallPrior(self.get_parameter('prior_yaml').value);self.live=None;self.running=False;self.run_id='';self.output=None
        self.reg=None;self.candidate=None;self.stable=0;self.failures=0;self.coverage=0.;self.last_job=-math.inf;self.future=None;self.latest={'ok':False,'reason':'Waiting for wall observations'}
        self.pool=ThreadPoolExecutor(max_workers=1);q=QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.pub=self.create_publisher(OccupancyGrid,'/map',q);self.status=self.create_publisher(String,'/prior/status',q)
        self.create_subscription(OccupancyGrid,'/slam/live_map',self.on_map,q)
        self.create_subscription(String,'/mission/status',self.on_state,q)
        self.create_timer(1.,self.tick)

    def on_state(self,msg):
        s=json.loads(msg.data);self.running=s['state']=='RUNNING';self.run_id=s['run_id'];self.output=Path(s['output_dir']) if s.get('output_dir') else None

    def on_map(self,msg):
        self.live=msg;self.publish_map()

    def publish_map(self):
        if self.live is None:return
        msg=self.live
        if self.reg is not None:
            g=np.asarray(msg.data,np.int16).reshape(msg.info.height,msg.info.width);o=msg.info.origin
            fused,origin,self.coverage=self.prior.fuse(g,msg.info.resolution,(o.position.x,o.position.y,yaw_of(o.orientation)),self.reg)
            msg=copy.deepcopy(msg);msg.info.width=fused.shape[1];msg.info.height=fused.shape[0];msg.info.origin.position.x=origin[0];msg.info.origin.position.y=origin[1];msg.info.origin.orientation.x=0.;msg.info.origin.orientation.y=0.;msg.info.origin.orientation.z=0.;msg.info.origin.orientation.w=1.;msg.data=fused.ravel().tolist()
        self.pub.publish(msg)

    def tick(self):
        now=self.get_clock().now().nanoseconds/1e9
        if self.future is not None and self.future.done():
            try:self.latest=self.future.result()
            except Exception as exc:self.latest={'ok':False,'reason':str(exc)}
            self.future=None
            if self.latest.get('ok'):
                self.failures=0
                self.stable=self.stable+1 if self.candidate and self.prior.agree(self.candidate,self.latest) else 1
                self.candidate=self.latest
                if self.stable>=3:
                    if self.reg is None:self.get_logger().info('Wall prior locked after three consistent registrations.')
                    self.reg=self.latest;self.publish_map()
            else:
                self.failures+=1;self.stable=0;self.candidate=None
                if self.reg is not None and self.failures>=3:
                    self.get_logger().warning('Wall registration lost; reverting to live SLAM only.');self.reg=None;self.publish_map()
        if self.running and self.live is not None and self.future is None and now-self.last_job>=5.:
            m=self.live;o=m.info.origin;grid=np.asarray(m.data,np.int16).reshape(m.info.height,m.info.width)
            pts,axes=long_wall_points(grid,m.info.resolution,(o.position.x,o.position.y,yaw_of(o.orientation)))
            self.future=self.pool.submit(self.prior.register,pts,axes,self.hint,grid_points(grid,m.info.resolution,(o.position.x,o.position.y,yaw_of(o.orientation))));self.last_job=now
        data={'run_id':self.run_id,'locked':self.reg is not None,'stable_observations':self.stable,'required_observations':3,'known_interior_fraction':self.coverage,'registration':self.latest,'source':'wall-only prior; unseen interior remains unknown','heading_hint_rad':self.hint}
        self.status.publish(String(data=json.dumps(data)))
        if self.running and self.output:
            try:atomic_json(self.output/'prior_alignment.json',data)
            except OSError as exc:self.get_logger().warning(str(exc))

    def close(self):self.pool.shutdown(wait=True,cancel_futures=True)


def main():main_node(PriorMapper)
