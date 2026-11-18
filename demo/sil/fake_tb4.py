#!/usr/bin/env python3
import argparse,json,time,math,threading,subprocess,os,collections
import cv2
from pathlib import Path
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data,QoSProfile,ReliabilityPolicy,DurabilityPolicy
from geometry_msgs.msg import TwistStamped,TransformStamped
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Image,CameraInfo,LaserScan,JointState,BatteryState
from irobot_create_msgs.msg import DockStatus,WheelStatus,HazardDetectionVector,HazardDetection
from irobot_create_msgs.srv import ResetPose
from tf2_ros import TransformBroadcaster
from render import Scene,urdf_frames,pose_matrix,K

class FakeTB4(Node):
    def __init__(self,a):
        super().__init__('fake_tb4');self.a=a;self.rng=np.random.default_rng(a.seed)
        self.world=json.loads(Path(a.world).read_text());self.pose=np.array(a.start or self.world['start'],float);self.odom=np.zeros(3);self.v=self.w=0.;self.cmd=(0.,0.);self.cmd_time=-1e9;self.bump_until=0;self.collision_count=0;self.last_bump=False
        self.scene=Scene(self.world);self.scene.min_edge_px=float(getattr(a,'marker_min_edge_px',0.));self.lock=threading.Lock();self.running=True;self.cmd_queue=collections.deque()
        urdf=subprocess.check_output(['xacro','/opt/ros/jazzy/share/turtlebot4_description/urdf/standard/turtlebot4.urdf.xacro'],text=True)
        lookup,self.joints=urdf_frames(urdf);self.camera_T=lookup('oakd_rgb_camera_optical_frame');self.lidar_T=lookup('rplidar_link')
        self.out=Path(a.log_dir);self.out.mkdir(parents=True,exist_ok=True);(self.out/'world_used.json').write_text(json.dumps(self.world,indent=2))
        self.truth=open(self.out/'truth.csv','w',buffering=1);self.truth.write('wall_time,x,y,yaw\n');self.collisions=open(self.out/'collisions.jsonl','w',buffering=1)
        self.meta=dict(start=self.pose.tolist(),odom_error=dict(linear_scale=a.odom_linear_scale,yaw_scale=a.odom_yaw_scale,linear_noise=a.odom_linear_noise,yaw_noise=a.odom_yaw_noise),camera=dict(rate=a.camera_rate,K=K.tolist(),width=640,height=360,base_T=self.camera_T.tolist()),lidar=dict(rate=7.8,samples=720,range_min=.164,range_max=12.,noise=.01,base_T=self.lidar_T.tolist()),reset_calls=[],seed=a.seed,pid=os.getpid());self.save_meta()
        self.op=self.create_publisher(Odometry,'/odom',qos_profile_sensor_data);self.sp=self.create_publisher(LaserScan,'/scan',qos_profile_sensor_data)
        self.ip=self.create_publisher(Image,'/oakd/rgb/image_raw',qos_profile_sensor_data);self.dp=self.create_publisher(Image,'/oakd/stereo/image_raw',qos_profile_sensor_data);self.cp=self.create_publisher(CameraInfo,'/oakd/rgb/camera_info',qos_profile_sensor_data)
        self.jp=self.create_publisher(JointState,'/joint_states',10);self.hp=self.create_publisher(HazardDetectionVector,'/hazard_detection',qos_profile_sensor_data)
        q=QoSProfile(depth=1,reliability=ReliabilityPolicy.RELIABLE,durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.bp=self.create_publisher(BatteryState,'/battery_state',q);self.dock=self.create_publisher(DockStatus,'/dock_status',q);self.wheels=self.create_publisher(WheelStatus,'/wheel_status',q)
        self.create_subscription(TwistStamped,'/cmd_vel',self.command,10);self.create_service(ResetPose,'/reset_pose',self.reset)
        self.tf=TransformBroadcaster(self);self.odom_stamp_ns=0;self.last=time.monotonic();self.create_timer(.01,self.step);self.create_timer(.05,self.publish_odom);self.create_timer(1/7.8,self.scan);self.create_timer(.1,self.slow);self.create_timer(1.,self.status)
        self.thread=threading.Thread(target=self.camera,daemon=True);self.thread.start();self.get_logger().info('SIL ready; no /clock or ground-truth ROS topics')
    def save_meta(self): (self.out/'sil_meta.json').write_text(json.dumps(self.meta,indent=2))
    def command(self,m):
        c=(float(np.clip(m.twist.linear.x,-.46,.46)),float(np.clip(m.twist.angular.z,-1.9,1.9)))
        if self.a.cmd_drop>0 and self.rng.random()<self.a.cmd_drop:return
        if self.a.cmd_delay>0:self.cmd_queue.append((time.monotonic()+self.a.cmd_delay,c));return
        self.cmd=c;self.cmd_time=time.monotonic()
    def reset(self,req,res):
        self.odom[:]=0;self.meta['reset_calls'].append(dict(wall_time=time.time(),world_pose=self.pose.tolist(),requested_pose=dict(x=req.pose.position.x,y=req.pose.position.y),semantics='reanchor to zero'));self.save_meta();return res
    def step(self):
        now=time.monotonic()
        while self.cmd_queue and self.cmd_queue[0][0]<=now:self.cmd=self.cmd_queue.popleft()[1];self.cmd_time=now
        dt=min(now-self.last,.1);self.last=now;cv,cw=self.cmd if now-self.cmd_time<.5 else (0.,0.)
        # Create3 timeout is a stop, not a further acceleration-limited coast.
        if now-self.cmd_time>=.5:self.v=self.w=0.
        else:self.v+=float(np.clip(cv-self.v,-dt,dt));self.w+=float(np.clip(cw-self.w,-3*dt,3*dt))
        yaw=self.pose[2];candidate=self.pose.copy();candidate[:2]+=self.v*dt*np.array([math.cos(yaw+self.w*dt/2),math.sin(yaw+self.w*dt/2)]);candidate[2]+=self.w*dt
        hit=self.scene.collision(candidate)
        if hit and abs(self.v)>0:
            candidate[:2]=self.pose[:2];self.v=0.;self.bump_until=now+.5
            if not self.last_bump:self.collision_count+=1;self.collisions.write(json.dumps(dict(t=time.time(),x=float(self.pose[0]),y=float(self.pose[1]),yaw=float(yaw),box=hit))+'\n')
            self.last_bump=True
        else:self.last_bump=False
        with self.lock:self.pose=candidate
        ov=self.v*self.a.odom_linear_scale+(self.rng.normal(0,self.a.odom_linear_noise) if self.v else 0);ow=self.w*self.a.odom_yaw_scale+(self.rng.normal(0,self.a.odom_yaw_noise) if self.w else 0)
        self.odom[:2]+=ov*dt*np.array([math.cos(self.odom[2]+ow*dt/2),math.sin(self.odom[2]+ow*dt/2)]);self.odom[2]+=ow*dt
    def publish_odom(self):
        m=Odometry();m.header.stamp=self.get_clock().now().to_msg();m.header.frame_id='odom';m.child_frame_id='base_link';m.pose.pose.position.x=float(self.odom[0]);m.pose.pose.position.y=float(self.odom[1]);m.pose.pose.orientation.z=math.sin(self.odom[2]/2);m.pose.pose.orientation.w=math.cos(self.odom[2]/2);m.twist.twist.linear.x=self.v*self.a.odom_linear_scale;m.twist.twist.angular.z=self.w*self.a.odom_yaw_scale
        m.pose.covariance[0]=m.pose.covariance[7]=.0001;m.pose.covariance[35]=.0001
        self.op.publish(m);t=TransformStamped();t.header=m.header;t.child_frame_id='base_link';t.transform.translation.x=m.pose.pose.position.x;t.transform.translation.y=m.pose.pose.position.y;t.transform.rotation=m.pose.pose.orientation;self.tf.sendTransform(t);self.odom_stamp_ns=m.header.stamp.sec*1000000000+m.header.stamp.nanosec
    def scan(self):
        stamp=self.get_clock().now().to_msg();T=pose_matrix(self.pose)@self.lidar_T;angles=np.linspace(-np.pi,np.pi,720);dirs=np.stack((np.cos(angles),np.sin(angles),np.zeros(720)),1)@T[:3,:3].T
        mask=(self.scene.lo[:,2]<=T[2,3])&(self.scene.hi[:,2]>=T[2,3]);ranges=self.scene.lidar(T[:3,3],dirs,mask);ranges+=self.rng.normal(0,.01,720);ranges[(ranges<.164)|(ranges>12.)]=np.inf
        m=LaserScan();m.header.stamp=stamp;m.header.frame_id='rplidar_link';m.angle_min=-math.pi;m.angle_max=math.pi;m.angle_increment=2*math.pi/719;m.scan_time=1/7.8;m.time_increment=0.;m.range_min=.164;m.range_max=12.;m.ranges=ranges.astype(np.float32).tolist();self.sp.publish(m)
    def slow(self):
        stamp=self.get_clock().now().to_msg();j=JointState();j.header.stamp=stamp;j.name=self.joints;j.position=[0.]*len(self.joints);self.jp.publish(j)
        h=HazardDetectionVector();h.header.stamp=stamp;h.header.frame_id='base_link'
        if time.monotonic()<self.bump_until:
            d=HazardDetection();d.header=h.header;d.type=HazardDetection.BUMP;h.detections=[d]
        self.hp.publish(h);self.truth.write(','.join(map(str,[time.time(),*self.pose]))+'\n')
    def status(self):
        stamp=self.get_clock().now().to_msg();b=BatteryState();b.header.stamp=stamp;b.header.frame_id='base_link';b.percentage=.9;self.bp.publish(b)
        d=DockStatus();d.header=b.header;d.is_docked=False;d.dock_visible=False;self.dock.publish(d);w=WheelStatus();w.header=b.header;w.wheels_enabled=True;self.wheels.publish(w)
    def camera(self):
        # Allow first odom/joint TF before the first sensor acquisition.
        time.sleep(1.)
        period=1/self.a.camera_rate
        while self.running and rclpy.ok():
            start=time.monotonic();stamp=self.get_clock().now().to_msg()
            with self.lock:p=self.pose.copy()
            rgb,dep=self.scene.render(pose_matrix(p)@self.camera_T)
            rgb=self.degrade(rgb)
            # Model sensor delivery latency; acquisition stamp stays unchanged.
            # Wait for bracketing odometry TF before images reach exact-time users.
            while self.running and self.odom_stamp_ns<stamp.sec*1000000000+stamp.nanosec and time.monotonic()-start<.2:time.sleep(.002)
            time.sleep(.008)
            for pub,data,enc in [(self.ip,rgb,'bgr8'),(self.dp,dep,'16UC1')]:
                m=Image();m.header.stamp=stamp;m.header.frame_id='oakd_rgb_camera_optical_frame';m.height=360;m.width=640;m.encoding=enc;m.is_bigendian=0;m.step=640*(3 if enc=='bgr8' else 2);m.data=data.tobytes();pub.publish(m)
            c=CameraInfo();c.header=m.header;c.height=360;c.width=640;c.distortion_model='plumb_bob';c.d=[0.]*5;c.k=K.ravel().tolist();c.r=np.eye(3).ravel().tolist();c.p=[K[0,0],0.,K[0,2],0.,0.,K[1,1],K[1,2],0.,0.,0.,1.,0.];self.cp.publish(c)
            time.sleep(max(0,period-(time.monotonic()-start)))
    def degrade(self,rgb):
        """Field camera: horizontal motion blur from the current yaw rate, then JPEG."""
        if self.a.camera_exposure>0:
            L=abs(self.w)*K[0,0]*self.a.camera_exposure+abs(self.v)*self.a.camera_exposure*60.
            if L>1.:
                n=int(math.ceil(L))|1;k=np.zeros((1,n),np.float32);k[0,:]=1.;k/=k.sum()
                rgb=cv2.filter2D(rgb,-1,k,borderType=cv2.BORDER_REPLICATE)
        if self.a.camera_noise>0:
            rgb=np.clip(rgb.astype(np.float32)+self.rng.normal(0,self.a.camera_noise,rgb.shape),0,255).astype(np.uint8)
        if self.a.camera_jpeg>0:
            ok,buf=cv2.imencode('.jpg',rgb,[cv2.IMWRITE_JPEG_QUALITY,int(self.a.camera_jpeg)])
            if ok:rgb=cv2.imdecode(buf,cv2.IMREAD_COLOR)
        return np.ascontiguousarray(rgb)
    def close(self):
        self.running=False;self.thread.join(5);self.meta['collision_count']=self.collision_count;self.save_meta();self.truth.close();self.collisions.close()

def main():
    p=argparse.ArgumentParser();p.add_argument('--world',default=str(Path(__file__).with_name('world.json')));p.add_argument('--start',nargs=3,type=float);p.add_argument('--log-dir',default=str(Path(__file__).with_name('logs')));p.add_argument('--odom-linear-scale',type=float,default=1.01);p.add_argument('--odom-yaw-scale',type=float,default=.99);p.add_argument('--odom-linear-noise',type=float,default=.001);p.add_argument('--odom-yaw-noise',type=float,default=.002);p.add_argument('--camera-rate',type=float,default=8.);p.add_argument('--seed',type=int,default=1)
    p.add_argument('--camera-exposure',type=float,default=0.,help='s; >0 adds yaw-rate motion blur');p.add_argument('--camera-jpeg',type=int,default=0,help='JPEG quality; 0 = raw')
    p.add_argument('--marker-min-edge-px',type=float,default=0.,help='field decode limit: markers narrower than this (px) render blank; 0 = off')
    p.add_argument('--camera-noise',type=float,default=0.);p.add_argument('--cmd-delay',type=float,default=0.,help='s added to every /cmd_vel');p.add_argument('--cmd-drop',type=float,default=0.,help='fraction of /cmd_vel dropped')
    a,ros=p.parse_known_args();rclpy.init(args=ros);n=FakeTB4(a)
    try:rclpy.spin(n)
    except (KeyboardInterrupt,rclpy.executors.ExternalShutdownException):pass
    finally:n.close();n.destroy_node();rclpy.try_shutdown()
if __name__=='__main__':main()
