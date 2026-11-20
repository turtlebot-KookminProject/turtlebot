"""Loopback web monitor and data recorder; publishes no robot commands."""
import json,math,secrets,threading,time
from collections import deque
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path as FilePath
from urllib.parse import urlparse,parse_qs
import cv2,numpy as np,rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile,DurabilityPolicy,qos_profile_sensor_data
from rclpy.time import Time
from cv_bridge import CvBridge
from nav_msgs.msg import OccupancyGrid,Odometry,Path
from sensor_msgs.msg import Image,LaserScan,BatteryState
from std_msgs.msg import String
from tf2_ros import Buffer,TransformListener,TransformException
from ament_index_python.packages import get_package_share_directory
from .dashboard_store import RecordingStore
from .ros_utils import yaw_of


class Dashboard(Node):
    def __init__(self):
        super().__init__('seongmin_solution_dashboard')
        defaults={'depth_topic':'/oakd/stereo/image_raw','camera_info_topic':'/oakd/rgb/camera_info','port':8771,'rgb_topic':'/oakd/rgb/image_raw','recording_dir':str(FilePath('results/web_recordings').resolve())}
        for k,v in defaults.items():self.declare_parameter(k,v)
        self.updated={};self.lock=threading.RLock();self.bridge=CvBridge();self.store=RecordingStore(self.get_parameter('recording_dir').value)
        self.state={'prior':{},'mission':{},'markers':[],'captures':[],'plan':[],'robot':None,'map':None,'battery':None};self.map_grid=None;self.map_png=None;self.camera=None;self.camera_stamp=None
        self.samples={k:deque(maxlen=60) for k in ['scan','odom','camera']};self.last_camera=0.;self.last_map=0.;self.map_version=0
        self.tf=Buffer();self.listener=TransformListener(self.tf,self)
        q=QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(OccupancyGrid,'/map',self.on_map,q)
        self.create_subscription(String,'/prior/status',lambda m:self.update('prior',json.loads(m.data)),q)
        self.create_subscription(String,'/mission/status',lambda m:self.update('mission',json.loads(m.data)),q)
        self.create_subscription(String,'/detected_markers',lambda m:self.update('markers',json.loads(m.data).get('markers',[])),q)
        self.create_subscription(String,'/marker_captures',lambda m:self.update('captures',json.loads(m.data).get('captures',[])),q)
        self.create_subscription(Path,'/plan',lambda m:self.update('plan',[[p.pose.position.x,p.pose.position.y] for p in m.poses[::max(1,len(m.poses)//250)]]),10)
        self.create_subscription(LaserScan,'/scan',lambda m:self.sample_rate('scan',m),qos_profile_sensor_data)
        self.create_subscription(Odometry,'/odom',lambda m:self.sample_rate('odom',m),qos_profile_sensor_data)
        self.rgb_topic=self.get_parameter('rgb_topic').value
        self.create_subscription(Image,self.rgb_topic,self.on_camera,qos_profile_sensor_data)
        self.create_subscription(BatteryState,'/battery_state',lambda m:self.update('battery',float(m.percentage) if math.isfinite(m.percentage) else None),qos_profile_sensor_data)
        self.create_timer(1.,self.record_tick)
        self.token=secrets.token_urlsafe(24);self.page=(FilePath(get_package_share_directory('osp_exploration'))/'web/dashboard.html').read_bytes()
        self.http=ThreadingHTTPServer(('127.0.0.1',int(self.get_parameter('port').value)),handler(self))
        self.http.daemon_threads=True;self.thread=threading.Thread(target=self.http.serve_forever,daemon=True);self.thread.start()
        self.get_logger().info(f'Web dashboard: http://127.0.0.1:{self.http.server_port} (no motion controls)')

    def update(self,key,value):
        with self.lock:self.state[key]=value;self.updated[key]=time.monotonic()

    def sample_rate(self,key,msg):
        stamp=msg.header.stamp.sec+msg.header.stamp.nanosec*1e-9
        with self.lock:self.samples[key].append((time.monotonic(),self.get_clock().now().nanoseconds/1e9-stamp))

    def on_camera(self,msg):
        self.sample_rate('camera',msg)
        if time.monotonic()-self.last_camera<.4:return
        self.last_camera=time.monotonic()
        try:
            image=self.bridge.imgmsg_to_cv2(msg,'bgr8');ok,data=cv2.imencode('.jpg',image,[cv2.IMWRITE_JPEG_QUALITY,80])
            if ok:
                with self.lock:self.camera=data.tobytes();self.camera_stamp={'sec':msg.header.stamp.sec,'nanosec':msg.header.stamp.nanosec,'frame_id':msg.header.frame_id,'received_wall':time.time()}
        except Exception as exc:self.get_logger().warning(f'Camera decode: {exc}')

    def on_map(self,msg):
        if time.monotonic()-self.last_map<.5:return
        self.last_map=time.monotonic();g=np.asarray(msg.data,dtype=np.int16).reshape(msg.info.height,msg.info.width);o=msg.info.origin;origin=(o.position.x,o.position.y,yaw_of(o.orientation))
        pixels=np.full(g.shape,205,np.uint8);pixels[(g>=0)&(g<=25)]=254;pixels[g>=65]=0
        ok,data=cv2.imencode('.png',np.flipud(pixels))
        with self.lock:
            self.map_version+=1;self.map_grid=(g.copy(),msg.info.resolution,origin);self.map_png=data.tobytes() if ok else None
            self.state['map']={'version':self.map_version,'width':msg.info.width,'height':msg.info.height,'resolution':msg.info.resolution,'origin':origin,'frame_id':msg.header.frame_id}

    def snapshot(self):
        with self.lock:
            result=json.loads(json.dumps(self.state));now=time.monotonic();result['sensors']={}
            for k,v in self.samples.items():
                fresh=bool(v and now-v[-1][0]<2.)
                result['sensors'][k]={'fresh':fresh,'hz':(len(v)-1)/(v[-1][0]-v[0][0]) if fresh and len(v)>1 and v[-1][0]>v[0][0] else 0.,'age_ms':v[-1][1]*1000 if v else None}
            result['camera_stamp']=self.camera_stamp
            result['mission_age_s']=now-self.updated['mission'] if 'mission' in self.updated else None
        try:
            message=self.tf.lookup_transform('map','base_link',Time());tf=message.transform
            age=(self.get_clock().now().nanoseconds-Time.from_msg(message.header.stamp).nanoseconds)/1e9
            result['robot']=[tf.translation.x,tf.translation.y,yaw_of(tf.rotation)] if abs(age)<2. else None
        except TransformException:result['robot']=None
        result['wall_utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime());return result

    def record_tick(self):
        try:
            state=self.snapshot()
            with self.lock:grid=self.map_grid;camera=self.camera if self.camera_stamp and time.time()-self.camera_stamp['received_wall']<2. else None
            self.store.sample(state,grid,camera)
        except Exception as exc:self.store.error=str(exc);self.get_logger().error(f'Recording: {exc}')

    def close(self):
        self.http.shutdown();self.http.server_close()
        if self.store.active:self.store.stop()


def handler(node):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def reply(self,status,data,kind='application/json'):
            if isinstance(data,dict):data=json.dumps(data,ensure_ascii=False).encode()
            self.send_response(status);self.send_header('Content-Type',kind);self.send_header('Cache-Control','no-store');self.send_header('X-Content-Type-Options','nosniff');self.send_header('Content-Length',str(len(data)));self.end_headers();self.wfile.write(data)
        def do_GET(self):
            u=urlparse(self.path)
            if u.path=='/':return self.reply(200,node.page,'text/html; charset=utf-8')
            if u.path=='/api/state':
                data=node.snapshot()
                with node.store.lock:data.update(token=node.token,recording=dict(node.store.active) if node.store.active else None,recording_error=node.store.error,sessions=node.store.sessions())
                return self.reply(200,data)
            if u.path in ['/map.png','/camera.jpg']:
                with node.lock:data=node.map_png if u.path=='/map.png' else node.camera
                return self.reply(200,data,'image/png' if u.path=='/map.png' else 'image/jpeg') if data else self.reply(404,{'error':'No sensor data'})
            if u.path=='/api/download':
                try:
                    path=node.store.export(parse_qs(u.query).get('id',[''])[0]);self.send_response(200);self.send_header('Content-Type','application/zip');self.send_header('Content-Disposition',f'attachment; filename="{path.name}"');self.send_header('Content-Length',str(path.stat().st_size));self.end_headers()
                    with path.open('rb') as f:
                        while True:
                            chunk=f.read(1024*1024)
                            if not chunk:break
                            self.wfile.write(chunk)
                    return
                except (ValueError,OSError) as exc:return self.reply(400,{'error':str(exc)})
            self.reply(404,{'error':'Not found'})
        def do_POST(self):
            origin=self.headers.get('Origin')
            if self.headers.get('X-Session-Token')!=node.token or (origin and urlparse(origin).netloc!=self.headers.get('Host')):return self.reply(403,{'error':'Invalid origin/token'})
            try:
                size=int(self.headers.get('Content-Length','0'))
                if not 0<=size<=4096:raise ValueError('Request too large')
                data=json.loads(self.rfile.read(size) or b'{}')
                if self.path=='/api/record/start':
                    raw=data.get('raw',False)
                    if not isinstance(raw,bool):raise ValueError('raw must be boolean')
                    topics=['/map','/slam/live_map','/prior/status','/tf','/tf_static','/scan','/odom',node.rgb_topic,node.get_parameter('depth_topic').value,node.get_parameter('camera_info_topic').value,'/detected_markers','/marker_captures','/mission/status','/plan']
                    return self.reply(200,node.store.start(topics,raw))
                if self.path=='/api/record/stop':return self.reply(200,node.store.stop())
                return self.reply(404,{'error':'Not found'})
            except (ValueError,OSError) as exc:return self.reply(400,{'error':str(exc)})
    return Handler


def main():
    rclpy.init();node=Dashboard()
    try:rclpy.spin(node)
    except KeyboardInterrupt:pass
    finally:node.close();node.destroy_node();rclpy.try_shutdown()


if __name__=='__main__':main()
