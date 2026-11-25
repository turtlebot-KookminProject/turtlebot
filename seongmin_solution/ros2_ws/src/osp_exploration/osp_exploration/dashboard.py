"""Loopback dashboard, recording, and operator service controls."""
import base64,json,math,secrets,threading,time
from collections import deque
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path as FilePath
from urllib.parse import urlparse,parse_qs
import cv2,numpy as np,rclpy
import yaml
from rclpy.node import Node
from rclpy.qos import QoSProfile,DurabilityPolicy,qos_profile_sensor_data
from rclpy.time import Time
from cv_bridge import CvBridge
from geometry_msgs.msg import PolygonStamped
from irobot_create_msgs.msg import DockStatus, WheelStatus
from nav2_msgs.msg import CollisionMonitorState
from std_srvs.srv import SetBool, Trigger
from nav_msgs.msg import OccupancyGrid,Odometry,Path
from sensor_msgs.msg import Image,LaserScan,BatteryState,CompressedImage
from std_msgs.msg import String
from tf2_ros import Buffer,TransformListener,TransformException
from ament_index_python.packages import get_package_share_directory
from .dashboard_store import RecordingStore
from .ros_utils import yaw_of
from .rollout_viewer import latest_run, load_run, page


class Dashboard(Node):
    def __init__(self):
        super().__init__('seongmin_solution_dashboard')
        defaults={'rgb_compressed':False,'speed_limit':0.0,'angular_limit':0.0,'depth_topic':'/oakd/stereo/image_raw','camera_info_topic':'/oakd/rgb/camera_info','port':8771,'rgb_topic':'/oakd/rgb/image_raw','rollout_dir':str(FilePath('results').resolve()),'recording_dir':str(FilePath('results/web_recordings').resolve())}
        for k,v in defaults.items():self.declare_parameter(k,v)
        self.updated={};self.lock=threading.RLock();self.bridge=CvBridge();self.store=RecordingStore(self.get_parameter('recording_dir').value)
        self.state={'prior':{},'mission':{},'markers':[],'captures':[],'plan':[],'robot':None,'map':None,'battery':None};self.map_grid=None;self.map_png=None;self.camera=None;self.camera_stamp=None
        self.samples={k:deque(maxlen=60) for k in ['scan','odom','camera','aruco']};self.last_camera=0.;self.last_map=0.;self.map_version=0
        self.trail=deque(maxlen=1500)
        self.pending_scans = deque(maxlen=8)
        self.costs={}
        self.layers={}
        self.layer_at={}
        self.budget={}
        self.budget_elapsed=0.
        self.budget_run=None
        self.last_rollout_pose = -math.inf
        self.last_rollout_plan = -math.inf
        self.settings={'speed':self.get_parameter('speed_limit').value or None,
                       'angular':self.get_parameter('angular_limit').value or None}
        self.tf=Buffer();self.listener=TransformListener(self.tf,self)
        q=QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(OccupancyGrid,'/map',self.on_map,q)
        self.create_subscription(String,'/prior/status',lambda m:self.update('prior',json.loads(m.data)),q)
        self.create_subscription(String,'/mission/status',self.on_mission,q)
        self.create_subscription(String,'/detected_markers',self.on_markers,q)
        self.create_subscription(String,'/marker_captures',lambda m:self.update('captures',json.loads(m.data).get('captures',[])),q)
        self.create_subscription(Path,'/plan',self.on_plan,10)
        self.create_subscription(LaserScan,'/scan',self.on_scan,qos_profile_sensor_data)
        self.create_subscription(Odometry,'/odom',self.on_odom,qos_profile_sensor_data)
        self.rgb_topic=self.get_parameter('rgb_topic').value
        self.rgb_compressed=self.get_parameter('rgb_compressed').value
        rgb_type=CompressedImage if self.rgb_compressed else Image
        self.create_subscription(rgb_type,self.rgb_topic,self.on_camera,qos_profile_sensor_data)
        self.debug_camera=None
        self.debug_at=0.
        self.create_subscription(Image,'/markers/debug_image',self.on_debug_camera,qos_profile_sensor_data)
        self.create_subscription(BatteryState,'/battery_state',lambda m:self.update('battery',float(m.percentage) if math.isfinite(m.percentage) else None),qos_profile_sensor_data)
        self.create_subscription(DockStatus,'/dock_status',lambda m:self.update('docked',m.is_docked),qos_profile_sensor_data)
        self.create_subscription(WheelStatus,'/wheel_status',lambda m:self.update('wheels',m.wheels_enabled),qos_profile_sensor_data)
        self.create_subscription(CollisionMonitorState,'/collision_monitor_state',self.on_collision,10)
        self.create_subscription(String,'/mission/velocity_gate_status',
                                 lambda m:self.update('gate',json.loads(m.data)),q)
        self.create_subscription(PolygonStamped,'/local_costmap/published_footprint',self.on_footprint,qos_profile_sensor_data)
        cost_qos=QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL)
        for key in ('global','local'):
            self.create_subscription(OccupancyGrid,f'/{key}_costmap/costmap',
                                     lambda m,k=key:self.on_cost(k,m),cost_qos)
        self.start_client=self.create_client(Trigger,'/mission/start')
        self.stop_client=self.create_client(Trigger,'/mission/stop')
        self.estop_client=self.create_client(SetBool,'/mission/emergency_stop')
        self.create_timer(.05, self.project_pending_scan)
        self.create_timer(1.,self.record_tick)
        web = FilePath(get_package_share_directory('osp_exploration')) / 'web'
        self.token = secrets.token_urlsafe(24)
        self.page = (web / 'dashboard.html').read_bytes()
        self.rollout_template = web / 'rollout_viewer.html'
        self.rollout_dir = FilePath(self.get_parameter('rollout_dir').value)
        self.http=ThreadingHTTPServer(('127.0.0.1',int(self.get_parameter('port').value)),handler(self))
        self.http.daemon_threads=True;self.thread=threading.Thread(target=self.http.serve_forever,daemon=True);self.thread.start()
        self.get_logger().info(f'Web dashboard: http://127.0.0.1:{self.http.server_port}')

    def update(self,key,value):
        with self.lock:self.state[key]=value;self.updated[key]=time.monotonic()

    def sample_rate(self,key,msg):
        stamp=msg.header.stamp.sec+msg.header.stamp.nanosec*1e-9
        with self.lock:self.samples[key].append((time.monotonic(),self.get_clock().now().nanoseconds/1e9-stamp))

    def on_mission(self,msg):
        mission=json.loads(msg.data)
        if mission.get('run_id')!=self.budget_run:
            self.budget_run=mission.get('run_id')
            self.budget={}
            self.budget_elapsed=0.
            self.trail.clear()
            self.last_rollout_pose = self.last_rollout_plan = -math.inf
        elapsed=mission.get('elapsed',0.)
        if elapsed>self.budget_elapsed:
            linear,angular=self.state.get('measured',(0.,0.))
            if time.monotonic()-self.updated.get('measured',0.)>1.:
                phase='unknown'
            elif abs(linear)>.025:
                phase='drive'
            elif abs(angular)>.08:
                phase='scan'
            else:
                phase='idle'
            self.budget[phase]=self.budget.get(phase,0.)+elapsed-self.budget_elapsed
            self.budget_elapsed=elapsed
        self.update('mission',mission)

    def on_markers(self,msg):
        data=json.loads(msg.data)
        self.update('markers',data.get('markers',[]))
        self.update('perception',data.get('frame_pipeline',{}))
        self.update('hints',data.get('small_hints',[]))

    def on_collision(self,msg):
        self.update('collision',{'action':int(msg.action_type),'polygon':msg.polygon_name})

    def map_pose(self,frame,stamp=None):
        if frame=='map':
            return (0.,0.,0.)
        try:
            tf=self.tf.lookup_transform('map',frame,stamp or Time()).transform
            return (tf.translation.x,tf.translation.y,yaw_of(tf.rotation))
        except TransformException:
            return None

    def set_points(self,key,pose,points):
        if pose is None:
            return
        ox,oy,yaw=pose
        cos,sin=math.cos(yaw),math.sin(yaw)
        projected=[[ox+cos*x-sin*y,oy+sin*x+cos*y] for x,y in points]
        with self.lock:
            self.layers[key]=projected
            self.layer_at[key]=time.monotonic()

    def on_scan(self,msg):
        self.sample_rate('scan',msg)
        self.pending_scans.append((time.monotonic(), msg))

    def project_pending_scan(self):
        now = time.monotonic()
        while self.pending_scans and now - self.pending_scans[0][0] > 1.:
            self.pending_scans.popleft()
        if not self.pending_scans or now - self.layer_at.get('scan', 0.) < .25:
            return
        for index in range(len(self.pending_scans) - 1, -1, -1):
            _, msg = self.pending_scans[index]
            stamp = Time.from_msg(msg.header.stamp)
            pose = self.map_pose(msg.header.frame_id, stamp)
            base = self.map_pose('base_link', stamp)
            if pose is not None and base is not None:
                for _ in range(index + 1):
                    self.pending_scans.popleft()
                self.project_scan(msg, pose, base)
                return

        for index in range(len(self.pending_scans) - 1, -1, -1):
            received, msg = self.pending_scans[index]
            if now - received < .3:
                continue
            pose = self.recent_scan_pose(msg)
            if pose is not None:
                for _ in range(index + 1):
                    self.pending_scans.popleft()
                self.project_scan(msg, pose, None)
                return

    def recent_scan_pose(self, msg):
        # Approximate only the visual overlay. Clearance uses scan-time transforms.
        try:
            transform = self.tf.lookup_transform('map', msg.header.frame_id, Time())
        except TransformException:
            return None
        delta = Time.from_msg(transform.header.stamp) - Time.from_msg(msg.header.stamp)
        if abs(delta.nanoseconds) > 350_000_000:
            return None
        pose = transform.transform
        return pose.translation.x, pose.translation.y, yaw_of(pose.rotation)

    def project_scan(self, msg, pose, base):
        points = []
        for i, distance in enumerate(msg.ranges):
            if msg.range_min <= distance <= msg.range_max:
                angle = msg.angle_min + i * msg.angle_increment
                points.append((distance * math.cos(angle), distance * math.sin(angle)))
        step = max(1, math.ceil(len(points) / 240))
        self.set_points('scan', pose, points[::step])
        if base is None:
            return
        sensor_x, sensor_y, sensor_yaw = pose
        base_x, base_y, base_yaw = base
        cos_sensor, sin_sensor = math.cos(sensor_yaw), math.sin(sensor_yaw)
        cos_base, sin_base = math.cos(base_yaw), math.sin(base_yaw)
        nearest = None
        for x, y in points:
            mx = sensor_x + cos_sensor*x - sin_sensor*y
            my = sensor_y + sin_sensor*x + cos_sensor*y
            dx, dy = mx-base_x, my-base_y
            distance = math.hypot(dx, dy)
            if nearest is None or distance < nearest['distance_m']:
                forward = cos_base*dx + sin_base*dy
                left = -sin_base*dx + cos_base*dy
                nearest = {'distance_m': distance, 'angle_deg': math.degrees(math.atan2(left, forward)),
                           'forward_m': forward, 'left_m': left, 'map_xy': [mx, my]}
        self.update('nearest_scan', nearest)

    def on_footprint(self,msg):
        self.set_points('footprint',self.map_pose(msg.header.frame_id),
                        ((p.x,p.y) for p in msg.polygon.points))

    def record_rollout(self, mission, filename, value):
        if mission.get('state') != 'RUNNING' or not mission.get('output_dir'):
            return
        try:
            path = FilePath(mission['output_dir']) / filename
            with path.open('a', encoding='utf-8') as stream:
                stream.write(json.dumps(value, allow_nan=False) + '\n')
        except (OSError, ValueError) as exc:
            self.get_logger().warning(f'Rollout recording: {exc}', throttle_duration_sec=5.)

    def on_plan(self, msg):
        points = [[p.pose.position.x, p.pose.position.y]
                  for p in msg.poses[::max(1, math.ceil(len(msg.poses)/250))]]
        self.update('plan', points)
        mission = self.state['mission']
        now = time.monotonic()
        if now - self.last_rollout_plan >= 1. and msg.header.frame_id == 'map' and points:
            self.record_rollout(mission, 'navigation_paths.jsonl',
                                {'time': mission.get('elapsed', 0.), 'points': points})
            self.last_rollout_plan = now

    def on_odom(self,msg):
        self.sample_rate('odom',msg)
        self.update('measured',[msg.twist.twist.linear.x,msg.twist.twist.angular.z])
        mission = self.state['mission']
        if mission.get('state') != 'RUNNING':
            return
        pose=self.map_pose('base_link')
        if pose is not None:
            with self.lock:
                if not self.trail or math.dist(self.trail[-1],pose[:2])>=.08:
                    self.trail.append(pose[:2])
            now = time.monotonic()
            if now - self.last_rollout_pose >= .2:
                self.record_rollout(mission, 'rollout_odom.jsonl', [mission.get('elapsed', 0.), *pose])
                self.last_rollout_pose = now

    def on_cost(self,key,msg):
        now=time.monotonic()
        info=msg.info
        if now-self.layer_at.get(key,0.)<1. or not info.width or not info.height:
            return
        pose=self.map_pose(msg.header.frame_id)
        if pose is None:
            return
        x,y,yaw=pose
        origin=info.origin.position
        grid=np.asarray(msg.data,dtype=np.int8).reshape(info.height,info.width)
        step=max(1,math.ceil(max(grid.shape)/320))
        padded=np.pad(grid,((0,-info.height%step),(0,-info.width%step)),constant_values=-1)
        grid=padded.reshape(padded.shape[0]//step,step,-1,step).max(axis=(1,3)).clip(0,100).astype('uint8')
        with self.lock:
            self.costs[key]={
                'origin':[x+math.cos(yaw)*origin.x-math.sin(yaw)*origin.y,
                          y+math.sin(yaw)*origin.x+math.cos(yaw)*origin.y],
                'yaw':yaw+yaw_of(info.origin.orientation),
                'width':grid.shape[1],'resolution':step*info.resolution,
                'data':base64.b64encode(grid).decode(),
            }
            self.layer_at[key]=now

    def action(self,name):
        if name in ('estop','release'):
            client=self.estop_client
            request=SetBool.Request(data=name=='estop')
        else:
            client=self.start_client if name=='go' else self.stop_client
            request=Trigger.Request()
        if not client.service_is_ready():
            return 503,{'error':'주행 스택 서비스 연결 대기 중입니다.'}
        finished=threading.Event()
        future=client.call_async(request)
        future.add_done_callback(lambda _:finished.set())
        if not finished.wait(3.):
            client.remove_pending_request(future)
            return 504,{'error':'응답을 확인하지 못했습니다. 현재 상태를 확인하세요.'}
        try:
            result=future.result()
        except Exception:
            return 503,{'error':'주행 스택 응답을 읽을 수 없습니다.'}
        if not result.success:
            return 409,{'error':result.message}
        message = result.message
        if name == 'go' and message.startswith('/'):
            message = '임무를 시작했습니다.'
        elif name == 'abort' and message == 'FINISHED':
            message = '임무를 중단하고 저장했습니다.'
        return 200,{'message':message}

    def on_camera(self,msg):
        self.sample_rate('camera',msg)
        if not self.rgb_compressed and time.monotonic()-self.last_camera<.2:return
        received=time.monotonic()
        try:
            if self.rgb_compressed:
                data=bytes(msg.data)
                if not data.startswith(b'\xff\xd8'):
                    return
            else:
                image=self.bridge.imgmsg_to_cv2(msg,'bgr8')
                ok,encoded=cv2.imencode('.jpg',image,[cv2.IMWRITE_JPEG_QUALITY,80])
                if not ok:
                    return
                data=encoded.tobytes()
            self.last_camera=received
            with self.lock:self.camera=data;self.camera_stamp={'sec':msg.header.stamp.sec,'nanosec':msg.header.stamp.nanosec,'frame_id':msg.header.frame_id,'received_wall':time.time()}
        except Exception as exc:self.get_logger().warning(f'Camera decode: {exc}')

    def on_debug_camera(self,msg):
        self.sample_rate('aruco',msg)
        now=time.monotonic()
        if now-self.debug_at<.4:
            return
        try:
            frame=self.bridge.imgmsg_to_cv2(msg,'bgr8')
            ok,data=cv2.imencode('.jpg',frame,[cv2.IMWRITE_JPEG_QUALITY,80])
            if ok:
                with self.lock:
                    self.debug_camera=data.tobytes()
                    self.debug_at=now
        except (ValueError,cv2.error) as exc:
            self.get_logger().warning(f'ArUco image: {exc}')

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
                result['sensors'][k]={'fresh':fresh,'hz':(len(v)-1)/(v[-1][0]-v[0][0]) if fresh and len(v)>1 and v[-1][0]>v[0][0] else 0.,'age_ms':(v[-1][1]+now-v[-1][0])*1000 if v else None}
            result['camera_stamp']=self.camera_stamp
            result['settings']=self.settings
            result['trail']=list(self.trail)
            result['budget']=dict(self.budget)
            result['layers']={k:v for k,v in self.layers.items() if now-self.layer_at[k]<2.}
            result['costs']={k:v for k,v in self.costs.items() if k=='global' or now-self.layer_at[k]<3.}
            for key in ('nearest_scan','docked','wheels','collision'):
                if now-self.updated.get(key,0.)>3.:
                    result.pop(key,None)
            result['gate_age_s']=now-self.updated['gate'] if 'gate' in self.updated else None
            result['mission_age_s']=now-self.updated['mission'] if 'mission' in self.updated else None
        try:
            message=self.tf.lookup_transform('map','base_link',Time());tf=message.transform
            age=(self.get_clock().now().nanoseconds-Time.from_msg(message.header.stamp).nanoseconds)/1e9
            result['robot']=[tf.translation.x,tf.translation.y,yaw_of(tf.rotation)] if abs(age)<2. else None
        except TransformException:result['robot']=None
        result['wall_utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime());return result

    def rollout_data(self):
        with self.lock:
            mission = dict(self.state['mission'])
            info = self.state['map']
            raster = self.map_png
        if mission.get('state') == 'RUNNING' and info and raster and mission.get('output_dir'):
            data = load_run(FilePath(mission['output_dir']), live_map={
                'map': {'origin': info['origin'], 'resolution': info['resolution']},
                'width': info['width'], 'height': info['height'],
                'image': base64.b64encode(raster).decode('ascii'),
            })
            data['mission'].update(mission, elapsed_seconds=mission['elapsed'])
            return data
        return load_run(latest_run(self.rollout_dir))

    def record_tick(self):
        try:
            state=self.snapshot()
            with self.lock:grid=self.map_grid;camera=self.camera if self.camera_stamp and time.time()-self.camera_stamp['received_wall']<2. else None
            self.record_rollout(state['mission'], 'sensor_transport.jsonl', {
                'elapsed_s': state['mission'].get('elapsed', 0.),
                'wall_utc': state['wall_utc'],
                'sensors': state['sensors'],
                'perception': state.get('perception', {}),
            })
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
            if u.path in ('/rollout', '/rollout/data.json'):
                try:
                    data = node.rollout_data()
                except (OSError, ValueError, yaml.YAMLError, TypeError, KeyError):
                    return self.reply(503, '저장된 주행 지도를 기다리는 중입니다.'.encode(), 'text/plain; charset=utf-8')
                if u.path == '/rollout':
                    html = page(data, live=True, template_path=node.rollout_template,
                                data_url='/rollout/data.json')
                    return self.reply(200, html.encode(), 'text/html; charset=utf-8')
                return self.reply(200, data)
            if u.path=='/api/state':
                data=node.snapshot()
                with node.store.lock:data.update(token=node.token,recording=dict(node.store.active) if node.store.active else None,recording_error=node.store.error,sessions=node.store.sessions())
                return self.reply(200,data)
            if u.path in ['/map.png','/camera.jpg','/camera/annotated.jpg']:
                with node.lock:
                    if u.path=='/map.png':
                        data=node.map_png
                    elif u.path=='/camera/annotated.jpg' and time.monotonic()-node.debug_at<1.5:
                        data=node.debug_camera
                    else:
                        data=node.camera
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
            host=self.headers.get('Host')
            allowed={f'127.0.0.1:{self.server.server_port}',f'localhost:{self.server.server_port}'}
            if host not in allowed:
                return self.reply(403,{'error':'Invalid host'})
            if self.headers.get('X-Session-Token')!=node.token or (origin and urlparse(origin).netloc!=self.headers.get('Host')):return self.reply(403,{'error':'Invalid origin/token'})
            try:
                size=int(self.headers.get('Content-Length','0'))
                if not 0<=size<=4096:raise ValueError('Request too large')
                data=json.loads(self.rfile.read(size) or b'{}')
                if self.path in ('/action/go','/action/abort','/action/estop','/action/release'):
                    return self.reply(*node.action(self.path.rsplit('/',1)[1]))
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
