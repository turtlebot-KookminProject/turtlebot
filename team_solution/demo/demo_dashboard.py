#!/usr/bin/env python3
"""Mission dashboard for the TurtleBot4 demo (web page, http://127.0.0.1:8770/).

Shows mission state and clock, found markers, SLAM map with robot/path/markers,
the camera (ArUco overlay when a marker is detected), sensor rates and latency,
and the command guard. Buttons: start, emergency stop, release, abort+save.
Read-only except for those four buttons.
"""

import argparse
import json
import math
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from nav_msgs.msg import OccupancyGrid, Odometry, Path
from rclpy.node import Node
from rclpy.qos import (DurabilityPolicy, QoSProfile, ReliabilityPolicy,
                       qos_profile_sensor_data)
from rclpy.time import Time
from sensor_msgs.msg import CompressedImage, Image, LaserScan
from std_msgs.msg import Bool, String
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformListener

PAGE = r"""<!doctype html><html lang="ko"><head><meta charset="utf-8"><title>TurtleBot4 마커 탐색</title>
<style>
body{margin:0;font-family:-apple-system,"Apple SD Gothic Neo",sans-serif;background:#16181c;color:#e6e6e6}
header{display:flex;align-items:center;gap:16px;padding:10px 16px;background:#22252b;flex-wrap:wrap}
h1{font-size:18px;margin:0}.pill{padding:4px 10px;border-radius:12px;font-weight:600;background:#333}
.ok{background:#1f6f43}.warn{background:#8a6d1a}.bad{background:#8b2525}
button{font-size:15px;padding:8px 14px;border:0;border-radius:8px;cursor:pointer;color:#fff}
#go{background:#2563eb}#estop{background:#dc2626;font-weight:700}#release{background:#4b5563}#abort{background:#92400e}
main{display:grid;grid-template-columns:minmax(360px,1.1fr) minmax(320px,1fr);gap:12px;padding:12px}
section{background:#1f2227;border-radius:10px;padding:10px}h2{font-size:14px;margin:0 0 8px;color:#9ca3af}
canvas,img{width:100%;border-radius:6px;background:#000}table{width:100%;border-collapse:collapse;font-size:13px}
td,th{padding:4px 6px;border-bottom:1px solid #2d3139;text-align:left}.big{font-size:22px;font-weight:700}
#msg{font-size:13px;color:#fbbf24}
</style></head><body>
<header><h1>TurtleBot4 무선 마커 탐색</h1><span id="state" class="pill">-</span>
<span class="big" id="clock">0 / 600 s</span><span id="found" class="pill">찾은 마커 0</span>
<button id="go" onclick="act('go')">시작</button><button id="estop" onclick="act('estop')">비상정지</button>
<button id="release" onclick="act('release')">정지 해제</button><button id="abort" onclick="act('abort')">중단·저장</button>
<span id="msg"></span></header>
<main><section><h2>SLAM 지도 (시작 위치 = 원점, 초록 = 확정 마커, 노랑 = 관측 중, 빨간 원 = 도달 실패로 제외한 구역, 초록 선 = 11-06 지도 기준 방 경계(밖은 목표 제외))</h2><canvas id="map"></canvas>
<table id="markers"></table></section>
<section><h2>카메라 (마커 검출 시 ID 표시)</h2><img id="cam" src="/camera.jpg">
<h2 style="margin-top:10px">명령 안전 검사</h2><table id="guard"></table>
<h2 style="margin-top:10px">센서 (주기 · 지연)</h2><table id="sensors"></table>
<h2 style="margin-top:10px">인식 단계 수</h2><table id="perc"></table></section></main>
<script>
let mapImg=new Image(),mapVer=-1,S={};
async function act(a){const r=await fetch('/action/'+a,{method:'POST'});const j=await r.json();document.getElementById('msg').textContent=j.message||'';}
function cls(e,c){e.className='pill '+c}
// Values come from this robot's own ROS topics on a 127.0.0.1-only server; strings are still escaped.
function esc(v){return String(v).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]))}
function row(t,cells){return '<tr>'+cells.map(c=>'<td>'+c+'</td>').join('')+'</tr>'}
async function tick(){
 try{S=await (await fetch('/state.json')).json();}catch(e){return}
 const m=S.mission||{},g=S.guard||{};
 const st=document.getElementById('state');st.textContent=(m.state||'대기')+(m.reason?' · '+m.reason:'');
 cls(st,m.state==='running'?'ok':(m.state==='finished'?'warn':''));
 document.getElementById('clock').textContent=Math.round(m.elapsed_sec||0)+' / '+Math.round(m.time_limit_sec||600)+' s';
 const tg=m.targets||[],conf=tg.filter(t=>t.confirmed);
 const f=document.getElementById('found');f.textContent='찾은 마커 '+conf.length+(conf.length?' (ID '+conf.map(t=>t.id).join(', ')+')':'');cls(f,conf.length?'ok':'');
 document.getElementById('markers').innerHTML=row('',['<b>ID</b>','<b>x (m)</b>','<b>y (m)</b>','<b>상태</b>','<b>관측</b>','<b>최근접</b>'])+
  tg.map(t=>row('',[esc(t.id),t.x.toFixed(2),t.y.toFixed(2),t.confirmed?'확정':'관측 중',t.observations+'/'+t.quality_observations,t.closest_m.toFixed(2)+' m'])).join('');
 const blocked=esc(g.blocked||'');
 document.getElementById('guard').innerHTML=
  row('',['전달',g.estop?'<span class="pill bad">비상정지</span>':(blocked?'<span class="pill warn">차단: '+blocked+'</span>':'<span class="pill ok">통과</span>')])+
  row('',['명령 v, w',(g.command||[0,0]).map(x=>x.toFixed(2)).join(' m/s, ')+' rad/s'])+
  row('',['전방 여유',g.front==null?'-':g.front+' m'])+row('',['배터리',g.battery==null?'-':Math.round(g.battery*100)+' %'])+
  row('',['도크',g.docked==null?'-':(g.docked?'도크 위':'해제')])+
  (S.prior_room&&S.prior_room.scope?row('',['개발 모드',S.prior_room.locked?'<span class="pill warn">거울·유리 = 벽 처리 중</span>':'<span class="pill">거울·유리 벽: 지도 정합 대기</span>']):'');
 document.getElementById('sensors').innerHTML=Object.entries(S.sensors||{}).map(([k,v])=>row('',[esc(k),v.rate==null?'수신 없음':v.rate.toFixed(1)+' Hz',v.age_ms==null?'-':Math.round(v.age_ms)+' ms'])).join('');
 document.getElementById('perc').innerHTML=Object.entries(S.perception||{}).filter(([k])=>['paired','candidates','observations','tf_failed'].includes(k)).map(([k,v])=>row('',[esc(k),esc(v)])).join('');
 if(S.map&&S.map.version!==mapVer){mapVer=S.map.version;mapImg.src='/map.png?v='+mapVer;}
 draw(); document.getElementById('cam').src='/camera.jpg?t='+Date.now();
}
function draw(){
 const c=document.getElementById('map'),x=c.getContext('2d');if(!S.map||!mapImg.complete||!mapImg.width)return;
 const sc=Math.max(1,Math.floor(560/Math.max(mapImg.width,mapImg.height)));c.width=mapImg.width*sc;c.height=mapImg.height*sc;
 x.imageSmoothingEnabled=false;x.drawImage(mapImg,0,0,c.width,c.height);
 const M=S.map,P=(px,py)=>[(px-M.origin[0])/M.resolution*sc,c.height-(py-M.origin[1])/M.resolution*sc];
 const o=P(0,0);x.strokeStyle='#888';x.beginPath();x.arc(o[0],o[1],5,0,7);x.stroke();
 ((S.prior_room&&S.prior_room.boundary)||[]).forEach(ring=>{x.strokeStyle='#16a34a';x.lineWidth=2;x.beginPath();ring.forEach((p,i)=>{const q=P(p[0],p[1]);i?x.lineTo(q[0],q[1]):x.moveTo(q[0],q[1])});x.closePath();x.stroke();});
 ((S.prior_room&&S.prior_room.walls)||[]).forEach(p=>{const q=P(p[0],p[1]);x.fillStyle='#dc2626';x.fillRect(q[0]-1.5,q[1]-1.5,3,3);});
 (S.blocked&&S.blocked.zones||[]).forEach(z=>{const q=P(z.x,z.y),r=(z.radius_m||S.blocked.radius_m)/M.resolution*sc;x.fillStyle='rgba(239,68,68,0.18)';x.strokeStyle='#ef4444';x.lineWidth=1.5;x.beginPath();x.arc(q[0],q[1],r,0,7);x.fill();x.stroke();});
 if(S.plan&&S.plan.length>1){x.strokeStyle='#22d3ee';x.lineWidth=2;x.beginPath();S.plan.forEach((p,i)=>{const q=P(p[0],p[1]);i?x.lineTo(q[0],q[1]):x.moveTo(q[0],q[1])});x.stroke();}
 (S.mission&&S.mission.targets||[]).forEach(t=>{const q=P(t.x,t.y);x.fillStyle=t.confirmed?'#22c55e':'#eab308';x.beginPath();x.arc(q[0],q[1],7,0,7);x.fill();x.fillStyle='#fff';x.font='bold 13px sans-serif';x.fillText('ID '+t.id,q[0]+9,q[1]-6);});
 if(S.robot){const q=P(S.robot[0],S.robot[1]),a=S.robot[2];x.fillStyle='#ef4444';x.beginPath();x.arc(q[0],q[1],6,0,7);x.fill();x.strokeStyle='#ef4444';x.lineWidth=3;x.beginPath();x.moveTo(q[0],q[1]);x.lineTo(q[0]+14*Math.cos(a),q[1]-14*Math.sin(a));x.stroke();}
}
mapImg.onload=draw;setInterval(tick,700);tick();
</script></body></html>"""


class Dashboard(Node):
    def __init__(self, run_link, camera_topic):
        super().__init__("demo_dashboard")
        self.lock = threading.Lock()
        self.bridge = CvBridge()
        self.run_link = run_link
        latch = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                           durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.tf = Buffer()
        self.tf_listener = TransformListener(self.tf, self)
        self.mission, self.guard, self.plan, self.blocked, self.prior_room = {}, {}, [], {}, {}
        self.map_png, self.map_info, self.map_version = None, None, 0
        self.cam_jpg, self.debug_jpg, self.debug_t = None, None, 0.0
        self.samples = {k: deque(maxlen=40) for k in ("scan", "odom", "camera", "aruco")}
        self.create_subscription(String, "/mission/status", lambda m: self.set("mission", json.loads(m.data)), latch)
        self.create_subscription(String, "/demo/guard_state", lambda m: self.set("guard", json.loads(m.data)), latch)
        self.create_subscription(String, "/demo/blocked_zones", lambda m: self.set("blocked", json.loads(m.data)), latch)
        self.create_subscription(String, "/demo/prior_room", lambda m: self.set("prior_room", json.loads(m.data)), latch)
        self.create_subscription(OccupancyGrid, "/map", self.on_map, latch)
        self.create_subscription(Path, "/plan", self.on_plan, 5)
        self.create_subscription(LaserScan, "/scan", lambda m: self.sample("scan", m), qos_profile_sensor_data)
        self.create_subscription(Odometry, "/odom", lambda m: self.sample("odom", m), qos_profile_sensor_data)
        cam_type = CompressedImage if camera_topic.endswith("/compressed") else Image
        self.create_subscription(cam_type, camera_topic, self.on_camera, qos_profile_sensor_data)
        self.create_subscription(Image, "/aruco/debug_image", self.on_debug, 2)
        self.estop = self.create_publisher(Bool, "/demo/estop", latch)
        self.start = self.create_client(Trigger, "/mission/start")
        self.abort = self.create_client(Trigger, "/mission/abort")
        self.last_cam = 0.0

    def set(self, key, value):
        with self.lock:
            setattr(self, key, value)

    def sample(self, key, msg):
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        self.samples[key].append((time.monotonic(), time.time() - stamp))

    def on_plan(self, msg):
        pts = [(p.pose.position.x, p.pose.position.y) for p in msg.poses]
        step = max(1, len(pts) // 150)
        self.set("plan", [list(p) for p in pts[::step]])

    def on_map(self, msg):
        h, w = msg.info.height, msg.info.width
        grid = np.array(msg.data, dtype=np.int16).reshape(h, w)
        img = np.full((h, w), 205, np.uint8)
        img[(grid >= 0) & (grid < 50)] = 254
        img[grid >= 65] = 0
        ok, png = cv2.imencode(".png", np.flipud(img))
        with self.lock:
            self.map_png = png.tobytes() if ok else None
            self.map_info = dict(resolution=msg.info.resolution, width=w, height=h,
                                 origin=[msg.info.origin.position.x, msg.info.origin.position.y])
            self.map_version += 1

    def on_camera(self, msg):
        self.sample("camera", msg)
        if time.monotonic() - self.last_cam < 0.3:
            return
        self.last_cam = time.monotonic()
        if isinstance(msg, CompressedImage):
            if "jpeg" in msg.format or "jpg" in msg.format:
                self.set("cam_jpg", bytes(msg.data))  # already JPEG: pass through
                return
            img = cv2.imdecode(np.frombuffer(bytes(msg.data), np.uint8), cv2.IMREAD_COLOR)
        else:
            img = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 70])
        if ok:
            self.set("cam_jpg", jpg.tobytes())

    def on_debug(self, msg):
        self.sample("aruco", msg)
        img = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        cv2.putText(img, "ArUco detected", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 75])
        if ok:
            with self.lock:
                self.debug_jpg, self.debug_t = jpg.tobytes(), time.monotonic()

    def camera_bytes(self):
        with self.lock:
            if self.debug_jpg and time.monotonic() - self.debug_t < 1.5:
                return self.debug_jpg
            return self.cam_jpg

    def state(self):
        now = time.monotonic()
        sensors = {}
        names = {"scan": "LiDAR /scan", "odom": "odom", "camera": "카메라 RGB", "aruco": "ArUco 검출 영상"}
        for key, rows in self.samples.items():
            recent = [r for r in rows if now - r[0] < 3.0]
            rate = (len(recent) - 1) / (recent[-1][0] - recent[0][0]) if len(recent) > 2 and recent[-1][0] > recent[0][0] else None
            sensors[names[key]] = dict(rate=rate, age_ms=recent[-1][1] * 1000 if recent else None)
        robot = None
        try:
            tr = self.tf.lookup_transform("map", "base_link", Time()).transform
            q = tr.rotation
            robot = [tr.translation.x, tr.translation.y,
                     math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))]
        except Exception:
            pass
        perception = {}
        try:
            with open(f"{self.run_link}/perception_metrics.json") as f:
                perception = json.load(f)
        except (OSError, ValueError):
            pass
        with self.lock:
            return dict(mission=self.mission, guard=self.guard, plan=self.plan, robot=robot, sensors=sensors,
                        blocked=self.blocked, prior_room=self.prior_room,
                        perception=perception,
                        map=None if self.map_info is None else dict(self.map_info, version=self.map_version))

    def action(self, name):
        if name == "estop":
            self.estop.publish(Bool(data=True))
            return "비상정지를 걸었습니다. 해제 전까지 로봇에 명령이 전달되지 않습니다."
        if name == "release":
            self.estop.publish(Bool(data=False))
            return "비상정지를 해제했습니다."
        client = {"go": self.start, "abort": self.abort}.get(name)
        if client is None:
            return "알 수 없는 동작"
        if not client.service_is_ready():
            return f"{client.srv_name} 서비스가 아직 없습니다 (시연 스택 실행 전)."
        client.call_async(Trigger.Request())
        return {"go": "시작 신호를 보냈습니다.", "abort": "중단 요청: 지도와 마커를 저장합니다."}[name]


def serve(node, port):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def send(self, code, body, ctype):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = self.path.split("?")[0]
            if path == "/":
                self.send(200, PAGE.encode(), "text/html; charset=utf-8")
            elif path == "/state.json":
                self.send(200, json.dumps(node.state()).encode(), "application/json")
            elif path == "/map.png" and node.map_png:
                self.send(200, node.map_png, "image/png")
            elif path == "/camera.jpg" and node.camera_bytes():
                self.send(200, node.camera_bytes(), "image/jpeg")
            else:
                self.send(404, b"", "text/plain")

        def do_POST(self):
            name = self.path.rsplit("/", 1)[-1]
            msg = node.action(name)
            self.send(200, json.dumps({"message": msg}).encode(), "application/json")

    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", type=int, default=8770)
    ap.add_argument("--run-link", default=f"{__import__('os').path.expanduser('~')}/tb4_demo/runs/current")
    ap.add_argument("--camera", default="/oakd/rgb/image_raw/compressed")
    a = ap.parse_args()
    rclpy.init()
    node = Dashboard(a.run_link, a.camera)
    threading.Thread(target=serve, args=(node, a.port), daemon=True).start()
    print(f"dashboard http://127.0.0.1:{a.port}/", flush=True)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
