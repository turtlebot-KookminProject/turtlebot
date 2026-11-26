#!/usr/bin/env python3
"""Mission dashboard for the TurtleBot4 demo (web page, http://127.0.0.1:8770/).

Shows mission state and clock, found markers, SLAM map with robot/path/markers,
the camera (ArUco overlay when a marker is detected), sensor rates and latency,
and the command guard. Buttons: start, emergency stop, release, abort+save.
Read-only except for those four buttons, which need the per-process page token.
"""

import argparse
import base64
import hmac
import json
import math
import os
import secrets
import shlex
import shutil
import subprocess
import threading
import time
from pathlib import Path as FilePath
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import PolygonStamped
from sensor_msgs_py import point_cloud2
from nav_msgs.msg import OccupancyGrid, Odometry, Path
from rclpy.node import Node
from rclpy.qos import (DurabilityPolicy, QoSProfile, ReliabilityPolicy,
                       qos_profile_sensor_data)
from rclpy.time import Time
from sensor_msgs.msg import CompressedImage, Image, LaserScan, PointCloud2
from std_msgs.msg import Bool, String
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformListener

TOKEN_SLOT = "__DASHBOARD_TOKEN__"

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
main{grid-template-columns:minmax(300px,1.4fr) minmax(220px,.83fr) minmax(235px,1fr);align-items:start}section{min-width:0}h2{color:#9edbd4;letter-spacing:.04em}canvas{height:min(53vh,510px);object-fit:contain;background:#111820}img{max-height:32vh;object-fit:contain}small,label{font-size:13px;line-height:1.8}p{font-size:14px;line-height:1.5;margin:7px 0 15px}.bar{height:12px;display:flex;border-radius:4px;overflow:hidden;background:#34383e}.bar i{display:block}button{font-size:14px}td{overflow-wrap:anywhere}@media(max-width:850px){main{grid-template-columns:1fr 1fr}section:first-child{grid-column:1/-1}}@media(max-width:520px){main{display:block}section{margin-bottom:8px}}
</style></head><body>
<header><h1>TurtleBot4 무선 마커 탐색</h1><span id="state" class="pill">-</span>
<span class="big" id="clock">0 / 600 s</span><span id="found" class="pill">찾은 마커 0</span>
<button id="go" onclick="act('go')">시작</button><button id="estop" onclick="act('estop')">비상정지</button>
<button id="release" onclick="act('release')">정지 해제</button><button id="abort" onclick="act('abort')">중단·저장</button>
<span id="msg"></span></header>
<main><section><h2>01　주행 지도</h2><label><input type="checkbox" id="global" checked onchange="draw()">전역 비용</label> <label><input type="checkbox" id="local" checked onchange="draw()">지역 비용</label> <small>낮음 → 높음: 주황 → 빨강</small><canvas id="map"></canvas>
<small>청록 경로 · 남색 궤적 · 파랑 LiDAR · 분홍 가상벽 · 보라 탐색점 · ◇ 목표</small><p id="explore"></p><h2>마커 기록</h2><table id="markers"></table><p id="cand"></p></section>
<section><h2>02　카메라</h2><img id="cam" alt="카메라 수신 대기"><h2>링크 품질 · 수신율 / 샘플 나이</h2><table id="sensors"></table><h2 style="margin-top:12px">인식 단계</h2><table id="perc"></table></section>
<section><h2>03　시간 예산</h2><p id="eta"></p><div class="bar" id="bar"></div><p id="budget"></p><h2>속도 · 선속도 / 각속도</h2><table id="speed"></table><h2 style="margin-top:12px">안전 검사</h2><table id="guard"></table></section></main>
<script>
let mapImg=null,mapMeta=null,mapLoading=false,S={};const TOKEN='__DASHBOARD_TOKEN__';
async function act(a){let t;try{const r=await fetch('/action/'+a,{method:'POST',headers:{'Content-Type':'application/json','X-Dashboard-Token':TOKEN},body:'{}'});t=(await r.json()).message;}catch(e){t='요청 실패: '+e}document.getElementById('msg').textContent=t||'';}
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
 const el=id=>document.getElementById(id), fix=n=>Number.isFinite(n)?n.toFixed(2):'—';
 const args=S.settings||{}, total=Number(args.targets)||3, sec=m.elapsed_sec||0;
 el('eta').textContent=conf.length?`현재 발견 속도 기준 ${Math.round(sec*Math.max(total,conf.length)/conf.length)}초에 완료 예상`:'첫 확정 마커 이후 완료 시간 추정';
 const labels={drive:'주행',scan:'스캔',recovery:'복구',idle:'대기'}, colors={drive:'#34d399',scan:'#60a5fa',recovery:'#f59e0b',idle:'#94a3b8'};
 const parts=Object.entries(S.budget||{});el('bar').innerHTML=parts.map(([k,v])=>`<i style="width:${100*v/Math.max(1,sec)}%;background:${colors[k]}"></i>`).join('');
 el('budget').textContent=parts.map(([k,v])=>labels[k]+' '+Math.round(v)+'초').join(' · ')||'이벤트 수신 대기';
 el('speed').innerHTML=[['명령',g.command],['실측',S.measured],['상한',[args.speed,args.max_w]]].map(([k,p])=>row('',[k,fix(p?.[0])+' m/s',fix(p?.[1])+' rad/s'])).join('');
 const ep=S.explore, goal=ep?.goal||S.goal, ca=S.candidates?.candidates;
 el('explore').textContent='목표: '+(goal?.kind==='marker_pending'?`ID ${goal.id} 우선 · 이전 경로 취소 중`:goal?.kind==='marker_observe'?`ID ${goal.id} 정지 관측 중`:goal?`${goal.kind} (${fix(goal.x)}, ${fix(goal.y)})`:'없음')+'　·　탐색 계획: '+(ep?`${ep.waypoints?.length||0}점 / `+(ep.scan_skipped?'스캔 생략':(ep.scan_sectors||[]).map(p=>p.join('~')+'°').join(', ')||'섹터 없음'):'데이터 없음');
 el('cand').textContent='마커 후보: '+(ca?(ca.map(c=>`ID ${c.id??'?'} · 점수 ${fix(c.score)} · ${fix(c.range)} m`).join(' / ')||'0개'):'데이터 없음');
 if(!tg.length)el('markers').innerHTML=row('',['아직 관측된 마커 없음']);
 const blocked=esc(g.blocked||'');
 document.getElementById('guard').innerHTML=
  row('',['전달',!g.utc?'수신 없음':((Date.now()/1000-g.utc)>4?'갱신 지연':g.estop?'<span class="pill bad">비상정지</span>':(blocked?'<span class="pill warn">차단: '+blocked+'</span>':(g.active?'<span class="pill ok">통과</span>':'대기')))])+
  row('',['바퀴',g.wheels==null?'—':g.wheels?'활성':'비활성'])+
  row('',['전방 여유',g.front==null?'-':g.front+' m'])+row('',['배터리',g.battery==null?'-':Math.round(g.battery*100)+' %'])+
  row('',['도크',g.docked==null?'-':(g.docked?'도크 위':'해제')])+
  (S.prior_room&&S.prior_room.scope?row('',['개발 모드',S.prior_room.locked?'<span class="pill warn">거울·유리 = 벽 처리 중</span>':'<span class="pill">거울·유리 벽: 지도 정합 대기</span>']):'');
 document.getElementById('sensors').innerHTML=Object.entries(S.sensors||{}).map(([k,v])=>row('',[esc(k),v.rate==null?'수신 없음':v.rate.toFixed(1)+' Hz',v.age_ms==null?'-':Math.round(v.age_ms)+' ms'])).join('');
 document.getElementById('perc').innerHTML=Object.entries(S.perception||{}).filter(([k])=>['paired','candidates','observations','tf_failed'].includes(k)).map(([k,v])=>row('',[esc(k),esc(v)])).join('')||row('',['인식 통계 수신 대기']);
 const nextMap=S.map;
 if(nextMap?.image_png&&!mapLoading&&nextMap.version!==mapMeta?.version){
  const image=new Image();
  mapLoading=true;
  image.onload=()=>{mapImg=image;mapMeta=nextMap;mapLoading=false;draw();};
  image.onerror=()=>{mapLoading=false;};
  image.src='data:image/png;base64,'+nextMap.image_png;
 }
 draw(); document.getElementById('cam').src='/camera.jpg?t='+Date.now();
}
function draw(){
 const c=document.getElementById('map'),x=c.getContext('2d');if(!mapImg||!mapMeta)return;
 const sc=Math.max(1,Math.floor(560/Math.max(mapImg.width,mapImg.height)));c.width=mapImg.width*sc;c.height=mapImg.height*sc;
 x.imageSmoothingEnabled=false;x.drawImage(mapImg,0,0,c.width,c.height);
 const M=mapMeta,P=(px,py)=>[(px-M.origin[0])/M.resolution*sc,c.height-(py-M.origin[1])/M.resolution*sc];
 const line=(pts,color,close=false)=>{if(!pts?.length)return;x.strokeStyle=color;x.lineWidth=2;x.beginPath();pts.forEach((p,i)=>i?x.lineTo(...P(...p)):x.moveTo(...P(...p)));if(close)x.closePath();x.stroke()};
 for(const [key,L] of Object.entries(S.costs||{})){if(!document.getElementById(key).checked)continue;
 const raw=atob(L.data),d=L.resolution*sc/M.resolution;x.save();x.translate(...P(...L.origin));x.rotate(-L.yaw);
 for(let i=0;i<raw.length;i++){const v=raw.charCodeAt(i);if(!v)continue;x.fillStyle=`rgba(235,${Math.round(180-150*v/100)},30,${.17+.50*v/100})`;x.fillRect(i%L.width*d,-(1+Math.floor(i/L.width))*d,d,d)}x.restore()}
 const layers=S.layers||{},ep=S.explore||{};
 line(S.trail,'#334e86');line(layers.footprint,'#dc2626',true);line(ep.waypoints,'#8b5cf6');
 for(const [key,color] of [['scan','#2563eb'],['virtual','#db2777']]){x.fillStyle=color;for(const p of layers[key]||[])x.fillRect(...P(...p),2,2)}
 for(const c of S.candidates?.candidates||[]){x.strokeStyle='#a21caf';x.beginPath();x.arc(...P(c.x,c.y),6,0,7);x.stroke()}
 const goal=ep.goal||S.goal;if(goal&&Number.isFinite(goal.x)){const [u,v]=P(goal.x,goal.y);x.save();x.translate(u,v);x.rotate(.785);x.strokeStyle='#632da5';x.strokeRect(-5,-5,10,10);x.restore()}
 const o=P(0,0);x.strokeStyle='#888';x.beginPath();x.arc(o[0],o[1],5,0,7);x.stroke();
 ((S.prior_room&&S.prior_room.boundary)||[]).forEach(ring=>{x.strokeStyle='#16a34a';x.lineWidth=2;x.beginPath();ring.forEach((p,i)=>{const q=P(p[0],p[1]);i?x.lineTo(q[0],q[1]):x.moveTo(q[0],q[1])});x.closePath();x.stroke();});
 ((S.prior_room&&S.prior_room.walls)||[]).forEach(p=>{const q=P(p[0],p[1]);x.fillStyle='#dc2626';x.fillRect(q[0]-1.5,q[1]-1.5,3,3);});
 (S.blocked&&S.blocked.zones||[]).forEach(z=>{const q=P(z.x,z.y),r=(z.radius_m||S.blocked.radius_m)/M.resolution*sc;x.fillStyle='rgba(239,68,68,0.18)';x.strokeStyle='#ef4444';x.lineWidth=1.5;x.beginPath();x.arc(q[0],q[1],r,0,7);x.fill();x.stroke();});
 if(!['marker_pending','marker_observe'].includes(ep.goal?.kind)&&S.plan?.length>1){x.strokeStyle='#22d3ee';x.lineWidth=2;x.beginPath();S.plan.forEach((p,i)=>{const q=P(p[0],p[1]);i?x.lineTo(q[0],q[1]):x.moveTo(q[0],q[1])});x.stroke();}
 (S.mission&&S.mission.targets||[]).forEach(t=>{const q=P(t.x,t.y);x.fillStyle=t.confirmed?'#22c55e':'#eab308';x.beginPath();x.arc(q[0],q[1],7,0,7);x.fill();x.fillStyle='#172032';x.font='bold 13px sans-serif';x.fillText('ID '+t.id,q[0]+9,q[1]-6);});
 if(S.robot){const q=P(S.robot[0],S.robot[1]),a=S.robot[2];x.fillStyle='#ef4444';x.beginPath();x.arc(q[0],q[1],6,0,7);x.fill();x.strokeStyle='#ef4444';x.lineWidth=3;x.beginPath();x.moveTo(q[0],q[1]);x.lineTo(q[0]+14*Math.cos(a),q[1]-14*Math.sin(a));x.stroke();}
}
for(const id of ['global','local'])document.getElementById(id).addEventListener('change',draw);
function poll(){tick().finally(()=>setTimeout(poll,700));}
poll();
</script></body></html>"""


def read_object(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def restart_script(mode, home=None):
    """Build the shell command that stops the finished stack and starts a new run."""
    if mode not in ("start", "start-real"):
        raise ValueError(f"unsupported restart mode: {mode}")
    base = FilePath(home) if home is not None else FilePath.home()
    field = shlex.quote(str(base / "tb4_demo" / "field.sh"))
    return f"bash {field} stop; TB4_NO_BROWSER=1 bash {field} {mode} && bash {field} go"


def read_budget(path, elapsed):
    totals = dict(drive=0., scan=0., recovery=0., idle=0.)
    start = goal = None
    mode, last = 'idle', 0.
    try:
        with path.open() as stream:
            for line in stream:
                try:
                    e = json.loads(line)
                    name, stamp = e['event'], float(e['time'])
                except (ValueError, KeyError, TypeError):
                    continue  # includes an unfinished JSONL tail
                if name == 'started':
                    start = stamp
                if start is None:
                    continue
                t = max(last,min(elapsed,stamp-start))
                totals[mode] += t-last
                last = t
                if name == 'navigate':
                    mode,goal = 'drive',e
                elif name in ('scan','recovery_start'):
                    mode,goal = ('scan' if name=='scan' else 'recovery'),None
                elif name in ('action_result','recovery_end','finished'):
                    if mode != 'recovery' or name != 'action_result':
                        mode,goal = 'idle',None
        totals[mode] += max(0,elapsed-last)
    except OSError:
        return None,None
    return (totals if start is not None else None),goal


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
        self.create_subscription(LaserScan, "/scan", self.on_scan, qos_profile_sensor_data)
        self.create_subscription(Odometry, "/odom", self.on_odom, qos_profile_sensor_data)
        self.costs, self.layers, self.last_layer = {}, {}, {}
        self.trail = deque(maxlen=1500)
        self.explore = self.candidates = self.measured = None
        for key in ('global', 'local'):
            self.create_subscription(OccupancyGrid, f'/{key}_costmap/costmap',
                                     lambda m, k=key: self.on_cost(k, m), latch)
        self.create_subscription(PolygonStamped, '/local_costmap/published_footprint', self.on_polygon, qos_profile_sensor_data)
        self.create_subscription(PointCloud2, '/demo/virtual_obstacles', self.on_cloud, qos_profile_sensor_data)
        for key, topic in [('explore','explore_plan'), ('candidates','marker_candidates')]:
            self.create_subscription(String, '/demo/'+topic, lambda m,k=key: self.on_json(k,m), qos_profile_sensor_data)
        cam_type = CompressedImage if camera_topic.endswith("/compressed") else Image
        self.create_subscription(cam_type, camera_topic, self.on_camera, qos_profile_sensor_data)
        self.create_subscription(Image, "/aruco/debug_image", self.on_debug, 2)
        self.estop = self.create_publisher(Bool, "/demo/estop", latch)
        self.start = self.create_client(Trigger, "/mission/start")
        self.abort = self.create_client(Trigger, "/mission/abort")
        self.spawn = self._spawn_restart
        self.unit_active = self._unit_active
        self.last_cam = 0.0

    @staticmethod
    def _unit_active(unit):
        if shutil.which("systemctl") is None:
            return False
        return subprocess.run(
            ["systemctl", "--user", "is-active", "--quiet", unit],
            check=False,
        ).returncode == 0

    @staticmethod
    def _spawn_restart(cmd):
        env = os.environ.copy()
        if os.name == "posix" and os.uname().sysname == "Linux":
            env.setdefault("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}")
        if cmd[0] == "systemd-run":
            subprocess.run(cmd, check=True, env=env)
        else:
            subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
                env=env,
            )

    def set(self, key, value):
        with self.lock:
            setattr(self, key, value)

    def sample(self, key, msg):
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        with self.lock:
            self.samples[key].append((time.monotonic(), self.get_clock().now().nanoseconds*1e-9 - stamp))

    def on_json(self, key, msg):
        try:
            value = json.loads(msg.data)
            if isinstance(value, dict):
                self.set(key, value)
        except ValueError as exc:
            self.get_logger().warning(f'Invalid {key}: {exc}', throttle_duration_sec=10)

    def pose_in_map(self, frame):
        if frame == 'map':
            return 0., 0., 0.
        try:
            tr = self.tf.lookup_transform('map', frame, Time()).transform
        except Exception:
            return None
        q = tr.rotation
        return tr.translation.x, tr.translation.y, math.atan2(2*(q.w*q.z+q.x*q.y), 1-2*(q.y*q.y+q.z*q.z))

    def project(self, frame, points):
        pose = self.pose_in_map(frame)
        if pose is None:
            return []
        x,y,a = pose
        c,s = math.cos(a), math.sin(a)
        return [[x+c*i-s*j, y+s*i+c*j] for i,j in points if math.isfinite(i) and math.isfinite(j)]

    def on_cost(self, key, msg):
        if time.monotonic()-self.last_layer.get(key,-math.inf) < 1:
            return
        info = msg.info
        origin = info.origin
        pose = self.pose_in_map(msg.header.frame_id)
        if not pose or not info.width or not info.height:
            return
        self.last_layer[key] = time.monotonic()
        data = np.asarray(msg.data, dtype=np.int8).reshape(info.height, info.width)
        # Maximum pooling preserves thin lethal walls; unknown/free are transparent. Pool only when the grid is
        # large (step 1 for the 3 m local costmap): pooling widened every obstacle by up to 0.15 m on screen.
        step = max(1, math.ceil(max(data.shape)/320))
        pad = np.pad(data, ((0, -info.height%step),(0,-info.width%step)),constant_values=-1)
        grid = pad.reshape(pad.shape[0]//step,step,-1,step).max(axis=(1,3)).clip(0,100).astype('uint8')
        ox,oy = self.project(msg.header.frame_id,[(origin.position.x,origin.position.y)])[0]
        q = origin.orientation
        yaw = pose[2]+math.atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z))
        layer = dict(origin=[ox,oy], yaw=yaw, resolution=step*info.resolution,width=grid.shape[1],data=base64.b64encode(grid).decode())
        with self.lock:
            self.costs[key] = layer

    def points(self, key, frame, pts):
        projected = self.project(frame,pts)
        with self.lock:
            self.layers[key] = projected

    def on_scan(self,m):
        self.sample('scan',m)
        step = max(1, math.ceil(len(m.ranges)/240))
        self.points('scan',m.header.frame_id, ((r*math.cos(m.angle_min+i*m.angle_increment),r*math.sin(m.angle_min+i*m.angle_increment))
                    for i in range(0,len(m.ranges),step) for r in [m.ranges[i]] if m.range_min<=r<=m.range_max))

    def on_polygon(self,m):
        self.points('footprint',m.header.frame_id,((p.x,p.y) for p in m.polygon.points))

    def on_cloud(self,m):
        rows = point_cloud2.read_points(m,field_names=['x','y'],skip_nans=True)
        self.points('virtual',m.header.frame_id,((float(p['x']),float(p['y'])) for p in rows[::max(1,math.ceil(len(rows)/1000))]))

    def on_odom(self,m):
        self.sample('odom',m)
        self.set('measured',[m.twist.twist.linear.x,m.twist.twist.angular.z])
        pose = self.pose_in_map('base_link')
        if pose:
            with self.lock:
                if not self.trail or math.dist(self.trail[-1],pose[:2]) >= .08:
                    self.trail.append(pose[:2])

    def on_plan(self, msg):
        pts = [(p.pose.position.x, p.pose.position.y) for p in msg.poses]
        step = max(1, len(pts) // 150)
        self.set("plan", [list(p) for p in pts[::step]])

    def on_map(self, msg):
        if time.monotonic()-self.last_layer.get("map",-math.inf) < 1:
            return
        self.last_layer["map"] = time.monotonic()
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
        with self.lock:
            samples = {key:list(rows) for key,rows in self.samples.items()}
        for key, rows in samples.items():
            recent = [r for r in rows if now - r[0] < 3.0]
            rate = (len(recent) - 1) / (recent[-1][0] - recent[0][0]) if len(recent) > 2 and recent[-1][0] > recent[0][0] else None
            sensors[names[key]] = dict(rate=rate, age_ms=(rows[-1][1]+now-rows[-1][0])*1000 if rows else None)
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
        args = read_object(FilePath(self.run_link)/'run_args.json')
        elapsed = self.mission.get('elapsed_sec',0)
        budget, goal = read_budget(FilePath(self.run_link)/'events.jsonl', elapsed)
        with self.lock:
            return dict(costs=dict(self.costs), layers=dict(self.layers), trail=list(self.trail),
                        explore=self.explore,candidates=self.candidates,measured=self.measured,
                        settings=args,budget=budget,goal=goal,mission=self.mission, guard=self.guard, plan=self.plan, robot=robot, sensors=sensors,
                        blocked=self.blocked, prior_room=self.prior_room,
                        perception=perception,
                        map=None if self.map_info is None else dict(
                            self.map_info, version=self.map_version,
                            image_png=base64.b64encode(self.map_png).decode("ascii")))

    def log_operator(self, event, **fields):
        """Append to the current run's operator_events.jsonl (also written by demo_relay.py)."""
        try:
            with open(FilePath(self.run_link) / "operator_events.jsonl", "a") as f:
                f.write(json.dumps(dict(time=time.time(), event=event, source="dashboard",
                                        mission_state=self.mission.get("state"), **fields)) + "\n")
        except OSError as exc:
            self.get_logger().warning(f"operator_events.jsonl: {exc}", throttle_duration_sec=30)

    def action(self, name):
        msg = self._action(name)
        self.log_operator("dashboard_action", action=name, result=msg)
        return msg

    def _restart_finished(self):
        if os.environ.get("TB4_DASH_RESTART") == "0":
            return "이번 주행은 종료됨: field.sh stop → start → go 필요"
        if self.unit_active("tb4-field-restart"):
            return "재시작이 이미 진행 중입니다."
        args = read_object(FilePath(self.run_link) / "run_args.json")
        mode = "start" if args.get("dev_glass_guard") else "start-real"
        home = FilePath.home()
        runs_dir = home / "tb4_demo" / "runs"
        runs_dir.mkdir(parents=True, exist_ok=True)
        log_path = runs_dir / f"restart_{time.strftime('%Y%m%d_%H%M%S')}.log"
        wrapped = f"{restart_script(mode, home)} > {shlex.quote(str(log_path))} 2>&1"
        if shutil.which("systemd-run") is not None:
            cmd = [
                "systemd-run", "--user", "--unit=tb4-field-restart",
                "--collect", "/bin/bash", "-lc", wrapped,
            ]
        elif shutil.which("setsid") is not None:
            cmd = ["setsid", "/bin/bash", "-lc", wrapped]
        else:
            cmd = ["/bin/bash", "-lc", wrapped]
        try:
            self.spawn(cmd)
        except Exception as exc:
            return f"재시작 실패: {exc}"
        return (
            "이전 주행이 종료되어 새 주행을 시작합니다 (정리 → 준비 → 시작, 약 1~2분). "
            f"도크 위라면 먼저 언도킹(field.sh undock)하세요. 로그: {log_path}"
        )

    def _action(self, name):
        if name == "estop":
            self.estop.publish(Bool(data=True))
            return "비상정지를 걸었습니다. 해제 전까지 로봇에 명령이 전달되지 않습니다."
        if name == "release":
            self.estop.publish(Bool(data=False))
            return "비상정지를 해제했습니다."
        if name == "go":
            with self.lock:
                finished = self.mission.get("state") == "finished"
            if finished:
                return self._restart_finished()
        client = {"go": self.start, "abort": self.abort}.get(name)
        if client is None:
            return "알 수 없는 동작"
        if not client.service_is_ready():
            return f"{client.srv_name} 서비스가 아직 없습니다 (시연 스택 실행 전)."
        done = threading.Event()
        future = client.call_async(Trigger.Request())
        future.add_done_callback(lambda _f: done.set())
        if future.done():
            done.set()
        if not done.wait(3.0):
            return "응답 없음 (3초)"
        try:
            res = future.result()
        except Exception as exc:
            return f"서비스 오류: {exc}"
        if not getattr(res, "success", False):
            prefix = "시작 거부" if name == "go" else "중단 거부"
            return f"{prefix}: {res.message}"
        fallback = {"go": "시작 신호를 보냈습니다.", "abort": "중단 요청: 지도와 마커를 저장합니다."}[name]
        return res.message or fallback


def make_server(node, port, token, extra_hosts=()):
    """Loopback HTTP server. Control POSTs need an allowed Host, a matching Origin (when sent),
    a JSON content type (forces a CORS preflight) and the per-process page token."""
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def send(self, code, body, ctype):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            # No framing: a hostile page must not overlay the real buttons (clickjacking).
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Content-Security-Policy", "frame-ancestors 'none'")
            self.end_headers()
            self.wfile.write(body)

        def host_ok(self):
            return self.headers.get("Host", "").lower() in allowed

        def do_GET(self):
            path = self.path.split("?")[0]
            if path == "/":
                # Only a page fetched through an allowed Host carries the token; a DNS-rebound
                # origin can still view, but its buttons get 403.
                page = PAGE.replace(TOKEN_SLOT, token if self.host_ok() else "")
                self.send(200, page.encode(), "text/html; charset=utf-8")
            elif path == "/state.json":
                self.send(200, json.dumps(node.state()).encode(), "application/json")
            elif path == "/map.png" and node.map_png:
                self.send(200, node.map_png, "image/png")
            elif path == "/camera.jpg" and node.camera_bytes():
                self.send(200, node.camera_bytes(), "image/jpeg")
            else:
                self.send(404, b"", "text/plain")

        def refuse(self, why):
            node.log_operator("dashboard_refused", reason=why, path=self.path[:80],
                              host=self.headers.get("Host", "")[:80], origin=(self.headers.get("Origin") or "")[:80])
            self.send(403, json.dumps({"message": f"요청 거부: {why}"}).encode(), "application/json")

        def do_POST(self):
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                length = -1
            if not 0 <= length <= 4096:
                return self.refuse("본문 길이")
            self.rfile.read(length)
            origin = self.headers.get("Origin")
            ctype = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
            if not self.host_ok():
                return self.refuse("Host")
            if origin is not None and origin.lower() not in {"http://" + h for h in allowed}:
                return self.refuse("Origin")
            if ctype != "application/json":
                return self.refuse("Content-Type")
            sent = self.headers.get("X-Dashboard-Token", "")
            if not token or not hmac.compare_digest(sent.encode(), token.encode()):
                return self.refuse("토큰")
            name = self.path.split("?")[0].rsplit("/", 1)[-1]
            msg = node.action(name)
            self.send(200, json.dumps({"message": msg}).encode(), "application/json")

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    bound = server.server_address[1]
    allowed = {f"127.0.0.1:{bound}", f"localhost:{bound}"} | {h.lower() for h in extra_hosts}
    return server


def serve(node, port, token, extra_hosts=()):
    make_server(node, port, token, extra_hosts).serve_forever()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", type=int, default=8770)
    ap.add_argument("--run-link", default=f"{__import__('os').path.expanduser('~')}/tb4_demo/runs/current")
    ap.add_argument("--camera", default="/oakd/rgb/image_raw/compressed")
    ap.add_argument("--allow-host", action="append", default=[], metavar="HOST:PORT",
                    help="extra Host for control buttons, e.g. an SSH tunnel 127.0.0.1:18770")
    from rclpy.utilities import remove_ros_args
    a = ap.parse_args(remove_ros_args()[1:])
    rclpy.init()
    node = Dashboard(a.run_link, a.camera)
    threading.Thread(target=serve, args=(node, a.port, secrets.token_urlsafe(32), a.allow_host), daemon=True).start()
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
