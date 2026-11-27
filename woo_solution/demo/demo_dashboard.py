#!/usr/bin/env python3
"""Mission dashboard for the TurtleBot4 demo (web page, http://127.0.0.1:8770/).

Shows mission state and clock, found markers, SLAM map with robot/path/markers,
the camera (ArUco overlay when a marker is detected), sensor rates and latency,
SOTA exploration telemetry, recent key events, and the command relay/guard.
Buttons: start/restart, emergency stop, release, abort+save.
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
import tempfile
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path as FilePath

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import PolygonStamped
from nav_msgs.msg import OccupancyGrid, Odometry, Path
from rclpy.node import Node
from rclpy.qos import (DurabilityPolicy, QoSProfile, ReliabilityPolicy,
                       qos_profile_sensor_data)
from rclpy.time import Time
from sensor_msgs.msg import CompressedImage, Image, LaserScan, PointCloud2
from sensor_msgs_py import point_cloud2
from std_msgs.msg import Bool, String
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformListener

TOKEN_SLOT = "__DASHBOARD_TOKEN__"
SERVER_SLOT = "__DASHBOARD_SERVER_ID__"

PAGE = r"""<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>TurtleBot4 // Mission Workbench</title>
<style>
:root{--bg:#0b0b0d;--pane:#111114;--head:#17171b;--sub:#151519;--line:#26262c;--line2:#1d1d22;--txt:#e4e4e7;--dim:#a1a1aa;--muted:#71717a;--ok:#22c55e;--warn:#eab308;--bad:#ef4444;--sans:-apple-system,BlinkMacSystemFont,"Apple SD Gothic Neo","Noto Sans KR",sans-serif;--mono:ui-monospace,"SF Mono",Menlo,Consolas,"Liberation Mono",monospace}
*{box-sizing:border-box}
body{margin:0;font-family:var(--sans);background:var(--bg);color:var(--txt);font-size:12px;line-height:1.35}
header{display:flex;align-items:center;min-height:42px;background:var(--head);border-bottom:1px solid var(--line);padding:0 12px;gap:10px;flex-wrap:wrap}
.brand{display:flex;align-items:center;gap:8px;padding-right:10px;border-right:1px solid var(--line)}
h1{font-family:var(--mono);font-size:12px;font-weight:700;letter-spacing:.08em;text-transform:uppercase;margin:0;color:var(--txt)}
.sep{height:18px;width:1px;background:var(--line)}
.tag{display:inline-flex;align-items:center;gap:5px;padding:2px 7px;border-radius:2px;font-family:var(--mono);font-size:11px;font-weight:500;border:1px solid var(--line);background:var(--sub);color:var(--dim);white-space:nowrap}
.tag.muted{color:var(--muted)}
.tag.ok{color:#4ade80;border-color:rgba(34,197,94,.32);background:rgba(34,197,94,.06)}
.tag.warn{color:#fbbf24;border-color:rgba(234,179,8,.35);background:rgba(234,179,8,.07)}
.tag.bad{color:#f87171;border-color:rgba(239,68,68,.45);background:rgba(239,68,68,.10)}
.tag.info{color:var(--txt);border-color:#34343c;background:#1a1a1f}
.dot{width:6px;height:6px;border-radius:50%;background:currentColor;display:inline-block}
.clock{font-family:var(--mono);font-size:16px;font-weight:700;font-variant-numeric:tabular-nums;color:#fafafa;letter-spacing:-.02em}
.actions{display:flex;align-items:center;gap:6px;margin-left:auto;flex-wrap:wrap}
button{font-family:var(--sans);font-size:12px;font-weight:600;padding:5px 11px;border-radius:3px;border:1px solid #383840;cursor:pointer;background:#1c1c21;color:var(--txt);transition:background .12s,border-color .12s}
button:hover:not(:disabled){background:#25252b;border-color:#52525b}
button:disabled{opacity:.4;cursor:not-allowed}
#go{background:#e4e4e7;color:#09090b;border-color:#fafafa;font-weight:700}
#go:hover:not(:disabled){background:#ffffff}
#go:disabled{background:#27272a;color:var(--muted);border-color:#32323a;opacity:1}
#abort{color:#f59e0b;border-color:#423620}
#release.lit{background:#d97706;color:#09090b;border-color:#f59e0b;font-weight:700}
#estop{background:#b91c1c;color:#ffffff;border-color:#ef4444;font-weight:700;letter-spacing:.02em}
#estop:hover{background:#dc2626}
.subbar{background:#121216;border-bottom:1px solid var(--line);padding:6px 12px;display:flex;flex-direction:column;gap:6px}
#msg{font-family:var(--mono);font-size:11px;color:#fbbf24}
.banner{padding:6px 10px;background:#16161b;border:1px solid var(--line);border-left:3px solid #3f83f8;border-radius:2px;font-family:var(--mono);font-size:11px;color:var(--txt)}
.banner.err{border-left-color:var(--bad);background:#1c1214;color:#fecaca}
.banner pre{margin:5px 0 0;font-family:var(--mono);font-size:11px;white-space:pre-wrap;color:var(--dim);max-height:92px;overflow:auto;line-height:1.4}
main{display:grid;grid-template-columns:minmax(520px,1.42fr) minmax(460px,1fr);gap:1px;background:var(--line);min-height:calc(100vh - 43px)}
.col{display:flex;flex-direction:column;gap:1px;background:var(--line);min-width:0}
.pane{background:var(--pane);display:flex;flex-direction:column;min-width:0}
.pane.grow{flex:1}
.pane-head{min-height:30px;background:var(--head);border-bottom:1px solid var(--line);padding:4px 10px;display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap}
.pane-title{font-family:var(--mono);font-size:11px;font-weight:600;text-transform:uppercase;letter-spacing:.06em;color:var(--dim);margin:0}
.pane-body{padding:8px 10px}
.pane-body.flush{padding:0}
.split{display:grid;grid-template-columns:1fr 1fr;gap:1px;background:var(--line)}
.toggles{display:flex;flex-wrap:wrap;gap:4px 10px;font-size:11px;color:var(--dim)}
.toggles label{display:inline-flex;align-items:center;gap:4px;cursor:pointer;user-select:none}
.toggles input{accent-color:#e4e4e7;margin:0}
.map-stage{flex:1;display:flex;align-items:center;justify-content:center;background-color:#09090b;background-image:radial-gradient(rgba(255,255,255,.07) 1px,transparent 1px);background-size:16px 16px;padding:8px;min-height:430px}
canvas{width:100%;height:100%;max-height:560px;object-fit:contain;display:block}
.cam-stage{background:#070709;padding:6px;display:flex;align-items:center;justify-content:center}
img#cam{width:100%;max-height:220px;object-fit:contain;display:block;border:1px solid var(--line2)}
.pane-foot{border-top:1px solid var(--line);background:var(--head);padding:6px 10px;display:flex;flex-direction:column;gap:4px}
.legend{display:flex;flex-wrap:wrap;gap:4px 12px;font-family:var(--mono);font-size:10px;color:var(--muted)}
.lg{display:inline-flex;align-items:center;gap:4px}.sw{width:8px;height:8px;border-radius:1px;display:inline-block}.sw.dot{border-radius:50%}
.mono{font-family:var(--mono);font-variant-numeric:tabular-nums}.dim{color:var(--muted);font-size:11px}
.mono-line{margin:0;font-family:var(--mono);font-size:11px;color:var(--txt);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
table{width:100%;border-collapse:collapse;font-family:var(--mono);font-size:11px;font-variant-numeric:tabular-nums}
th{color:var(--muted);font-weight:500;font-size:10px;text-transform:uppercase;letter-spacing:.04em;padding:5px 8px;border-bottom:1px solid var(--line);text-align:left;background:var(--sub)}
td{padding:4px 8px;border-bottom:1px solid var(--line2);text-align:left;overflow-wrap:anywhere}
tr:last-child td{border-bottom:0}
tr:hover td{background:rgba(255,255,255,.02)}
.sub-rule{border-top:1px solid var(--line);margin-top:6px;padding-top:6px}
.bar{height:6px;display:flex;border-radius:1px;overflow:hidden;background:#222228;margin:5px 0}
.bar i{display:block;transition:width .25s ease}
.sota-list{display:flex;flex-direction:column}
.sota-row{display:flex;justify-content:space-between;gap:8px;padding:3px 0;border-bottom:1px solid var(--line2);font-family:var(--mono);font-size:11px}
.sota-row:last-child{border-bottom:0}
.sota-k{color:var(--muted);white-space:nowrap}.sota-v{color:var(--txt);text-align:right;overflow-wrap:anywhere}
.ev-list{display:flex;flex-direction:column;max-height:210px;overflow-y:auto}
.ev-item{display:flex;align-items:baseline;gap:10px;padding:4px 10px;border-bottom:1px solid var(--line2);font-family:var(--mono);font-size:11px}
.ev-item:last-child{border-bottom:0}
.ev-t{color:var(--muted);min-width:48px;text-align:right;font-variant-numeric:tabular-nums}
.ev-msg{color:var(--txt)}
@media(max-width:1080px){main{grid-template-columns:1fr}}
@media(max-width:640px){.split{grid-template-columns:1fr}.actions{margin-left:0}}
</style></head><body>
<header>
 <div class="brand">
  <h1>TurtleBot4</h1>
  <span id="conn" class="tag ok"><i class="dot"></i>연결 대기</span>
  <span id="run_name" class="tag muted">-</span>
 </div>
 <span id="state" class="tag">-</span>
 <span id="tier_pill" class="tag muted">T-</span>
 <span class="sep"></span>
 <span class="clock" id="clock">0 / 600 s</span>
 <span id="found" class="tag muted">찾은 마커 0</span>
 <div class="actions">
  <button id="go" onclick="act('go')">시작</button>
  <button id="abort" onclick="act('abort')">중단·저장</button>
  <button id="release" onclick="act('release')">정지 해제</button>
  <button id="estop" onclick="act('estop')">비상정지</button>
 </div>
</header>
<div id="subbar" class="subbar" style="display:none">
 <span id="msg"></span>
 <div id="restart_box" class="banner" style="display:none"></div>
</div>
<main>
 <div class="col">
  <section class="pane grow">
   <div class="pane-head">
    <h2 class="pane-title">01 // 주행 지도 · SLAM</h2>
    <div class="toggles">
     <label><input type="checkbox" id="global" checked onchange="draw()">전역비용</label>
     <label><input type="checkbox" id="local" checked onchange="draw()">지역비용</label>
     <label><input type="checkbox" id="show_scan" checked onchange="draw()">LiDAR</label>
     <label><input type="checkbox" id="show_plan" checked onchange="draw()">경로·궤적</label>
     <label><input type="checkbox" id="show_explore" checked onchange="draw()">탐색·제약</label>
    </div>
    <span class="mono dim" id="map_res">-</span>
   </div>
   <div class="map-stage"><canvas id="map"></canvas></div>
   <div class="pane-foot">
    <div class="legend">
     <span class="lg"><i class="sw" style="background:#22d3ee"></i>경로</span>
     <span class="lg"><i class="sw" style="background:#3b82f6"></i>궤적</span>
     <span class="lg"><i class="sw dot" style="background:#60a5fa"></i>LiDAR</span>
     <span class="lg"><i class="sw dot" style="background:#f472b6"></i>가상벽</span>
     <span class="lg"><i class="sw" style="background:#a78bfa"></i>탐색점</span>
     <span class="lg"><i class="sw" style="background:#7c3aed"></i>◇ 목표</span>
     <span class="lg"><i class="sw dot" style="background:#22c55e"></i>확정</span>
     <span class="lg"><i class="sw dot" style="background:#eab308"></i>관측</span>
     <span class="lg"><i class="sw" style="background:linear-gradient(90deg,#f59e0b,#ef4444)"></i>비용</span>
    </div>
    <p id="explore" class="mono-line"></p>
   </div>
  </section>
  <section class="pane">
   <div class="pane-head">
    <h2 class="pane-title">02 // 마커 기록</h2>
    <span id="cand" class="mono dim"></span>
   </div>
   <div class="pane-body flush"><table id="markers"></table></div>
  </section>
 </div>
 <div class="col">
  <section class="pane">
   <div class="pane-head">
    <h2 class="pane-title">03 // 카메라 · OAK-D</h2>
    <span id="cam_badge" class="tag muted">수신 대기</span>
   </div>
   <div class="cam-stage"><img id="cam" alt="카메라 수신 대기"></div>
  </section>
  <div class="split">
   <section class="pane">
    <div class="pane-head"><h2 class="pane-title">04 // 속도 · 릴레이</h2></div>
    <div class="pane-body">
     <table id="speed"></table>
     <div class="sub-rule"><table id="guard"></table></div>
    </div>
   </section>
   <section class="pane">
    <div class="pane-head"><h2 class="pane-title">05 // 시간 예산 · SOTA 요약</h2></div>
    <div class="pane-body">
     <div id="eta" class="mono dim"></div>
     <div class="bar" id="bar"></div>
     <div id="budget" class="mono dim"></div>
     <div id="sota" class="sub-rule sota-list">프로필 정보 대기 중</div>
    </div>
   </section>
  </div>
  <div class="split">
   <section class="pane">
    <div class="pane-head"><h2 class="pane-title">06 // 링크 품질 (Hz / ms)</h2></div>
    <div class="pane-body flush"><table id="sensors"></table></div>
   </section>
   <section class="pane">
    <div class="pane-head"><h2 class="pane-title">07 // 인식 파이프라인</h2></div>
    <div class="pane-body flush"><table id="perc"></table></div>
   </section>
  </div>
  <section class="pane grow">
   <div class="pane-head">
    <h2 class="pane-title">08 // 이벤트 로그</h2>
    <span class="mono dim">EVENTS</span>
   </div>
   <div class="pane-body flush"><div id="events" class="ev-list"></div></div>
  </section>
 </div>
</main>
<script>
let mapImg=null,mapMeta=null,mapLoading=false,camLoading=false,camLoadAt=0,busy=false,reloading=false,S={};
const TOKEN='__DASHBOARD_TOKEN__';const SERVER_ID='__DASHBOARD_SERVER_ID__';
const el=id=>document.getElementById(id), fix=n=>Number.isFinite(n)?n.toFixed(2):'—';
function cls(e,c){if(e)e.className='tag'+(c?' '+c:'')}
// Values come from this robot's own ROS topics on a 127.0.0.1-only server; strings are still escaped.
function esc(v){return String(v).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]))}
function row(t,cells){return '<tr>'+cells.map(c=>'<td>'+c+'</td>').join('')+'</tr>'}
function syncSubbar(){
 const msgTxt=(el('msg')?.textContent||'').trim(),rs=S.restart||{},showBox=!!(rs.active||rs.stage);
 const sb=el('subbar');if(sb&&sb.style)sb.style.display=(msgTxt||showBox)?'flex':'none';
}
function maybeReload(reason){
 if(reloading)return;
 reloading=true;
 if(el('msg'))el('msg').textContent=reason;
 syncSubbar();
 if(typeof location!=='undefined'&&location.reload)setTimeout(()=>location.reload(),600);
}
async function act(a){
 if(a!=='estop'&&busy)return;
 if(a!=='estop'){busy=true;updateButtons();}
 let t='';
 try{
  const r=await fetch('/action/'+a,{method:'POST',headers:{'Content-Type':'application/json','X-Dashboard-Token':TOKEN},body:'{}'});
  const d=await r.json();
  t=d?.message||'';
  if(r.status===403&&t.includes('토큰'))maybeReload('대시보드 세션이 갱신되었습니다. 페이지를 새로고침합니다...');
 }catch(e){t='요청 실패: '+e;}
 finally{
  if(a!=='estop')busy=false;
  if(el('msg'))el('msg').textContent=t;
  syncSubbar();updateButtons();
 }
}
function updateButtons(){
 const m=S.mission||{},g=S.guard||{},rs=S.restart||{},fin=m.state==='finished',rAct=!!rs.active;
 const go=el('go'),ab=el('abort'),rel=el('release');
 if(go){go.textContent=rAct?'재시작 중...':(fin?'새 주행 시작':'시작');go.disabled=busy||rAct;}
 if(ab){ab.disabled=busy||fin||rAct;}
 if(rel){rel.className=g.estop?'lit':'';rel.disabled=busy;}
}
function updateCam(){
 const cam=el('cam');if(!cam)return;
 const now=Date.now();
 if(camLoading&&now-camLoadAt<2500)return;
 camLoading=true;camLoadAt=now;
 cam.onload=()=>{camLoading=false;};cam.onerror=()=>{camLoading=false;};
 cam.src='/camera.jpg?t='+now;
}
async function tick(){
 let r;
 try{
  r=await fetch('/state.json');
  if(r.ok===false)throw new Error('HTTP '+r.status);
  const sid=r.headers&&r.headers.get?r.headers.get('X-Dashboard-Server-Id'):null;
  if(sid&&SERVER_ID&&sid!==SERVER_ID){maybeReload('대시보드가 새 주행에 맞춰 재연결되었습니다. 새로고침 중...');return;}
  S=await r.json();
  const c=el('conn');if(c){c.innerHTML='<i class="dot"></i>연결됨';cls(c,'ok');}
 }catch(e){
  const c=el('conn');if(c){c.innerHTML='<i class="dot"></i>재연결 중';cls(c,'warn');}
  return;
 }
 const m=S.mission||{},g=S.guard||{},tel=S.telemetry||{},rs=S.restart||{};
 const stMap={waiting:'대기 (waiting)',running:'주행 중 (running)',finished:'종료 (finished)'};
 const st=el('state');
 if(st){
  const label=(stMap[m.state]||m.state||'대기')+(m.reason?' · '+m.reason:'');
  st.innerHTML='<i class="dot"></i>'+esc(label);
  cls(st,m.state==='running'?'ok':(m.state==='finished'?'warn':'muted'));
 }
 const rn=el('run_name');if(rn){rn.textContent=S.run_name||'-';cls(rn,S.run_name?'info':'muted');}
 const tp=el('tier_pill');
 if(tp){
  const tier=tel.tier;
  tp.textContent=tier===2?'T2 근거리':(tier===1?'T1 광역':'T-');
  cls(tp,tier===2?'warn':(tier===1?'info':'muted'));
 }
 if(el('clock'))el('clock').textContent=Math.round(m.elapsed_sec||0)+' / '+Math.round(m.time_limit_sec||600)+' s';
 const tg=m.targets||[],conf=tg.filter(t=>t.confirmed);
 const f=el('found');
 if(f){f.textContent='찾은 마커 '+conf.length+(conf.length?' (ID '+conf.map(t=>t.id).join(', ')+')':'');cls(f,conf.length?'ok':'muted');}
 if(el('markers')){
  el('markers').innerHTML=tg.length
   ?'<thead><tr><th>ID</th><th>X (m)</th><th>Y (m)</th><th>상태</th><th>관측/품질</th><th>최근접</th></tr></thead><tbody>'+
    tg.map(t=>row('',[
     '<b>'+esc(t.id)+'</b>',t.x.toFixed(2),t.y.toFixed(2),
     t.confirmed?'<span style="color:#4ade80">● 확정</span>':'<span style="color:#fbbf24">● 관측 중</span>',
     t.observations+'/'+t.quality_observations,
     '<span style="color:'+(t.closest_m<=2.0?'#4ade80':'#fbbf24')+'">'+t.closest_m.toFixed(2)+' m</span>'
    ])).join('')+'</tbody>'
   :'<tbody>'+row('',['아직 관측된 마커 없음'])+'</tbody>';
 }
 const args=S.settings||{},total=Number(args.targets)||3,sec=m.elapsed_sec||0;
 if(el('eta'))el('eta').textContent=conf.length?`완료 예상: ${Math.round(sec*Math.max(total,conf.length)/conf.length)}초 (발견 속도 기준)`:'첫 확정 마커 이후 완료 시간 추정';
 const labels={drive:'주행',scan:'스캔',recovery:'복구',idle:'대기'},colors={drive:'#22c55e',scan:'#e4e4e7',recovery:'#f59e0b',idle:'#3f3f46'};
 const parts=Object.entries(S.budget||{});
 if(el('bar'))el('bar').innerHTML=parts.map(([k,v])=>`<i title="${labels[k]||k}" style="width:${100*v/Math.max(1,sec)}%;background:${colors[k]||'#3f3f46'}"></i>`).join('');
 if(el('budget'))el('budget').textContent=parts.map(([k,v])=>`${labels[k]||k} ${Math.round(v)}초`).join(' · ')||'이벤트 수신 대기';
 if(el('speed'))el('speed').innerHTML=[['명령',g.command],['실측',S.measured],['상한',[args.speed,args.max_w]]].map(([k,p])=>row('',['<span style="color:var(--muted)">'+k+'</span>',fix(p?.[0])+' m/s',fix(p?.[1])+' rad/s'])).join('');
 const ep=S.explore,goal=ep?.goal||S.goal,ca=S.candidates?.candidates;
 if(el('explore'))el('explore').textContent='목표: '+(goal?.kind==='marker_pending'?`ID ${goal.id} 우선 · 이전 경로 취소 중`:goal?.kind==='marker_observe'?`ID ${goal.id} 정지 관측 중`:goal?`${goal.kind} (${fix(goal.x)}, ${fix(goal.y)})`:'없음')+'  |  계획: '+(ep?`${ep.waypoints?.length||0}점 / `+(ep.scan_skipped?'스캔 생략':(ep.scan_sectors||[]).map(p=>p.join('~')+'°').join(', ')||'섹터 없음'):'데이터 없음');
 if(el('cand'))el('cand').textContent='후보: '+(ca?(ca.map(c=>`ID ${c.id??'?'} · ${fix(c.score)} · ${fix(c.range)}m`).join(' / ')||'0개'):'데이터 없음');
 const blocked=esc(g.blocked||'');
 if(el('guard')){
  el('guard').innerHTML=
   row('',['<span style="color:var(--muted)">전달</span>',!g.utc?'수신 없음':((Date.now()/1000-g.utc)>4?'갱신 지연':g.estop?'<span class="tag bad">비상정지</span>':(blocked?'<span class="tag warn">차단: '+blocked+'</span>':(g.active?'<span style="color:#4ade80">● 통과</span>':'대기')))])+
   row('',['<span style="color:var(--muted)">바퀴</span>',g.wheels==null?'—':g.wheels?'활성':'비활성'])+
   row('',['<span style="color:var(--muted)">전방 여유</span>',g.front==null?'-':g.front+' m'])+
   row('',['<span style="color:var(--muted)">전방위</span>',g.radial==null?'-':g.radial+' m'])+
   row('',['<span style="color:var(--muted)">배터리</span>',g.battery==null?'-':`<span style="color:${g.battery<0.25?'#f87171':'#4ade80'}">${Math.round(g.battery*100)} %</span>`])+
   row('',['<span style="color:var(--muted)">도크</span>',g.docked==null?'-':(g.docked?'도크 위':'해제')])+
   (S.prior_room&&S.prior_room.scope?row('',['<span style="color:var(--muted)">개발 모드</span>',S.prior_room.locked?'<span style="color:#fbbf24">거울·유리 벽 적용</span>':'지도 정합 대기']):'');
 }
 if(el('sensors')){
  el('sensors').innerHTML=Object.entries(S.sensors||{}).map(([k,v])=>{
   const age=v.age_ms==null?'-':Math.round(v.age_ms)+' ms';
   const stale=v.age_ms!=null&&v.age_ms>1500;
   const rate=v.rate==null?'<span style="color:var(--muted)">수신 없음</span>':`<span style="color:${stale?'#fbbf24':'#4ade80'}">${v.rate.toFixed(1)} Hz</span>`;
   return row('',['<span style="color:var(--dim)">'+esc(k)+'</span>',rate,age]);
  }).join('');
 }
 const p=S.perception||{};
 const pLabels={paired:'RGB-D 쌍',candidates:'검출 후보',observations:'유효 관측',tf_failed:'TF 실패',unmatched_dropped:'미매칭 드롭',detector:'검출기'};
 const pKeys=['paired','candidates','observations','tf_failed','unmatched_dropped','detector'].filter(k=>p[k]!==undefined&&p[k]!==null);
 if(el('perc')){
  el('perc').innerHTML=pKeys.length
   ?pKeys.map(k=>row('',['<span style="color:var(--dim)">'+esc(pLabels[k]||k)+'</span>',esc(p[k])])).join('')
   :row('',['인식 통계 수신 대기']);
 }
 const cb=el('cam_badge');
 if(cb){
  if(S.aruco_active){cb.innerHTML='<i class="dot"></i>ArUco 검출';cls(cb,'ok');}
  else if(p.rgb_width&&p.rgb_height){cb.textContent=p.rgb_width+'×'+p.rgb_height;cls(cb,'info');}
  else{cb.textContent='수신 대기';cls(cb,'muted');}
 }
 if(el('sota')){
  const spec=[];
  if(args.research_profile)spec.push(['프로필',esc(args.research_profile)]);
  const strat=[];
  if(args.tsp_exploration)strat.push('TSP '+(args.tsp_frontier_only?'프런티어':'통합'));
  if(args.irls_marker_fusion)strat.push('Cauchy-IRLS');
  if(args.inflation_radius!=null)strat.push('팽창 '+esc(args.inflation_radius)+'m');
  if(args.nav2_stack&&args.nav2_stack!=='default')strat.push(esc(args.nav2_stack));
  if(strat.length)spec.push(['구동/융합',strat.join(' · ')]);
  const tierTxt=tel.tier===2?`T2 (t2:${tel.candidates_t2??'-'}${tel.tier_reason?' · '+esc(tel.tier_reason):''})`:(tel.tier===1?`T1 (t1:${tel.candidates_t1??'-'})`:'대기');
  const tspTxt=tel.tsp_plans?`${tel.tsp_plans}회 · -${Number(tel.tsp_saved_s||0).toFixed(1)}s`+(tel.tsp_last_solve_ms!=null?` (${tel.tsp_last_solve_ms}ms)`:''):'대기';
  spec.push(['단계',tierTxt],['TSP',tspTxt],['스캔·복구·범퍼·재배치',`${args.scan_dwell!=null?esc(args.scan_dwell)+'s':'—'} / ${tel.recoveries||0} / ${tel.bumps||0} / ${tel.scan_repositions||0}`]);
  el('sota').innerHTML=spec.map(([k,v])=>`<div class="sota-row"><span class="sota-k">${k}</span><span class="sota-v">${v}</span></div>`).join('');
 }
 if(el('events')){
  const evs=S.recent_events||[];
  el('events').innerHTML=evs.length
   ?evs.map(e=>`<div class="ev-item"><span class="ev-t">${Number(e.t||0).toFixed(1)}s</span><span class="ev-msg">${esc(e.text||e.event||'')}</span></div>`).join('')
   :'<div class="ev-item"><span class="ev-t">—</span><span class="ev-msg" style="color:var(--muted)">주요 이벤트 대기 중</span></div>';
 }
 const rb=el('restart_box');
 if(rb){
  const show=!!(rs.active||rs.stage);
  if(rb.style)rb.style.display=show?'block':'none';
  if(show){
   const isErr=(rs.stage||'').includes('실패');
   rb.className='banner'+(isErr?' err':'');
   rb.innerHTML=`<b>재시작 상태: ${esc(rs.stage||'진행 중')}</b>`+(rs.log?` <span style="opacity:.75">(${esc(rs.log)})</span>`:'')+((rs.tail&&rs.tail.length)?'<pre>'+esc(rs.tail.join('\n'))+'</pre>':'');
  }
 }
 syncSubbar();
 if(el('map_res')){
  const rVal=S.map?.resolution;
  el('map_res').textContent=S.map?`${S.map.width}×${S.map.height} @ ${Number(rVal||0).toFixed(2)} m/px`:'-';
 }
 const nextMap=S.map;
 if(nextMap?.image_png&&!mapLoading&&nextMap.version!==mapMeta?.version){
  const image=new Image();
  mapLoading=true;
  image.onload=()=>{mapImg=image;mapMeta=nextMap;mapLoading=false;draw();};
  image.onerror=()=>{mapLoading=false;};
  image.src='data:image/png;base64,'+nextMap.image_png;
 }
 updateButtons();draw();updateCam();
}
function draw(){
 const c=el('map');if(!c)return;
 const x=c.getContext('2d');if(!mapImg||!mapMeta)return;
 const sc=Math.max(1,Math.floor(560/Math.max(mapImg.width,mapImg.height)));c.width=mapImg.width*sc;c.height=mapImg.height*sc;
 x.imageSmoothingEnabled=false;x.drawImage(mapImg,0,0,c.width,c.height);
 const M=mapMeta,P=(px,py)=>[(px-M.origin[0])/M.resolution*sc,c.height-(py-M.origin[1])/M.resolution*sc];
 const on=(id)=>el(id)?.checked!==false;
 const line=(pts,color,close=false,w=2)=>{if(!pts?.length)return;x.strokeStyle=color;x.lineWidth=w;x.beginPath();pts.forEach((p,i)=>i?x.lineTo(...P(...p)):x.moveTo(...P(...p)));if(close)x.closePath();x.stroke()};
 for(const [key,L] of Object.entries(S.costs||{})){
  if(!on(key))continue;
  const raw=atob(L.data),d=L.resolution*sc/M.resolution;x.save();x.translate(...P(...L.origin));x.rotate(-L.yaw);
  for(let i=0;i<raw.length;i++){const v=raw.charCodeAt(i);if(!v)continue;x.fillStyle=`rgba(235,${Math.round(180-150*v/100)},30,${.17+.50*v/100})`;x.fillRect(i%L.width*d,-(1+Math.floor(i/L.width))*d,d,d)}
  x.restore();
 }
 const layers=S.layers||{},ep=S.explore||{};
 if(on('show_plan')){line(S.trail,'#3b82f6',false,2);}
 line(layers.footprint,'#ef4444',true,1.5);
 if(on('show_explore')){line(ep.waypoints,'#a78bfa',false,1.5);}
 if(on('show_scan')){x.fillStyle='#60a5fa';for(const p of layers.scan||[])x.fillRect(...P(...p),2,2);}
 if(on('show_explore')){
  x.fillStyle='#f472b6';for(const p of layers.virtual||[])x.fillRect(...P(...p),2.5,2.5);
  for(const ca of S.candidates?.candidates||[]){x.strokeStyle='#e879f9';x.lineWidth=1.5;x.beginPath();x.arc(...P(ca.x,ca.y),6,0,7);x.stroke();}
  const goal=ep.goal||S.goal;
  if(goal&&Number.isFinite(goal.x)){const [u,v]=P(goal.x,goal.y);x.save();x.translate(u,v);x.rotate(.785);x.strokeStyle='#8b5cf6';x.lineWidth=2;x.strokeRect(-5,-5,10,10);x.restore();}
  ((S.prior_room&&S.prior_room.boundary)||[]).forEach(ring=>{x.strokeStyle='#16a34a';x.lineWidth=2;x.beginPath();ring.forEach((p,i)=>{const q=P(p[0],p[1]);i?x.lineTo(q[0],q[1]):x.moveTo(q[0],q[1])});x.closePath();x.stroke();});
  ((S.prior_room&&S.prior_room.walls)||[]).forEach(p=>{const q=P(p[0],p[1]);x.fillStyle='#dc2626';x.fillRect(q[0]-1.5,q[1]-1.5,3,3);});
  (S.blocked&&S.blocked.zones||[]).forEach(z=>{const q=P(z.x,z.y),r=(z.radius_m||S.blocked.radius_m)/M.resolution*sc;x.fillStyle='rgba(239,68,68,0.16)';x.strokeStyle='#ef4444';x.lineWidth=1.5;x.beginPath();x.arc(q[0],q[1],r,0,7);x.fill();x.stroke();});
 }
 const o=P(0,0);x.strokeStyle='#94a3b8';x.lineWidth=1.5;x.beginPath();x.arc(o[0],o[1],5,0,7);x.stroke();
 if(on('show_plan')&&!['marker_pending','marker_observe'].includes(ep.goal?.kind)&&S.plan?.length>1){x.strokeStyle='#22d3ee';x.lineWidth=2.5;x.beginPath();S.plan.forEach((p,i)=>{const q=P(p[0],p[1]);i?x.lineTo(q[0],q[1]):x.moveTo(q[0],q[1])});x.stroke();}
 (S.mission&&S.mission.targets||[]).forEach(t=>{
  const q=P(t.x,t.y),lbl='ID '+t.id,bw=lbl.length*7.2+10;
  x.fillStyle='#ffffff';x.beginPath();x.arc(q[0],q[1],8,0,7);x.fill();
  x.fillStyle=t.confirmed?'#22c55e':'#eab308';x.beginPath();x.arc(q[0],q[1],6.2,0,7);x.fill();
  x.fillStyle='rgba(9,9,11,0.92)';x.fillRect(q[0]+8,q[1]-18,bw,16);
  x.strokeStyle=t.confirmed?'#22c55e':'#eab308';x.lineWidth=1;x.strokeRect(q[0]+8,q[1]-18,bw,16);
  x.fillStyle='#fafafa';x.font='bold 11px monospace';x.fillText(lbl,q[0]+13,q[1]-6);
 });
 if(S.robot){
  const q=P(S.robot[0],S.robot[1]),a=S.robot[2];
  x.fillStyle='#ffffff';x.beginPath();x.arc(q[0],q[1],7,0,7);x.fill();
  x.fillStyle='#ef4444';x.beginPath();x.arc(q[0],q[1],5.5,0,7);x.fill();
  x.strokeStyle='#ef4444';x.lineWidth=3;x.beginPath();x.moveTo(q[0],q[1]);x.lineTo(q[0]+15*Math.cos(a),q[1]-15*Math.sin(a));x.stroke();
 }
}
for(const id of ['global','local','show_scan','show_plan','show_explore'])el(id).addEventListener('change',draw);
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
    return f"TB4_KEEP_DASH=1 bash {field} stop; TB4_NO_BROWSER=1 bash {field} {mode} && bash {field} go"


def _format_event(name, e):
    """Return a concise Korean summary for operator-facing key mission events."""
    kinds = {
        "explore": "프런티어",
        "coverage": "커버리지",
        "approach": "마커 접근",
        "structure_view": "구조물 관측",
        "reacquire": "마커 재추적",
    }
    try:
        if name == "started":
            return "임무 주행 시작"
        if name == "navigate":
            kind = kinds.get(e.get("kind"), e.get("kind", "목표"))
            return f"{kind} 이동 ({float(e.get('x', 0.0)):.1f}, {float(e.get('y', 0.0)):.1f})"
        if name == "scan":
            deg = math.degrees(abs(float(e.get("angle_rad", 0.0))))
            return f"주변 스캔 ({deg:.0f}°)"
        if name == "tsp_plan":
            return f"TSP ({e.get('phase', '')}, {int(e.get('k', 0))}점, -{float(e.get('saved_s', 0.0)):.1f}초)"
        if name == "tiered_switch":
            return f"2단계 근거리 전환 ({e.get('reason', '')})"
        if name == "target_confirmed":
            return f"마커 ID {e.get('id', '?')} 확정 ({float(e.get('closest', 0.0)):.2f} m)"
        if name in ("marker_pull", "marker_priority_cancel"):
            return f"마커 후보 ID {e.get('id', '?')} 우선 접근"
        if name == "track_reseeded":
            return f"마커 ID {e.get('id', '?')} 위치 재보정 ({float(e.get('moved_m', 0.0)):.2f} m)"
        if name == "recovery_start":
            return f"정체 복구 시작 ({e.get('why', '')})"
        if name == "recovery_end":
            return f"복구 종료 ({e.get('outcome', '')}, {float(e.get('moved_m', 0.0)):.2f} m)"
        if name == "bump":
            return "범퍼 접촉 감지"
        if name == "scan_reposition":
            return "스캔 여유 위치 재배치"
        if name == "robot_offline":
            return "로봇 /odom 수신 끊김"
        if name == "finished":
            return f"임무 종료 ({e.get('reason', '')})"
    except (TypeError, ValueError):
        return name
    return None


def read_events_summary(path, elapsed):
    """Parse events.jsonl once into SOTA telemetry, recent event feed, budget breakdown, and goal."""
    telemetry = dict(
        tier=None,
        tier_reason=None,
        candidates_t1=None,
        candidates_t2=None,
        tsp_plans=0,
        tsp_saved_s=0.0,
        tsp_last_k=None,
        tsp_last_solve_ms=None,
        tsp_last_saved_s=None,
        recoveries=0,
        bumps=0,
        scan_repositions=0,
        track_reseeds=0,
    )
    recent = deque(maxlen=12)
    totals = dict(drive=0.0, scan=0.0, recovery=0.0, idle=0.0)
    start = goal = None
    mode, last = "idle", 0.0
    try:
        with path.open() as stream:
            for line in stream:
                try:
                    e = json.loads(line)
                    name, stamp = e["event"], float(e["time"])
                except (ValueError, KeyError, TypeError):
                    continue  # includes an unfinished JSONL tail
                if name == "started":
                    start = stamp
                if start is None:
                    continue
                t = max(last, min(elapsed, stamp - start))
                totals[mode] += t - last
                last = t
                if name == "navigate":
                    mode, goal = "drive", e
                elif name in ("scan", "recovery_start"):
                    mode, goal = ("scan" if name == "scan" else "recovery"), None
                elif name in ("action_result", "recovery_end", "finished"):
                    if mode != "recovery" or name != "action_result":
                        mode, goal = "idle", None
                if name == "tiered_stats":
                    if e.get("tier") is not None:
                        telemetry["tier"] = e.get("tier")
                    if e.get("candidates_t1") is not None:
                        telemetry["candidates_t1"] = e.get("candidates_t1")
                    if e.get("candidates_t2") is not None:
                        telemetry["candidates_t2"] = e.get("candidates_t2")
                elif name == "tiered_switch":
                    telemetry["tier"] = e.get("tier", telemetry["tier"])
                    telemetry["tier_reason"] = e.get("reason")
                elif name == "tsp_plan":
                    telemetry["tsp_plans"] += 1
                    try:
                        saved = float(e.get("saved_s") or 0.0)
                    except (TypeError, ValueError):
                        saved = 0.0
                    telemetry["tsp_saved_s"] = round(telemetry["tsp_saved_s"] + saved, 2)
                    telemetry["tsp_last_k"] = e.get("k")
                    telemetry["tsp_last_solve_ms"] = e.get("solve_ms")
                    telemetry["tsp_last_saved_s"] = e.get("saved_s")
                elif name == "recovery_start":
                    telemetry["recoveries"] += 1
                elif name == "bump":
                    telemetry["bumps"] += 1
                elif name == "scan_reposition":
                    telemetry["scan_repositions"] += 1
                elif name == "track_reseeded":
                    telemetry["track_reseeds"] += 1
                text = _format_event(name, e)
                if text is not None:
                    recent.append(dict(t=round(max(0.0, stamp - start), 1), event=name, text=text))
        totals[mode] += max(0.0, elapsed - last)
    except OSError:
        return telemetry, [], None, None
    return telemetry, list(reversed(recent)), (totals if start is not None else None), goal


def read_budget(path, elapsed):
    _, _, budget, goal = read_events_summary(path, elapsed)
    return budget, goal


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
        for key in ("global", "local"):
            self.create_subscription(OccupancyGrid, f"/{key}_costmap/costmap",
                                     lambda m, k=key: self.on_cost(k, m), latch)
        self.create_subscription(PolygonStamped, "/local_costmap/published_footprint", self.on_polygon, qos_profile_sensor_data)
        self.create_subscription(PointCloud2, "/demo/virtual_obstacles", self.on_cloud, qos_profile_sensor_data)
        for key, topic in [("explore", "explore_plan"), ("candidates", "marker_candidates")]:
            self.create_subscription(String, "/demo/" + topic, lambda m, k=key: self.on_json(k, m), qos_profile_sensor_data)
        cam_type = CompressedImage if camera_topic.endswith("/compressed") else Image
        self.create_subscription(cam_type, camera_topic, self.on_camera, qos_profile_sensor_data)
        self.create_subscription(Image, "/aruco/debug_image", self.on_debug, 2)
        self.estop = self.create_publisher(Bool, "/demo/estop", latch)
        self.start = self.create_client(Trigger, "/mission/start")
        self.abort = self.create_client(Trigger, "/mission/abort")
        self.spawn = self._spawn_restart
        self.unit_active = self._unit_active
        self.restart_log_path = None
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
            subprocess.run(
                ["systemctl", "--user", "reset-failed", "tb4-field-restart"],
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                env=env,
            )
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

    def _stack_running(self):
        pid_file = FilePath(self.run_link).parent / "current.pid"
        try:
            pid = int(pid_file.read_text().strip())
        except (OSError, ValueError):
            return False
        if pid <= 0:
            return False
        try:
            os.kill(pid, 0)
            return True
        except PermissionError:
            return True
        except OSError:
            return False

    def _mission_file_finished(self):
        return read_object(FilePath(self.run_link) / "mission.json").get("state") == "finished"

    def _restart_status(self):
        active = self.unit_active("tb4-field-restart")
        runs_dir = FilePath(self.run_link).parent
        log_path = self.restart_log_path
        if log_path is None:
            try:
                tmp_root = FilePath(tempfile.gettempdir()).resolve()
                if runs_dir.is_dir() and runs_dir.resolve() != tmp_root:
                    candidates = sorted(
                        runs_dir.glob("restart_*.log"),
                        key=lambda p: p.stat().st_mtime,
                        reverse=True,
                    )
                    if candidates and (time.time() - candidates[0].stat().st_mtime) <= 600.0:
                        log_path = candidates[0]
            except OSError:
                log_path = None
        tail = []
        if log_path is not None:
            try:
                lines = [ln.strip() for ln in log_path.read_text(errors="replace").splitlines() if ln.strip()]
                tail = lines[-6:]
            except OSError:
                tail = []
        joined = "\n".join(tail)
        stage = ""
        if "Not ready after" in joined or "requires " in joined or "failed" in joined.lower() or "오류" in joined:
            stage = "재시작 실패 — 로그 확인"
        elif "READY." in joined or "Start requested" in joined:
            stage = "출발 신호 전송 중"
        elif "Waiting for SLAM map and Nav2" in joined:
            stage = "SLAM · Nav2 준비 대기 중"
        elif "Resetting odom origin" in joined:
            stage = "원점 리셋 중 (정지 유지)"
        elif active:
            stage = "이전 스택 정리 및 재시작 준비 중"
        return dict(
            active=active,
            stage=stage,
            tail=tail,
            log=log_path.name if log_path is not None else None,
        )

    def set(self, key, value):
        with self.lock:
            setattr(self, key, value)

    def sample(self, key, msg):
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        with self.lock:
            self.samples[key].append((time.monotonic(), self.get_clock().now().nanoseconds * 1e-9 - stamp))

    def on_json(self, key, msg):
        try:
            value = json.loads(msg.data)
            if isinstance(value, dict):
                self.set(key, value)
        except ValueError as exc:
            self.get_logger().warning(f"Invalid {key}: {exc}", throttle_duration_sec=10)

    def pose_in_map(self, frame):
        if frame == "map":
            return 0., 0., 0.
        try:
            tr = self.tf.lookup_transform("map", frame, Time()).transform
        except Exception:
            return None
        q = tr.rotation
        return tr.translation.x, tr.translation.y, math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))

    def project(self, frame, points):
        pose = self.pose_in_map(frame)
        if pose is None:
            return []
        x, y, a = pose
        c, s = math.cos(a), math.sin(a)
        return [[x + c * i - s * j, y + s * i + c * j] for i, j in points if math.isfinite(i) and math.isfinite(j)]

    def on_cost(self, key, msg):
        if time.monotonic() - self.last_layer.get(key, -math.inf) < 1:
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
        step = max(1, math.ceil(max(data.shape) / 320))
        pad = np.pad(data, ((0, -info.height % step), (0, -info.width % step)), constant_values=-1)
        grid = pad.reshape(pad.shape[0] // step, step, -1, step).max(axis=(1, 3)).clip(0, 100).astype("uint8")
        ox, oy = self.project(msg.header.frame_id, [(origin.position.x, origin.position.y)])[0]
        q = origin.orientation
        yaw = pose[2] + math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        layer = dict(origin=[ox, oy], yaw=yaw, resolution=step * info.resolution, width=grid.shape[1],
                     data=base64.b64encode(grid).decode())
        with self.lock:
            self.costs[key] = layer

    def points(self, key, frame, pts):
        projected = self.project(frame, pts)
        with self.lock:
            self.layers[key] = projected

    def on_scan(self, m):
        self.sample("scan", m)
        step = max(1, math.ceil(len(m.ranges) / 240))
        self.points("scan", m.header.frame_id, ((r * math.cos(m.angle_min + i * m.angle_increment),
                                                 r * math.sin(m.angle_min + i * m.angle_increment))
                    for i in range(0, len(m.ranges), step)
                    for r in [m.ranges[i]] if m.range_min <= r <= m.range_max))

    def on_polygon(self, m):
        self.points("footprint", m.header.frame_id, ((p.x, p.y) for p in m.polygon.points))

    def on_cloud(self, m):
        rows = point_cloud2.read_points(m, field_names=["x", "y"], skip_nans=True)
        self.points("virtual", m.header.frame_id, ((float(p["x"]), float(p["y"]))
                                                   for p in rows[::max(1, math.ceil(len(rows) / 1000))]))

    def on_odom(self, m):
        self.sample("odom", m)
        self.set("measured", [m.twist.twist.linear.x, m.twist.twist.angular.z])
        pose = self.pose_in_map("base_link")
        if pose:
            with self.lock:
                if not self.trail or math.dist(self.trail[-1], pose[:2]) >= .08:
                    self.trail.append(pose[:2])

    def on_plan(self, msg):
        pts = [(p.pose.position.x, p.pose.position.y) for p in msg.poses]
        step = max(1, len(pts) // 150)
        self.set("plan", [list(p) for p in pts[::step]])

    def on_map(self, msg):
        if time.monotonic() - self.last_layer.get("map", -math.inf) < 1:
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
            samples = {key: list(rows) for key, rows in self.samples.items()}
        for key, rows in samples.items():
            recent = [r for r in rows if now - r[0] < 3.0]
            rate = (len(recent) - 1) / (recent[-1][0] - recent[0][0]) if len(recent) > 2 and recent[-1][0] > recent[0][0] else None
            sensors[names[key]] = dict(rate=rate, age_ms=(rows[-1][1] + now - rows[-1][0]) * 1000 if rows else None)
        robot = None
        try:
            tr = self.tf.lookup_transform("map", "base_link", Time()).transform
            q = tr.rotation
            robot = [tr.translation.x, tr.translation.y,
                     math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))]
        except Exception:
            pass
        run_path = FilePath(self.run_link)
        try:
            run_name = run_path.resolve().name if run_path.exists() else ""
        except OSError:
            run_name = ""
        perception = read_object(run_path / "perception_metrics.json")
        args = read_object(run_path / "run_args.json")
        with self.lock:
            elapsed = self.mission.get("elapsed_sec", 0)
            aruco_active = bool(self.debug_jpg and (now - self.debug_t) < 1.5)
        telemetry, recent_events, budget, goal = read_events_summary(run_path / "events.jsonl", elapsed)
        restart = self._restart_status()
        with self.lock:
            return dict(
                costs=dict(self.costs),
                layers=dict(self.layers),
                trail=list(self.trail),
                explore=self.explore,
                candidates=self.candidates,
                measured=self.measured,
                settings=args,
                budget=budget,
                goal=goal,
                telemetry=telemetry,
                recent_events=recent_events,
                restart=restart,
                aruco_active=aruco_active,
                run_name=run_name,
                mission=self.mission,
                guard=self.guard,
                plan=self.plan,
                robot=robot,
                sensors=sensors,
                blocked=self.blocked,
                prior_room=self.prior_room,
                perception=perception,
                map=None if self.map_info is None else dict(
                    self.map_info,
                    version=self.map_version,
                    image_png=base64.b64encode(self.map_png).decode("ascii"),
                ),
            )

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
        self.restart_log_path = log_path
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
            if self.unit_active("tb4-field-restart"):
                return "재시작이 이미 진행 중입니다."
            with self.lock:
                finished = self.mission.get("state") == "finished"
            if finished:
                return self._restart_finished()
        client = {"go": self.start, "abort": self.abort}.get(name)
        if client is None:
            return "알 수 없는 동작"
        if not client.service_is_ready():
            if name == "go":
                if self._stack_running():
                    return "시연 스택이 준비 중입니다 (SLAM·Nav2 READY 대기 중). 잠시 후 다시 눌러주세요."
                if (FilePath(self.run_link) / "run_args.json").is_file() and self._mission_file_finished():
                    return self._restart_finished()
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
            if name == "go" and self._mission_file_finished():
                return self._restart_finished()
            prefix = "시작 거부" if name == "go" else "중단 거부"
            return f"{prefix}: {res.message}"
        fallback = {"go": "시작 신호를 보냈습니다.", "abort": "중단 요청: 지도와 마커를 저장합니다."}[name]
        return res.message or fallback


def make_server(node, port, token, extra_hosts=()):
    """Loopback HTTP server. Control POSTs need an allowed Host, a matching Origin (when sent),
    a JSON content type (forces a CORS preflight) and the per-process page token."""
    server_id = secrets.token_hex(8)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def send(self, code, body, ctype):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Dashboard-Server-Id", server_id)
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
                page = (
                    PAGE.replace(TOKEN_SLOT, token if self.host_ok() else "")
                        .replace(SERVER_SLOT, server_id)
                )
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
    ap.add_argument("--run-link", default=f"{os.path.expanduser('~')}/tb4_demo/runs/current")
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
