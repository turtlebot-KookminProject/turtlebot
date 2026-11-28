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
RAW_CAMERA_MIN_INTERVAL_S = 1.0 / 15.0
DEBUG_CAMERA_MIN_INTERVAL_S = 1.0 / 15.0
DEBUG_HOLD_S = 1.5
UNIT_STATUS_CACHE_S = 2.0
MJPEG_BOUNDARY = b"frame"

PAGE = r"""<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>TB4·OPS // Mission Console</title>
<style>
:root{--bg:#050505;--card:#111111;--card2:#161616;--line:#242424;--line2:#383838;--txt:#f5f5f5;--dim:#cccccc;--muted:#999999;--ok:#22c55e;--warn:#f59e0b;--bad:#ef4444;--mono:ui-monospace,"SF Mono","JetBrains Mono",Menlo,"D2Coding","Noto Sans Mono CJK KR","Noto Sans KR",Consolas,monospace}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--txt);font-family:var(--mono);font-size:13.5px;line-height:1.5}
header{display:flex;align-items:center;gap:12px;min-height:56px;padding:10px 20px;border-bottom:1px solid var(--line);flex-wrap:wrap}
.logo{font-size:18px;font-weight:700;letter-spacing:.18em;color:#fff;margin-right:4px}
.actions{margin-left:auto;display:flex;gap:6px;flex-wrap:wrap}
.tag{display:inline-flex;align-items:center;gap:6px;min-height:26px;height:auto;padding:3px 10px;background:var(--card2);border:1px solid var(--line2);border-radius:2px;font-size:12.5px;font-weight:500;color:var(--dim);white-space:nowrap}
.tag::before{content:"";width:6px;height:6px;flex-shrink:0;background:currentColor;display:inline-block}
.tag.ok{color:#dcfce7;border-color:#166534;background:#091f12}.tag.ok::before{background:var(--ok)}
.tag.warn{color:#fef3c7;border-color:#92400e;background:#241806}.tag.warn::before{background:var(--warn)}
.tag.bad{color:#fee2e2;border-color:#991b1b;background:#280c0c}.tag.bad::before{background:var(--bad)}
.tag.info{color:#f5f5f5;border-color:#525252;background:#1c1c1c}.tag.info::before{background:#f5f5f5}
.tag.muted{color:var(--muted)}
button{height:34px;padding:0 14px;border-radius:3px;font-family:var(--mono);font-size:13px;font-weight:600;background:#161616;border:1px solid #2e2e2e;color:#e5e5e5;cursor:pointer;transition:background .12s,border-color .12s}
button:hover:not(:disabled){background:#202020;border-color:#4a4a4a}
button:disabled{opacity:.35;cursor:not-allowed}
#go{background:#f5f5f5;color:#0a0a0a;border-color:#f5f5f5;font-weight:600}
#go:hover:not(:disabled){background:#ffffff}
#go:disabled{background:#1c1c1c;color:#737373;border-color:#2a2a2a;opacity:1}
#release.lit{background:var(--warn);color:#0a0a0a;border-color:var(--warn);font-weight:700}
#estop{background:#7f1d1d;border-color:var(--bad);color:#fff;font-weight:700}
#estop:hover{background:#991b1b}
#subbar{margin:10px 20px 0;display:none;flex-direction:column;gap:6px}
#msg{font-size:12.5px;color:var(--warn)}
.banner{background:var(--card);border:1px solid var(--line);border-left:2px solid #ededed;border-radius:2px;padding:10px 12px;font-size:12.5px;color:var(--txt)}
.banner.err{border-left-color:var(--bad);color:#fecaca}
.banner pre{margin:6px 0 0;color:var(--dim);white-space:pre-wrap;max-height:90px;overflow:auto;font-family:var(--mono)}
main{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:10px;padding:12px 20px 20px}
.stack{display:grid;gap:10px;align-content:start}
.pair{display:grid;grid-template-columns:1fr 1fr;gap:10px}
.row4{grid-column:1/-1;display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:10px}
.card{background:var(--card);border:1px solid var(--line);border-radius:4px;padding:18px 20px;min-width:0;display:flex;flex-direction:column}
.card.view{padding:0;overflow:hidden}
.ch{display:flex;justify-content:space-between;align-items:center;gap:8px;margin-bottom:14px}
.ct{font-size:16px;font-weight:600;color:#fff;letter-spacing:-.01em;margin:0}
.lbl{font-size:12.5px;color:var(--muted)}
.kv{font-size:22px;font-weight:600;color:#fff;font-variant-numeric:tabular-nums}.kv small{font-size:12.5px;color:var(--dim);font-weight:400;margin-left:3px}
.dm{display:inline-block;vertical-align:baseline;color:var(--txt)}
.sr{position:absolute;width:1px;height:1px;overflow:hidden;clip:rect(0 0 0 0);white-space:nowrap}
.stage{position:relative;height:480px;background:#0a0a0a;display:flex;align-items:center;justify-content:center;overflow:hidden}
canvas#map{max-width:100%;max-height:100%;display:block}
.ov-tl{position:absolute;top:14px;left:14px;display:flex;flex-direction:column;gap:6px;z-index:2}
.chip{position:relative;display:flex;align-items:center;justify-content:center;min-width:50px;height:28px;padding:0 9px;background:rgba(12,12,12,.92);border:1px solid var(--line2);border-radius:2px;font-size:12px;color:var(--muted);cursor:pointer;user-select:none}
.chip input{position:absolute;opacity:0;pointer-events:none}
.chip input:checked+span{color:#fff;font-weight:600}
.chip:has(input:checked){border-color:#737373;background:rgba(28,28,28,.95)}
.ov-tr{position:absolute;top:14px;right:16px;text-align:right;font-size:12px;color:var(--dim);line-height:1.65;z-index:2;background:rgba(8,8,8,.88);border:1px solid var(--line);padding:6px 10px;border-radius:2px}
.ov-bl{position:absolute;left:14px;bottom:12px;right:14px;font-size:12px;color:var(--dim);z-index:2;background:rgba(8,8,8,.90);border:1px solid var(--line);padding:8px 10px;border-radius:2px;display:flex;flex-direction:column;gap:5px}
.legend{display:flex;flex-wrap:wrap;gap:4px 12px}
.lg{display:inline-flex;align-items:center;gap:4px}.sw{width:8px;height:8px;display:inline-block;border-radius:1px}.sw.dot{border-radius:50%}.sw.box{border:1px solid #ededed;background:transparent}.sw.ring{border:1px solid var(--bad);border-radius:50%;background:transparent}
#explore{color:#e5e5e5;font-size:12px;line-height:1.45;white-space:normal;word-break:keep-all}
.seg{display:flex;gap:2px;height:30px;margin:10px 0 6px}
.seg i{flex:1;background:#2a2a2a}
.seg i.on{background:#f0f0f0}
.bar{display:flex;height:4px;background:var(--line);margin-top:10px}
.bar i{display:block}
.candbar{font-size:12px;color:var(--dim);background:var(--card2);border:1px solid var(--line2);border-radius:2px;padding:5px 9px;margin-bottom:10px;line-height:1.45;word-break:keep-all}
.mrow{display:flex;align-items:center;gap:12px;padding:10px 0;border-bottom:1px solid var(--line)}
.mrow:last-child{border-bottom:0}
.mg{width:38px;height:38px;display:flex;align-items:center;justify-content:center;border:1px solid #484848;border-radius:2px;font-size:13.5px;font-weight:600;color:var(--txt);flex-shrink:0}
.mg.on{background:var(--ok);color:#050505;border-color:var(--ok);font-weight:700}
.mn{font-size:14px;font-weight:600;color:#fff}.ms{font-size:12.5px;color:var(--muted)}.mv{margin-left:auto;text-align:right;font-variant-numeric:tabular-nums}
.frame{position:relative;padding:10px;margin-top:10px;background:#0a0a0a}
.frame.aruco{outline:1px solid rgba(34,197,94,.6)}
.cn{position:absolute;width:10px;height:10px;border-color:#5a5a5a;border-style:solid;border-width:0}
.frame.aruco .cn{border-color:var(--ok)}
.cn.tl{top:0;left:0;border-top-width:1px;border-left-width:1px}
.cn.tr{top:0;right:0;border-top-width:1px;border-right-width:1px}
.cn.bl{bottom:0;left:0;border-bottom-width:1px;border-left-width:1px}
.cn.br{bottom:0;right:0;border-bottom-width:1px;border-right-width:1px}
img#cam{width:100%;max-height:220px;object-fit:contain;display:block}
.subsec{font-size:11.5px;color:var(--muted);letter-spacing:.04em;margin:12px 0 4px;padding-top:8px;border-top:1px solid var(--line)}
table{width:100%;border-collapse:collapse;font-size:13px;font-variant-numeric:tabular-nums}
td{padding:7px 4px;border-bottom:1px solid var(--line);overflow-wrap:anywhere}
tr:last-child td{border-bottom:0}
td:first-child{color:var(--muted);padding-left:0}
td:not(:first-child){text-align:right;color:var(--txt)}
td:last-child{padding-right:0}
.ev{display:flex;gap:10px;padding:7px 0;border-bottom:1px solid var(--line);font-size:12.5px;line-height:1.45}
.ev:last-child{border-bottom:0}
.ev b{color:var(--muted);font-weight:400;min-width:54px;text-align:right;font-variant-numeric:tabular-nums;flex-shrink:0}
.ev span{min-width:0;overflow-wrap:anywhere}
#events{max-height:260px;overflow-y:auto}
@media(max-width:1360px){.row4{grid-template-columns:1fr 1fr}}
@media(max-width:1100px){main{grid-template-columns:1fr}}
@media(max-width:640px){.pair,.row4{grid-template-columns:1fr}.actions{margin-left:0}}
</style></head><body>
<header>
 <div class="logo">TB4·OPS</div>
 <span id="conn" class="tag ok">연결 대기</span>
 <span id="state" class="tag muted">-</span>
 <div class="actions">
  <button id="go" onclick="act('go')">시작</button>
  <button id="abort" onclick="act('abort')">중단·저장</button>
  <button id="release" onclick="act('release')">정지 해제</button>
  <button id="estop" onclick="act('estop')">비상정지</button>
 </div>
</header>
<div id="subbar" style="display:none"><span id="msg"></span><div id="restart_box" class="banner" style="display:none"></div></div>
<main>
 <div class="stack">
  <section class="card view"><div class="stage">
   <canvas id="map"></canvas>
   <div class="ov-tl">
    <label class="chip" title="전역 비용지도"><input type="checkbox" id="global" checked onchange="draw()"><span>전역</span></label>
    <label class="chip" title="지역 비용지도"><input type="checkbox" id="local" checked onchange="draw()"><span>지역</span></label>
    <label class="chip" title="LiDAR"><input type="checkbox" id="show_scan" checked onchange="draw()"><span>LiDAR</span></label>
    <label class="chip" title="경로·궤적"><input type="checkbox" id="show_plan" checked onchange="draw()"><span>경로</span></label>
    <label class="chip" title="탐색점·가상벽·금지구역"><input type="checkbox" id="show_explore" checked onchange="draw()"><span>탐색</span></label>
   </div>
   <div class="ov-tr">Run ID: <span id="run_name">-</span><br><span id="map_res">-</span><br><span id="ov_batt">배터리 —</span></div>
   <div class="ov-bl">
    <div class="legend">
     <span class="lg"><i class="sw" style="background:#ffffff;height:2px"></i>경로</span>
     <span class="lg"><i class="sw" style="background:#8a8a8a;height:2px"></i>궤적</span>
     <span class="lg"><i class="sw dot" style="background:#d4d4d4"></i>LiDAR</span>
     <span class="lg"><i class="sw" style="background:#8a8a8a"></i>가상벽</span>
     <span class="lg"><i class="sw" style="background:#ededed;transform:rotate(45deg);width:6px;height:6px"></i>목표</span>
     <span class="lg"><i class="sw" style="background:#22c55e"></i>확정</span>
     <span class="lg"><i class="sw box" style="border:1.5px solid #f59e0b"></i>관측</span>
     <span class="lg"><i class="sw" style="background:#f59e0b"></i>비용</span>
     <span class="lg"><i class="sw ring"></i>금지</span>
    </div>
    <div id="explore"></div>
   </div>
  </div></section>
  <section class="card">
   <div class="ch"><h2 class="ct">탐색 시퀀스</h2><span id="tier_pill" class="tag muted">T-</span></div>
   <div><span id="seg_pct"></span> <span class="lbl">% 시간 사용</span></div>
   <div class="seg" id="seg"></div>
   <div style="display:flex;justify-content:space-between" class="lbl"><span id="seg_done">0/600 s 경과</span><span id="seg_left">600 s 남음</span></div>
   <div class="bar" id="bar"></div>
   <div id="budget" class="lbl" style="margin-top:6px"></div>
   <div id="eta" class="lbl" style="margin-top:2px"></div>
  </section>
 </div>
 <div class="stack">
  <section class="card">
   <div class="ch"><h2 class="ct">주행 텔레메트리</h2><span id="found" class="tag muted">확정 0</span></div>
   <div style="display:flex;align-items:flex-end;gap:28px;flex-wrap:wrap">
    <div id="clock">0 / 600 s</div>
    <div><div id="kpi_v" class="kv">— <small>m/s</small></div><div class="lbl">실측 선속도</div></div>
    <div><div id="kpi_w" class="kv">— <small>rad/s</small></div><div class="lbl">실측 각속도</div></div>
    <div><div id="kpi_batt" class="kv">— <small>%</small></div><div class="lbl">배터리</div></div>
   </div>
   <canvas id="trend" style="width:100%;height:190px;display:block;margin-top:14px"></canvas>
  </section>
  <div class="pair">
   <section class="card"><div class="ch"><h2 class="ct">마커 기록</h2></div><div id="cand" class="candbar"></div><div id="markers"></div></section>
   <section class="card"><div class="ch"><h2 class="ct">카메라 · OAK-D</h2><span id="cam_badge" class="tag muted">수신 대기</span></div>
    <div><span id="cam_hz"></span> <span class="lbl">Hz RGB</span></div>
    <div class="frame" id="cam_frame"><i class="cn tl"></i><i class="cn tr"></i><i class="cn bl"></i><i class="cn br"></i><img id="cam" alt="카메라 수신 대기"></div>
   </section>
  </div>
 </div>
 <div class="row4">
  <section class="card"><div class="ch"><h2 class="ct">차량 · 릴레이</h2></div><table id="speed"></table><div class="subsec">릴레이 · 가드</div><table id="guard"></table></section>
  <section class="card"><div class="ch"><h2 class="ct">링크 · 인식</h2></div><table id="sensors"></table><div class="subsec">인식 파이프라인</div><table id="perc"></table></section>
  <section class="card"><div class="ch"><h2 class="ct">탐색 프로필</h2></div><div id="sota">프로필 정보 대기 중</div></section>
  <section class="card"><div class="ch"><h2 class="ct">이벤트 로그</h2></div><div id="events"></div></section>
 </div>
</main>
<script>
let mapImg=null,mapMeta=null,mapLoading=false,camStarted=false,camRetryTimer=null,busy=false,reloading=false,S={};
const TOKEN='__DASHBOARD_TOKEN__';const SERVER_ID='__DASHBOARD_SERVER_ID__';
const el=id=>document.getElementById(id), fix=n=>Number.isFinite(n)?n.toFixed(2):'—';
function cls(e,c){if(e)e.className='tag'+(c?' '+c:'')}
const GLYPH={'0':['01110','10001','10011','10101','11001','10001','01110'],'1':['00100','01100','00100','00100','00100','00100','01110'],'2':['01110','10001','00001','00010','00100','01000','11111'],'3':['11110','00001','00001','01110','00001','00001','11110'],'4':['00010','00110','01010','10010','11111','00010','00010'],'5':['11111','10000','11110','00001','00001','10001','01110'],'6':['00110','01000','10000','11110','10001','10001','01110'],'7':['11111','00001','00010','00100','01000','01000','01000'],'8':['01110','10001','10001','01110','10001','10001','01110'],'9':['01110','10001','10001','01111','00001','00010','01100'],'.':['00000','00000','00000','00000','00000','01100','01100'],'-':['00000','00000','00000','11111','00000','00000','00000'],'/':['00001','00010','00010','00100','01000','01000','10000'],' ':['00000','00000','00000','00000','00000','00000','00000']};
function dots(txt,px){px=px||5;const s=Math.max(1,+(px-(px>=5?0.7:0.6)).toFixed(1));let x=0,out='';for(const ch of String(txt)){const g=GLYPH[ch]||GLYPH[' '];g.forEach((r,ry)=>{for(let rx=0;rx<5;rx++)if(r[rx]==='1')out+=`<rect x="${(x+rx)*px}" y="${ry*px}" width="${s}" height="${s}"/>`;});x+=6;}const w=Math.max(1,x-1)*px;return `<svg class="dm" width="${w}" height="${7*px}" viewBox="0 0 ${w} ${7*px}" fill="currentColor" aria-hidden="true">${out}</svg>`;}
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
function startCamStream(force){
 const cam=el('cam');if(!cam||(camStarted&&!force))return;
 if(camRetryTimer){clearTimeout(camRetryTimer);camRetryTimer=null;}
 camStarted=true;
 cam.onerror=()=>{
  camStarted=false;
  if(!camRetryTimer)camRetryTimer=setTimeout(()=>{camRetryTimer=null;startCamStream(true);},1000);
 };
 cam.src='/camera.mjpg?t='+Date.now();
}
if(typeof window!=='undefined'&&window.addEventListener){
 window.addEventListener('beforeunload',()=>{
  if(camRetryTimer){clearTimeout(camRetryTimer);camRetryTimer=null;}
  const cam=el('cam');if(cam)cam.src='';
 });
}
async function tick(){
 let r;
 try{
  r=await fetch('/state.json');
  if(r.ok===false)throw new Error('HTTP '+r.status);
  const sid=r.headers&&r.headers.get?r.headers.get('X-Dashboard-Server-Id'):null;
  if(sid&&SERVER_ID&&sid!==SERVER_ID){maybeReload('대시보드가 새 주행에 맞춰 재연결되었습니다. 새로고침 중...');return;}
  S=await r.json();
  const c=el('conn');if(c){c.textContent='연결됨';cls(c,'ok');}
 }catch(e){
  const c=el('conn');if(c){c.textContent='재연결 중';cls(c,'warn');}
  return;
 }
 const m=S.mission||{},g=S.guard||{},tel=S.telemetry||{},rs=S.restart||{};
 const args=S.settings||{},total=Number(args.targets)||3,sec=m.elapsed_sec||0;
 const stMap={waiting:'대기 (waiting)',running:'주행 중 (running)',finished:'종료 (finished)'};
 const st=el('state');
 if(st){
  st.textContent=(stMap[m.state]||m.state||'대기')+(m.reason?' · '+m.reason:'');
  cls(st,m.state==='running'?'ok':(m.state==='finished'?'warn':'muted'));
 }
 if(el('run_name'))el('run_name').textContent=S.run_name||'-';
 const tp=el('tier_pill');
 if(tp){
  const tier=tel.tier;
  tp.textContent=tier===2?'T2 근거리':(tier===1?'T1 광역':'T-');
  cls(tp,tier===2?'warn':(tier===1?'info':'muted'));
 }
 const el_=Math.round(sec),lim=Math.round(m.time_limit_sec||600);
 if(el('clock'))el('clock').innerHTML=dots(el_,6)+`<span class="lbl" style="margin-left:8px">/ ${lim} s</span><span class="sr">${el_} / ${lim} s</span>`;
 const meas=S.measured;
 if(el('kpi_v'))el('kpi_v').innerHTML=fix(meas?.[0])+' <small>m/s</small>';
 if(el('kpi_w'))el('kpi_w').innerHTML=fix(meas?.[1])+' <small>rad/s</small>';
 const batt=g.battery==null?null:Math.round(g.battery*100);
 if(el('kpi_batt'))el('kpi_batt').innerHTML=(batt==null?'—':`<span style="color:${g.battery<0.25?'var(--bad)':'var(--txt)'}">${batt}</span>`)+' <small>%</small>';
 if(el('ov_batt')){
  const cells=batt==null?0:Math.min(5,Math.max(0,Math.round(batt/20)));
  el('ov_batt').textContent=batt==null?'배터리 —':'배터리 '+'▮'.repeat(cells)+'▯'.repeat(5-cells)+' '+batt+'%';
 }
 const tg=m.targets||[],conf=tg.filter(t=>t.confirmed);
 const f=el('found');
 if(f){f.textContent=`확정 ${conf.length}/${total}`+(conf.length?' · ID '+conf.map(t=>t.id).join(', '):'');cls(f,conf.length?'ok':'muted');}
 const pct=lim?Math.min(100,100*sec/lim):0;
 if(el('seg_pct'))el('seg_pct').innerHTML=dots(pct.toFixed(1),5);
 if(el('seg')){
  const lit=Math.round(pct*0.6);let sb='';
  for(let i=0;i<60;i++)sb+=`<i${i<lit?' class="on"':''}></i>`;
  el('seg').innerHTML=sb;
 }
 if(el('seg_done'))el('seg_done').textContent=`${el_}/${lim} s 경과`;
 if(el('seg_left'))el('seg_left').textContent=`${Math.max(0,lim-el_)} s 남음`;
 if(el('markers')){
  el('markers').innerHTML=tg.length
   ?tg.map(t=>{
    const col=t.closest_m<=2.0?'var(--ok)':'var(--warn)';
    return `<div class="mrow"><span class="mg${t.confirmed?' on':''}">${esc(t.id)}</span><div><div class="mn">ID ${esc(t.id)}</div><div class="ms">${t.confirmed?'확정':'관측 중'} · (${t.x.toFixed(2)}, ${t.y.toFixed(2)})</div></div><div class="mv"><div class="mn" style="color:${col}">${t.closest_m.toFixed(2)} m</div><div class="ms">${t.observations}/${t.quality_observations} 관측</div></div></div>`;
   }).join('')
   :'<div class="ms">아직 관측된 마커 없음</div>';
 }
 if(el('eta'))el('eta').textContent=conf.length?`완료 예상: ${Math.round(sec*Math.max(total,conf.length)/conf.length)}초 (현재 속도 기준)`:'첫 확정 마커 이후 완료 시간 추정';
 const labels={drive:'주행',scan:'스캔',recovery:'복구',idle:'대기'},colors={drive:'#ededed',scan:'#9a9a9a',recovery:'#f59e0b',idle:'#3a3a3a'};
 const parts=Object.entries(S.budget||{});
 if(el('bar'))el('bar').innerHTML=parts.map(([k,v])=>`<i title="${labels[k]||k}" style="width:${100*v/Math.max(1,sec)}%;background:${colors[k]||'#3a3a3a'}"></i>`).join('');
 if(el('budget'))el('budget').textContent=parts.map(([k,v])=>`${labels[k]||k} ${Math.round(v)}초`).join(' · ')||'이벤트 수신 대기';
 if(el('speed'))el('speed').innerHTML=[['명령',g.command],['실측',meas],['상한',[args.speed,args.max_w]]].map(([k,p])=>row('',[k,fix(p?.[0])+' m/s',fix(p?.[1])+' rad/s'])).join('');
 const ep=S.explore,goal=ep?.goal||S.goal,ca=S.candidates?.candidates;
 if(el('explore'))el('explore').textContent='목표: '+(goal?.kind==='marker_pending'?`ID ${goal.id} 우선 · 이전 경로 취소 중`:goal?.kind==='marker_observe'?`ID ${goal.id} 정지 관측 중`:goal?`${goal.kind} (${fix(goal.x)}, ${fix(goal.y)})`:'없음')+'  |  계획: '+(ep?`${ep.waypoints?.length||0}점 / `+(ep.scan_skipped?'스캔 생략':(ep.scan_sectors||[]).map(p=>p.map(a=>Number.isFinite(Number(a))?Math.round(Number(a)):a).join('~')+'°').join(', ')||'섹터 없음'):'데이터 없음');
 if(el('cand'))el('cand').textContent='후보: '+(ca?(ca.map(c=>`ID ${c.id??'?'} · ${fix(c.score)} · ${fix(c.range)}m`).join(' / ')||'0개'):'데이터 없음');
 const blocked=esc(g.blocked||'');
 if(el('guard')){
  el('guard').innerHTML=
   row('',['전달',!g.utc?'수신 없음':((Date.now()/1000-g.utc)>4?'갱신 지연':g.estop?'<span class="tag bad">비상정지</span>':(blocked?'<span class="tag warn">차단: '+blocked+'</span>':(g.active?'<span style="color:var(--ok)">통과</span>':'대기')))])+
   row('',['바퀴',g.wheels==null?'—':g.wheels?'활성':'비활성'])+
   row('',['전방 / 전방위',`${g.front==null?'-':g.front} / ${g.radial==null?'-':g.radial} m`])+
   row('',['도크',g.docked==null?'-':(g.docked?'도크 위':'해제')])+
   (S.prior_room&&S.prior_room.scope?row('',['개발 모드',S.prior_room.locked?'<span style="color:var(--warn)">거울·유리 벽 적용</span>':'지도 정합 대기']):'');
 }
 if(el('sensors')){
  el('sensors').innerHTML=Object.entries(S.sensors||{}).map(([k,v])=>{
   const age=v.age_ms==null?'-':Math.round(v.age_ms)+' ms';
   const stale=v.age_ms!=null&&v.age_ms>1500;
   const rate=v.rate==null?'<span style="color:var(--muted)">수신 없음</span>':`<span style="color:${stale?'var(--warn)':'var(--txt)'}">${v.rate.toFixed(1)} Hz</span>`;
   return row('',[esc(k),rate,age]);
  }).join('');
 }
 const p=S.perception||{};
 const pLabels={paired:'RGB-D 쌍',candidates:'검출 후보',observations:'유효 관측',tf_failed:'TF 실패',unmatched_dropped:'미매칭 드롭',detector:'검출기'};
 const pKeys=['paired','candidates','observations','tf_failed','unmatched_dropped','detector'].filter(k=>p[k]!==undefined&&p[k]!==null);
 if(el('perc')){
  el('perc').innerHTML=pKeys.length
   ?pKeys.map(k=>{
    const val=(k==='tf_failed'||k==='unmatched_dropped')&&Number(p[k])>0
     ?`<span style="color:var(--warn);font-weight:700">${esc(p[k])}</span>`
     :esc(p[k]);
    return row('',[esc(pLabels[k]||k),val]);
   }).join('')
   :row('',['인식 통계 수신 대기']);
 }
 const cb=el('cam_badge');
 if(cb){
  if(S.aruco_active){cb.textContent='ArUco 검출';cls(cb,'ok');}
  else if(p.rgb_width&&p.rgb_height){cb.textContent=p.rgb_width+'×'+p.rgb_height;cls(cb,'info');}
  else{cb.textContent='수신 대기';cls(cb,'muted');}
 }
 const cf=el('cam_frame');if(cf)cf.className=S.aruco_active?'frame aruco':'frame';
 const camRate=(S.sensors||{})['카메라 RGB']?.rate;
 if(el('cam_hz'))el('cam_hz').innerHTML=(camRate!=null&&Number.isFinite(camRate))?dots(camRate.toFixed(1),5):'—';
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
  spec.push(['단계',tierTxt],['TSP',tspTxt],['스캔·복구',`${args.scan_dwell!=null?esc(args.scan_dwell)+'s':'—'} / ${tel.recoveries||0}·${tel.bumps||0}·${tel.scan_repositions||0}`]);
  el('sota').innerHTML=spec.map(([k,v])=>`<div class="ev"><b style="min-width:74px;text-align:left">${k}</b><span>${v}</span></div>`).join('');
 }
 if(el('events')){
  const evs=S.recent_events||[];
  const evStyle=k=>k==='target_confirmed'?' style="color:var(--ok);font-weight:600"':((k==='bump'||k==='robot_offline')?' style="color:var(--bad);font-weight:600"':(['recovery_start','recovery_end','tiered_switch','marker_pull','marker_priority_cancel'].includes(k)?' style="color:var(--warn)"':''));
  el('events').innerHTML=evs.length
   ?evs.map(e=>`<div class="ev"><b>${Number(e.t||0).toFixed(1)}s</b><span${evStyle(e.event)}>${esc(e.text||e.event||'')}</span></div>`).join('')
   :'<div class="ev"><b>—</b><span style="color:var(--muted)">주요 이벤트 대기 중</span></div>';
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
  el('map_res').textContent=S.map?`${S.map.width}×${S.map.height} · ${Number(rVal||0).toFixed(2)} m/px`:'-';
 }
 const nextMap=S.map;
 if(!nextMap){
  mapImg=null;mapMeta=null;mapLoading=false;
 }else if(!mapLoading&&nextMap.version!==mapMeta?.version){
  const image=new Image();
  mapLoading=true;
  image.onload=()=>{mapImg=image;mapMeta=nextMap;mapLoading=false;draw();};
  image.onerror=()=>{mapLoading=false;};
  image.src='/map.png?v='+nextMap.version;
 }
 updateButtons();draw();drawTrend();startCamStream();
}
function drawTrend(){
 const c=el('trend');if(!c)return;
 const x=c.getContext('2d'),dpr=(typeof window!=='undefined'&&window.devicePixelRatio)||1;
 const W=c.clientWidth||600,H=c.clientHeight||190;
 c.width=Math.round(W*dpr);c.height=Math.round(H*dpr);
 if(x.setTransform)x.setTransform(dpr,0,0,dpr,0,0);
 const h=S.history||[],L=48,R=14,T=14,B=24,pw=W-L-R,ph=H-T-B;
 const slim=Number((S.settings||{}).speed);
 const vmax=Math.max((Number.isFinite(slim)&&slim>0)?slim:0.31,...h.map(p=>Math.abs(p[1])),0.05)*1.15;
 x.clearRect(0,0,W,H);
 x.font='12px monospace';
 [0,0.5,1].forEach(f=>{
  const y=T+ph*(1-f);
  x.strokeStyle='#262626';x.lineWidth=1;x.beginPath();x.moveTo(L,y);x.lineTo(L+pw,y);x.stroke();
  x.fillStyle='#999999';x.fillText((vmax*f).toFixed(2),2,y+4);
 });
 [-120,-90,-60,-30,0].forEach(t=>{
  const px=L+pw*(1+t/120);
  x.fillStyle='#999999';x.fillText(t+'s',t===0?px-16:px-12,H-5);
 });
 if(Number.isFinite(slim)&&slim>0){
  const sy=T+ph*(1-Math.min(1,slim/vmax));
  x.save();x.setLineDash([4,4]);x.strokeStyle='#737373';x.lineWidth=1;
  x.beginPath();x.moveTo(L,sy);x.lineTo(L+pw,sy);x.stroke();
  x.setLineDash([]);x.fillStyle='#a3a3a3';x.textAlign='right';
  x.fillText('상한 '+slim.toFixed(2),L+pw-4,Math.max(T+12,sy-5));
  x.restore();
 }
 if(h.length<2){x.fillStyle='#999999';x.fillText('주행 데이터 대기',L+pw/2-52,T+ph/2);return;}
 const pts=h.map(p=>[L+pw*(1+Math.max(-120,p[0])/120),T+ph*(1-Math.min(1,Math.abs(p[1])/vmax))]);
 x.beginPath();pts.forEach((p,i)=>i?x.lineTo(p[0],p[1]):x.moveTo(p[0],p[1]));
 x.lineTo(pts[pts.length-1][0],T+ph);x.lineTo(pts[0][0],T+ph);x.closePath();
 x.fillStyle='rgba(255,255,255,0.08)';x.fill();
 x.strokeStyle='#ffffff';x.lineWidth=2;x.beginPath();pts.forEach((p,i)=>i?x.lineTo(p[0],p[1]):x.moveTo(p[0],p[1]));x.stroke();
 const last=pts[pts.length-1],curV=Math.abs(Number(h[h.length-1][1])||0);
 x.save();
 x.setLineDash([3,3]);x.strokeStyle='#737373';x.lineWidth=1;x.beginPath();x.moveTo(last[0],T);x.lineTo(last[0],T+ph);x.stroke();
 x.setLineDash([]);
 x.fillStyle='#ffffff';x.strokeStyle='#050505';x.lineWidth=1.5;x.fillRect(last[0]-4,last[1]-4,8,8);x.strokeRect(last[0]-4,last[1]-4,8,8);
 x.fillStyle='#f5f5f5';x.font='bold 12px monospace';x.textAlign='right';
 const ly=last[1]<T+24?last[1]+16:last[1]-8;
 x.fillText(curV.toFixed(2)+' m/s',Math.max(L+58,last[0]-8),ly);
 x.restore();
}
function draw(){
 const c=el('map');if(!c)return;
 const x=c.getContext('2d');if(!mapImg||!mapMeta)return;
 const sc=Math.max(1,Math.floor(560/Math.max(mapImg.width,mapImg.height)));c.width=mapImg.width*sc;c.height=mapImg.height*sc;
 x.imageSmoothingEnabled=false;x.drawImage(mapImg,0,0,c.width,c.height);
 const M=mapMeta,P=(px,py)=>[(px-M.origin[0])/M.resolution*sc,c.height-(py-M.origin[1])/M.resolution*sc];
 const on=(id)=>el(id)?.checked!==false;
 const line=(pts,color,close=false,w=1.5)=>{if(!pts?.length)return;x.strokeStyle=color;x.lineWidth=w;x.beginPath();pts.forEach((p,i)=>i?x.lineTo(...P(...p)):x.moveTo(...P(...p)));if(close)x.closePath();x.stroke()};
 for(const [key,L] of Object.entries(S.costs||{})){
  if(!on(key))continue;
  const raw=atob(L.data),d=L.resolution*sc/M.resolution;x.save();x.translate(...P(...L.origin));x.rotate(-L.yaw);
  for(let i=0;i<raw.length;i++){const v=raw.charCodeAt(i);if(!v)continue;x.fillStyle=`rgba(245,158,11,${.06+.32*v/100})`;x.fillRect(i%L.width*d,-(1+Math.floor(i/L.width))*d,d,d)}
  x.restore();
 }
 const layers=S.layers||{},ep=S.explore||{};
 x.setLineDash([]);
 if(on('show_plan')){line(S.trail,'#8a8a8a',false,1.8);}
 line(layers.footprint,'#fafafa',true,1);
 if(on('show_explore')){x.setLineDash([4,3]);line(ep.waypoints,'#a3a3a3',false,1);x.setLineDash([]);}
 if(on('show_scan')){x.fillStyle='rgba(212,212,212,0.85)';for(const p of layers.scan||[])x.fillRect(...P(...p),2,2);}
 if(on('show_explore')){
  x.fillStyle='#8a8a8a';for(const p of layers.virtual||[])x.fillRect(...P(...p),3,3);
  for(const ca of S.candidates?.candidates||[]){x.strokeStyle='#e5e5e5';x.lineWidth=1.2;x.beginPath();x.arc(...P(ca.x,ca.y),6,0,7);x.stroke();}
  const goal=ep.goal||S.goal;
  if(goal&&Number.isFinite(goal.x)){const [u,v]=P(goal.x,goal.y);x.save();x.translate(u,v);x.rotate(.785);x.strokeStyle='#fafafa';x.lineWidth=1.5;x.strokeRect(-5,-5,10,10);x.restore();}
  x.setLineDash([4,3]);
  ((S.prior_room&&S.prior_room.boundary)||[]).forEach(ring=>{x.strokeStyle='#4a4a4a';x.lineWidth=1;x.beginPath();ring.forEach((p,i)=>{const q=P(p[0],p[1]);i?x.lineTo(q[0],q[1]):x.moveTo(q[0],q[1])});x.closePath();x.stroke();});
  x.setLineDash([]);
  ((S.prior_room&&S.prior_room.walls)||[]).forEach(p=>{const q=P(p[0],p[1]);x.fillStyle='#9a9a9a';x.fillRect(q[0]-1.5,q[1]-1.5,3,3);});
  x.setLineDash([4,3]);
  (S.blocked&&S.blocked.zones||[]).forEach(z=>{const q=P(z.x,z.y),r=(z.radius_m||S.blocked.radius_m)/M.resolution*sc;x.fillStyle='rgba(239,68,68,0.08)';x.strokeStyle='rgba(239,68,68,0.7)';x.lineWidth=1.2;x.beginPath();x.arc(q[0],q[1],r,0,7);x.fill();x.stroke();});
  x.setLineDash([]);
 }
 const o=P(0,0);x.strokeStyle='#525252';x.lineWidth=1.2;x.beginPath();x.arc(o[0],o[1],5,0,7);x.stroke();
 if(on('show_plan')&&!['marker_pending','marker_observe'].includes(ep.goal?.kind)&&S.plan?.length>1){x.strokeStyle='#ffffff';x.lineWidth=2.5;x.beginPath();S.plan.forEach((p,i)=>{const q=P(p[0],p[1]);i?x.lineTo(q[0],q[1]):x.moveTo(q[0],q[1])});x.stroke();}
 (S.mission&&S.mission.targets||[]).forEach(t=>{
  const q=P(t.x,t.y),lbl='ID '+t.id,bw=lbl.length*7.8+12;
  if(t.confirmed){x.fillStyle='#22c55e';x.fillRect(q[0]-6,q[1]-6,12,12);}
  else{x.strokeStyle='#f59e0b';x.lineWidth=2;x.strokeRect(q[0]-6,q[1]-6,12,12);}
  x.fillStyle='rgba(5,5,5,0.92)';x.fillRect(q[0]+9,q[1]-19,bw,18);
  x.strokeStyle=t.confirmed?'#22c55e':'#f59e0b';x.lineWidth=1.2;x.strokeRect(q[0]+9,q[1]-19,bw,18);
  x.fillStyle='#f5f5f5';x.font='bold 13px monospace';x.fillText(lbl,q[0]+15,q[1]-6);
 });
 if(S.robot){
  const q=P(S.robot[0],S.robot[1]),a=S.robot[2],dx=Math.cos(a),dy=-Math.sin(a),px=-dy,py=dx;
  const tx=q[0]+20*dx,ty=q[1]+20*dy;
  x.fillStyle='#ffffff';x.strokeStyle='#050505';x.lineWidth=2.5;x.beginPath();x.arc(q[0],q[1],7,0,7);x.fill();x.stroke();
  x.strokeStyle='#ffffff';x.lineWidth=3;x.beginPath();x.moveTo(q[0],q[1]);x.lineTo(q[0]+15*dx,q[1]+15*dy);x.stroke();
  x.fillStyle='#ffffff';x.beginPath();x.moveTo(tx,ty);x.lineTo(tx-7*dx+4*px,ty-7*dy+4*py);x.lineTo(tx-7*dx-4*px,ty-7*dy-4*py);x.closePath();x.fill();
 }
}
for(const id of ['global','local','show_scan','show_plan','show_explore'])el(id).addEventListener('change',draw);
function poll(){startCamStream();tick().finally(()=>setTimeout(poll,700));}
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


def _empty_telemetry():
    return dict(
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


def _parse_events_file(path):
    """Parse events.jsonl once into static telemetry, recent events, and mode segments."""
    telemetry = _empty_telemetry()
    recent = deque(maxlen=12)
    segments = []
    start = goal = None
    mode, max_rel = "idle", 0.0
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
                max_rel = max(max_rel, stamp - start)
                next_mode = mode
                if name == "navigate":
                    next_mode, goal = "drive", e
                elif name in ("scan", "recovery_start"):
                    next_mode, goal = ("scan" if name == "scan" else "recovery"), None
                elif name in ("action_result", "recovery_end", "finished"):
                    if mode != "recovery" or name != "action_result":
                        next_mode, goal = "idle", None
                if next_mode != mode:
                    segments.append((max_rel, mode))
                    mode = next_mode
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
    except OSError:
        return None
    return telemetry, list(reversed(recent)), segments, mode, start is not None, goal


def _build_events_summary(parsed, elapsed):
    if parsed is None:
        return _empty_telemetry(), [], None, None
    telemetry, recent, segments, final_mode, has_start, goal = parsed
    goal_copy = dict(goal) if isinstance(goal, dict) else goal
    if not has_start:
        return dict(telemetry), list(recent), None, goal_copy
    totals = dict(drive=0.0, scan=0.0, recovery=0.0, idle=0.0)
    last = 0.0
    for seg_end, seg_mode in segments:
        t = max(last, min(elapsed, seg_end))
        totals[seg_mode] += t - last
        last = t
    totals[final_mode] += max(0.0, elapsed - last)
    return dict(telemetry), list(recent), totals, goal_copy


def read_events_summary(path, elapsed):
    """Parse events.jsonl once into SOTA telemetry, recent event feed, budget breakdown, and goal."""
    return _build_events_summary(_parse_events_file(path), elapsed)


def read_budget(path, elapsed):
    _, _, budget, goal = read_events_summary(path, elapsed)
    return budget, goal


def _yaw_from_quat(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def _transform_2d(pose, points):
    x, y, a = pose
    c, s = math.cos(a), math.sin(a)
    return [[x + c * i - s * j, y + s * i + c * j] for i, j in points if math.isfinite(i) and math.isfinite(j)]


class Dashboard(Node):
    def __init__(self, run_link, camera_topic):
        super().__init__("demo_dashboard")
        self.lock = threading.Lock()
        self.cam_cond = threading.Condition(self.lock)
        self.bridge = CvBridge()
        self.run_link = run_link
        self._events_cache = None
        self._unit_active_cache = {}
        self._last_run_name = ""
        latch = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                           durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.tf = Buffer()
        self.tf_listener = TransformListener(self.tf, self)
        self.mission, self.guard, self.plan, self.blocked, self.prior_room = {}, {}, [], {}, {}
        self.map_png, self.map_info, self.map_version = None, None, 0
        self.cam_jpg, self.debug_jpg, self.debug_t = None, None, 0.0
        self.cam_seq, self.debug_seq = 0, 0
        self.last_cam, self.last_debug = -math.inf, -math.inf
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
        self.hist = deque(maxlen=240)
        self.hist_t = 0.0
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

    def _unit_active_cached(self, unit):
        now = time.monotonic()
        with self.lock:
            cached = self._unit_active_cache.get(unit)
        if cached is not None and (now - cached[0]) < UNIT_STATUS_CACHE_S:
            return cached[1]
        active = bool(self.unit_active(unit))
        with self.lock:
            self._unit_active_cache[unit] = (now, active)
        return active

    def _restart_status(self):
        active = self._unit_active_cached("tb4-field-restart")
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
        return tr.translation.x, tr.translation.y, _yaw_from_quat(tr.rotation)

    def project(self, frame, points):
        pose = self.pose_in_map(frame)
        if pose is None:
            return []
        return _transform_2d(pose, points)

    def on_cost(self, key, msg):
        if time.monotonic() - self.last_layer.get(key, -math.inf) < 1:
            return
        info = msg.info
        origin = info.origin
        pose = self.pose_in_map(msg.header.frame_id)
        if pose is None or not info.width or not info.height:
            return
        projected = _transform_2d(pose, [(origin.position.x, origin.position.y)])
        if not projected:
            return
        self.last_layer[key] = time.monotonic()
        data = np.asarray(msg.data, dtype=np.int8).reshape(info.height, info.width)
        # Maximum pooling preserves thin lethal walls; unknown/free are transparent. Pool only when the grid is
        # large (step 1 for the 3 m local costmap): pooling widened every obstacle by up to 0.15 m on screen.
        step = max(1, math.ceil(max(data.shape) / 320))
        pad = np.pad(data, ((0, -info.height % step), (0, -info.width % step)), constant_values=-1)
        grid = pad.reshape(pad.shape[0] // step, step, -1, step).max(axis=(1, 3)).clip(0, 100).astype("uint8")
        ox, oy = projected[0]
        yaw = pose[2] + _yaw_from_quat(origin.orientation)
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
        v = m.twist.twist.linear.x
        w = m.twist.twist.angular.z
        self.set("measured", [v, w])
        now = time.monotonic()
        if now - self.hist_t >= 0.5:
            with self.lock:
                self.hist.append((now, float(v), float(w)))
            self.hist_t = now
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
        img = np.full((h, w), 12, np.uint8)
        img[(grid >= 0) & (grid < 50)] = 38
        img[grid >= 65] = 220
        ok, png = cv2.imencode(".png", np.flipud(img))
        with self.lock:
            self.map_png = png.tobytes() if ok else None
            self.map_info = dict(resolution=msg.info.resolution, width=w, height=h,
                                 origin=[msg.info.origin.position.x, msg.info.origin.position.y])
            self.map_version += 1

    def on_camera(self, msg):
        self.sample("camera", msg)
        now = time.monotonic()
        if isinstance(msg, CompressedImage):
            fmt = (msg.format or "").lower()
            if "jpeg" in fmt or "jpg" in fmt:
                data = bytes(msg.data)
                if data:
                    with self.cam_cond:
                        self.cam_jpg = data
                        self.cam_seq += 1
                        self.cam_cond.notify_all()
                return
            if now - self.last_cam < RAW_CAMERA_MIN_INTERVAL_S:
                return
            self.last_cam = now
            img = cv2.imdecode(np.frombuffer(bytes(msg.data), np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                return
        else:
            if now - self.last_cam < RAW_CAMERA_MIN_INTERVAL_S:
                return
            self.last_cam = now
            img = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 75])
        if ok:
            with self.cam_cond:
                self.cam_jpg = jpg.tobytes()
                self.cam_seq += 1
                self.cam_cond.notify_all()

    def on_debug(self, msg):
        self.sample("aruco", msg)
        now = time.monotonic()
        if now - self.last_debug < DEBUG_CAMERA_MIN_INTERVAL_S:
            return
        self.last_debug = now
        img = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        cv2.putText(img, "ArUco detected", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 75])
        if ok:
            with self.cam_cond:
                self.debug_jpg = jpg.tobytes()
                self.debug_t = time.monotonic()
                self.debug_seq += 1
                self.cam_cond.notify_all()

    def _camera_frame_locked(self, now):
        if self.debug_jpg and (now - self.debug_t) < DEBUG_HOLD_S:
            return ("debug", self.debug_seq), self.debug_jpg
        if self.cam_jpg:
            return ("cam", self.cam_seq), self.cam_jpg
        return None, None

    def camera_frame(self):
        with self.lock:
            return self._camera_frame_locked(time.monotonic())

    def camera_bytes(self):
        return self.camera_frame()[1]

    def map_bytes(self):
        with self.lock:
            return self.map_png

    def notify_camera_shutdown(self):
        with self.cam_cond:
            self.cam_cond.notify_all()

    def wait_camera_frame(self, last_key, stop_event=None, timeout=1.0):
        deadline = time.monotonic() + timeout
        with self.cam_cond:
            while stop_event is None or not stop_event.is_set():
                now = time.monotonic()
                key, jpg = self._camera_frame_locked(now)
                if jpg is not None and key != last_key:
                    return key, jpg
                remaining = deadline - now
                if remaining <= 0:
                    return last_key, None
                wait_for = remaining
                if self.debug_jpg and self.cam_jpg and key is not None and key[0] == "debug":
                    hold_left = DEBUG_HOLD_S - (now - self.debug_t)
                    if hold_left > 0:
                        wait_for = min(wait_for, max(0.01, hold_left))
                self.cam_cond.wait(timeout=wait_for)
            return last_key, None

    def _events_summary(self, path, elapsed):
        try:
            st = path.stat()
        except OSError:
            with self.lock:
                self._events_cache = None
            return _build_events_summary(None, elapsed)
        key = (st.st_dev, st.st_ino, st.st_mtime_ns, st.st_size)
        with self.lock:
            cached = self._events_cache
        if cached is not None and cached[0] == key:
            return _build_events_summary(cached[1], elapsed)
        parsed = _parse_events_file(path)
        with self.lock:
            self._events_cache = (key, parsed) if parsed is not None else None
        return _build_events_summary(parsed, elapsed)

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
        pose = self.pose_in_map("base_link")
        robot = list(pose) if pose is not None else None
        run_path = FilePath(self.run_link)
        try:
            run_name = run_path.resolve().name if run_path.exists() else ""
        except OSError:
            run_name = ""
        with self.lock:
            if run_name and self._last_run_name and run_name != self._last_run_name:
                self.trail.clear()
                self.hist.clear()
                self.costs.clear()
                self.layers.clear()
                self.last_layer.clear()
                self.plan = []
                self.explore = self.candidates = self.measured = None
                self.map_png = self.map_info = None
                self._events_cache = None
            if run_name:
                self._last_run_name = run_name
        perception = read_object(run_path / "perception_metrics.json")
        args = read_object(run_path / "run_args.json")
        with self.lock:
            elapsed = self.mission.get("elapsed_sec", 0)
            aruco_active = bool(self.debug_jpg and (now - self.debug_t) < DEBUG_HOLD_S)
        telemetry, recent_events, budget, goal = self._events_summary(run_path / "events.jsonl", elapsed)
        restart = self._restart_status()
        with self.lock:
            return dict(
                costs=dict(self.costs),
                layers=dict(self.layers),
                trail=list(self.trail),
                history=[[round(t - now, 1), round(v, 3), round(w, 3)] for t, v, w in self.hist],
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
        with self.lock:
            self._unit_active_cache.pop("tb4-field-restart", None)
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


class _DashboardHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, server_address, RequestHandlerClass, node):
        self._closing = threading.Event()
        self._node = node
        super().__init__(server_address, RequestHandlerClass)

    def shutdown(self):
        self._closing.set()
        notify = getattr(self._node, "notify_camera_shutdown", None)
        if callable(notify):
            notify()
        super().shutdown()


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
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Dashboard-Server-Id", server_id)
            # No framing: a hostile page must not overlay the real buttons (clickjacking).
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Content-Security-Policy", "frame-ancestors 'none'")
            self.end_headers()
            self.wfile.write(body)

        def host_ok(self):
            return self.headers.get("Host", "").lower() in allowed

        def _stream_camera(self):
            boundary = MJPEG_BOUNDARY.decode("ascii")
            try:
                self.request.settimeout(5.0)
            except OSError:
                pass
            try:
                self.send_response(200)
                self.send_header("Content-Type", f"multipart/x-mixed-replace; boundary={boundary}")
                self.send_header("Cache-Control", "no-store, no-cache, must-revalidate, max-age=0")
                self.send_header("Pragma", "no-cache")
                self.send_header("X-Dashboard-Server-Id", server_id)
                self.send_header("X-Frame-Options", "DENY")
                self.send_header("Content-Security-Policy", "frame-ancestors 'none'")
                self.end_headers()
                self.wfile.flush()
                last_key = None
                while not self.server._closing.is_set():
                    if hasattr(node, "wait_camera_frame"):
                        key, jpg = node.wait_camera_frame(last_key, stop_event=self.server._closing, timeout=0.5)
                    else:
                        jpg = node.camera_bytes()
                        if jpg is not None and jpg is not last_key:
                            key = jpg
                        else:
                            self.server._closing.wait(0.05)
                            continue
                    if self.server._closing.is_set():
                        break
                    if jpg is None:
                        continue
                    header = (
                        b"--" + MJPEG_BOUNDARY + b"\r\n"
                        b"Content-Type: image/jpeg\r\n"
                        + f"Content-Length: {len(jpg)}\r\n\r\n".encode("ascii")
                    )
                    self.wfile.write(header)
                    self.wfile.write(jpg)
                    self.wfile.write(b"\r\n")
                    self.wfile.flush()
                    last_key = key
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, TimeoutError, OSError):
                return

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
            elif path == "/map.png":
                png = node.map_bytes() if hasattr(node, "map_bytes") else getattr(node, "map_png", None)
                if png:
                    self.send(200, png, "image/png")
                else:
                    self.send(404, b"", "text/plain")
            elif path == "/camera.jpg":
                jpg = node.camera_bytes()
                if jpg:
                    self.send(200, jpg, "image/jpeg")
                else:
                    self.send(404, b"", "text/plain")
            elif path == "/camera.mjpg":
                self._stream_camera()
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

    server = _DashboardHTTPServer(("127.0.0.1", port), Handler, node)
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
    server = make_server(node, a.port, secrets.token_urlsafe(32), a.allow_host)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f"dashboard http://127.0.0.1:{a.port}/", flush=True)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        server.server_close()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
