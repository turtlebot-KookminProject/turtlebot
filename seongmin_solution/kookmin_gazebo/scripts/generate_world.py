#!/usr/bin/env python3
"""Offline, stdlib-only parametric generator. All poses m/rad, Z up."""
import csv, json, math
from pathlib import Path
import xml.etree.ElementTree as E
ROOT=Path(__file__).resolve().parents[1]
C=json.loads((ROOT/'config/track.json').read_text())
sdf=E.Element('sdf',version='1.10'); w=E.SubElement(sdf,'world',name='kookmin_track')
def tag(p,n,t=None,**a):
 e=E.SubElement(p,n,a)
 if t is not None:e.text=str(t)
 return e
def nums(a):return ' '.join(f'{v:.6f}' for v in a)
tag(w,'gravity','0 0 -9.81')
p=tag(w,'physics',name='1ms',type='ignored');tag(p,'max_step_size',0.001);tag(p,'real_time_factor',1)
for lib,name in [('physics','Physics'),('user-commands','UserCommands'),('scene-broadcaster','SceneBroadcaster'),('sensors','Sensors'),('imu','Imu'),('magnetometer','Magnetometer')]:
 p=tag(w,'plugin',filename=f'gz-sim-{lib}-system',name=f'gz::sim::systems::{name}')
 if name=='Physics':tag(p,'engine',filename='gz-physics-dartsim-plugin')
 if name=='Sensors':tag(p,'render_engine','ogre2')
p=tag(w,'scene');tag(p,'ambient','0.65 0.65 0.65 1');tag(p,'background','0.8 0.83 0.87 1');tag(p,'shadows','true');tag(p,'grid','false')
p=tag(w,'light',name='sun',type='directional');tag(p,'pose','10 6 9 0 0 0');tag(p,'diffuse','0.85 0.85 0.85 1');tag(p,'specular','0.2 0.2 0.2 1');tag(p,'direction','-0.2 0.1 -1');tag(p,'cast_shadows','true')
# Embedded GUI keeps the exact requested gz sim command self-contained.
gui=tag(w,'gui',fullscreen='false')
for lib,name in [('MinimalScene','3D View'),('GzSceneManager','Scene Manager'),('InteractiveViewControl','View control'),('WorldControl','World control'),('WorldStats','World stats')]:
 p=tag(gui,'plugin',filename=lib,name=name)
 g=tag(p,'gz-gui');tag(g,'title',name);tag(g,'property','docked' if lib=='MinimalScene' else 'floating',key='state',type='string')
 tag(g,'property','false',key='showTitleBar',type='bool')
 if lib!='MinimalScene':
  tag(g,'property','false',key='resizable',type='bool');tag(g,'property',300 if lib in ['WorldControl','WorldStats'] else 5,key='width',type='double');tag(g,'property',72 if lib=='WorldControl' else 110 if lib=='WorldStats' else 5,key='height',type='double')
  if lib in ['WorldControl','WorldStats']:
   an=tag(g,'anchors',target='3D View');tag(an,'line',own='left' if lib=='WorldControl' else 'right',target='left' if lib=='WorldControl' else 'right');tag(an,'line',own='bottom',target='bottom')
 if lib=='MinimalScene':
  tag(p,'engine','ogre2');tag(p,'scene','scene');tag(p,'camera_pose','10.075 5.675 19 0 1.570796 1.570796');tag(p,'background_color','0.8 0.83 0.87')
 if lib=='WorldControl':tag(p,'start_paused','false')
rows=[]
colors={'floor':'.51 .50 .47 1','road':'.22 .23 .24 1','white':'.95 .95 .92 1','wood':'.55 .36 .19 1','black':'.055 .06 .065 1','wall':'.85 .84 .80 1','glass':'.36 .56 .65 1'}
def model(name):
 m=tag(w,'model',name=name);tag(m,'static','true');return tag(m,'link',name='body')
def box(link,name,pose,size,color,collision=True,evidence='estimated'):
 for kind in (['visual','collision'] if collision else ['visual']):
  q=tag(link,kind,name=name+'_'+kind);tag(q,'pose',nums(pose));g=tag(q,'geometry');b=tag(g,'box');tag(b,'size',nums(size))
  if kind=='visual':
   m=tag(q,'material');tag(m,'ambient',colors.get(color,color));tag(m,'diffuse',colors.get(color,color))
  else:
   surf=tag(q,'surface');fr=tag(surf,'friction');ode=tag(fr,'ode');tag(ode,'mu',0.8);tag(ode,'mu2',0.8)
 rows.append(dict(model=next(m.get('name') for m in w.findall('model') if link in list(m)),part=name,x=pose[0],y=pose[1],z=pose[2],roll=pose[3],pitch=pose[4],yaw=pose[5],sx=size[0],sy=size[1],sz=size[2],collision=collision,evidence=evidence))
def b(link,n,x,y,z,sx,sy,sz,col,yaw=0,collision=True,evidence='estimated'):box(link,n,[x,y,z,0,0,yaw],[sx,sy,sz],col,collision,evidence)
L=C['room']['length'];W=C['room']['width'];H=C['room']['wall_height'];T=C['room']['wall_thickness']
l=model('floor');b(l,'slab',L/2,W/2,-.1,L,W,.2,'floor',evidence='drawing envelope, slab thickness estimated')
l=model('room_shell')
# Door represented closed: no invented traversable corridor outside photographed room.
for n,x,y,sx,sy,col in [('south',L/2,-T/2,L+2*T,T,'wall'),('north',L/2,W+T/2,L+2*T,T,'wall'),('west',-T/2,W/2,T,W,'wall'),('east',L+T/2,W/2,T,W,'wall')]:b(l,n,x,y,H/2,sx,sy,H,col,evidence='drawing boundary simplified; height estimated')
# Glass façade on south is opaque to ideal simulated lidar; styling panels on inner face.
for i in range(12):b(l,f'glazing_{i}',1.1+i*1.45,.005,1.8,1.38,.012,2.3,'glass',collision=False)
for i in range(13):b(l,f'mullion_{i}',.375+i*1.45,.035,1.8,.035,.05,2.4,'black')
# Skirting seen in photos, no artificial road-edge walls.
for n,x,y,sx,sy in [('north',L/2,W-.025,L,.05),('south',L/2,.025,L,.05),('west',.025,W/2,.05,W)]:b(l,'skirting_'+n,x,y,.14,sx,sy,.28,'wood')
sx=L/C['drawing']['span_pixel'][0];sy=W/C['drawing']['span_pixel'][1];ox,oy=C['drawing']['origin_pixel']
def xy(u,v):return ((u-ox)*sx,(oy-v)*sy)
l=model('pillars')
for i,(u,v,du,dv) in enumerate(C['pillars_pixel']):
 x,y=xy(u,v);b(l,f'pillar_{i}',x,y,H/2,du*sx,dv*sy,H,'wall',evidence='drawing pixel trace; height estimated')
l=model('central_wood_floor');f=C['central_floor'];b(l,'finish',*f['center'],.0005,*f['size'],.001,'wood',collision=False)
# Continuous road paint sampled as overlapping thin visual boxes. Physics remains flat.
pts=[]
for curve in C['track']['beziers_pixel']:
 n=max(C['track']['sample_per_curve'], math.ceil(sum(math.dist(xy(*a),xy(*b)) for a,b in zip(curve,curve[1:]))/.06))
 for i in range(n):
  t=i/n;u,v=[sum(curve[j][k]*[ (1-t)**3,3*(1-t)**2*t,3*(1-t)*t*t,t**3][j] for j in range(4)) for k in range(2)];pts.append(xy(u,v))
road=model('painted_track');width=C['track']['width'];line=C['track']['line_width'];dist=0
for i,(a,bp) in enumerate(zip(pts,pts[1:]+pts[:1])):
 dx,dy=bp[0]-a[0],bp[1]-a[1];length=math.hypot(dx,dy);yaw=math.atan2(dy,dx);x,y=(a[0]+bp[0])/2,(a[1]+bp[1])/2
 b(road,f'asphalt_{i}',x,y,.002,length+.009,width,.002,'road',yaw,False,'drawing traced paint only')
 for side in [-1,1]:
  off=side*(width-line)/2;b(road,f'edge_{i}_{side}',x-math.sin(yaw)*off,y+math.cos(yaw)*off,.0035,length+.01,line,.001,'white',yaw,False,'drawing road edge paint')
 if int(dist/.6)%2==0:b(road,f'dash_{i}',x,y,.004,length+.006,line,.001,'white',yaw,False,'estimated dash spacing')
 dist+=length
# Start line at north straight, read from inset and main drawing.
x,y=xy(669,277)
for i in range(8):
 for j in range(2):b(road,f'checker_{i}_{j}',x+(j-.5)*.105,y+(i-3.5)*width/8,.005,.105,width/8,.001,'white' if (i+j)%2 else 'black',collision=False)
f=C['furniture']
for ix,x in enumerate(f['columns_x']):
 for iy,y in enumerate(f['rows_y']):
  l=model(f'table_{ix}_{iy}');tx,ty,tz=f['table_size'];h=f['table_height'];b(l,'top',x,y,h-tz/2,tx,ty,tz,'wood');lw=f['leg_width']
  for k,dx,dy in [(0,-tx/2+.1,-ty/2+.1),(1,tx/2-.1,-ty/2+.1),(2,-tx/2+.1,ty/2-.1),(3,tx/2-.1,ty/2-.1)]:b(l,f'leg_{k}',x+dx,y+dy,(h-tz)/2,lw,lw,h-tz,'black')
  for side in [-1,1]:
   for k,dx in enumerate([-.8,.8]):
    l=model(f'chair_{ix}_{iy}_{side}_{k}');cx=x+dx;cy=y+side*f['chair_offset'];sh=f['seat_height'];b(l,'seat',cx,cy,sh,.45,.42,.045,'black');b(l,'back',cx,cy+side*.19,.7,.45,.045,.48,'black')
    for j,(lx,ly) in enumerate([(-.18,-.16),(-.18,.16),(.18,-.16),(.18,.16)]):b(l,f'leg_{j}',cx+lx,cy+ly,sh/2,.025,.025,sh,'black')
# Lockers visible on short end wall, approximate bank and proportions.
l=model('locker_bank');b(l,'cabinet',19.72,6.05,1.05,.55,7.6,2.1,'black')
for i in range(10):b(l,f'door_seam_{i}',19.435,2.55+i*.76,1.05,.012,.012,2.0,'white',collision=False)
# Spawn is a named frame, not a custom robot or physical marker.
p=tag(w,'frame',name='suggested_robot_spawn',attached_to='world');s=C['spawn'];tag(p,'pose',nums([s[k] for k in ['x','y','z']]+[0,0,s['yaw']]))
E.indent(sdf);E.ElementTree(sdf).write(ROOT/'worlds/kookmin_track.sdf',encoding='utf-8',xml_declaration=True)
with (ROOT/'docs/geometry.csv').open('w') as o:
 writer=csv.DictWriter(o,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)
(ROOT/'docs/track_centerline.json').write_text(json.dumps(pts))
print(f'Generated {len(w.findall("model"))} models, {sum(r["collision"] for r in rows)} collision boxes. Traced centerline {dist:.3f} m (drawing: 49.2 m).')
