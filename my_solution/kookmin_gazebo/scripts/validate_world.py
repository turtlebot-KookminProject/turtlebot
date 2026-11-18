#!/usr/bin/env python3
"""Validate SDF geometry, flat floor, swept disk clearance; optional plan plot."""
import json,math,xml.etree.ElementTree as E
from pathlib import Path
R=Path(__file__).resolve().parents[1];c=json.loads((R/'config/track.json').read_text());w=E.parse(R/'worlds/kookmin_track.sdf').getroot().find('world')
boxes=[]
for m in w.findall('model'):
 for l in m.findall('link'):
  for b in l.findall('collision'):
   p=list(map(float,b.findtext('pose').split()));s=list(map(float,b.findtext('geometry/box/size').split()));assert min(s)>0
   v=l.find("visual[@name='%s']" % b.get('name').replace('_collision','_visual'));assert v is not None and v.findtext('geometry/box/size')==b.findtext('geometry/box/size')
   if m.get('name')!='floor':boxes.append((m.get('name'),p,s))
assert not w.findall('.//uri'), 'Unexpected resource dependency'
f=w.find("model[@name='floor']/link/collision");p=list(map(float,f.findtext('pose').split()));s=list(map(float,f.findtext('geometry/box/size').split()));assert abs(p[2]+s[2]/2)<1e-8
# Conservative projection of every physical box regardless of height: tables included.
def clearance(x,y):
 out=[]
 for name,p,s in boxes:
  a=p[5];dx=x-p[0];dy=y-p[1];lx=math.cos(a)*dx+math.sin(a)*dy;ly=-math.sin(a)*dx+math.cos(a)*dy
  qx=abs(lx)-s[0]/2;qy=abs(ly)-s[1]/2
  d=math.hypot(max(qx,0),max(qy,0))+min(max(qx,qy),0)
  out.append((d,name))
 return min(out)
pts=json.loads((R/'docs/track_centerline.json').read_text());need=c['validation']['robot_radius']+c['validation']['margin'];minimum=min((clearance(x,y)[0],i,clearance(x,y)[1]) for i,(x,y) in enumerate(pts));spawn=clearance(c['spawn']['x'],c['spawn']['y']);assert minimum[0]>need,(minimum,need);assert spawn[0]>need
# Sampling error bound: actual segments remain clear if min distance > radius + margin + segment length.
maxstep=max(math.dist(a,b) for a,b in zip(pts,pts[1:]+pts[:1]));assert minimum[0]-maxstep>need
report={'xml':'PASS','external_resource_uris':0,'floor_top_z':0,'matching_collision_visual_boxes':len(boxes)+1,'swept_disk_radius_m':need,'minimum_centerline_obstacle_distance_m':minimum[0],'limiting_obstacle':minimum[2],'max_sampling_step_m':maxstep,'conservative_continuous_clearance_after_radius_m':minimum[0]-maxstep-need,'spawn_obstacle_distance_m':spawn[0],'note':'Conservative static geometry test, not an actual TurtleBot4/Nav2 driving test.'}
(R/'docs/validation/geometry.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
try:
 import matplotlib;matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 from matplotlib.patches import Rectangle,Circle
 from matplotlib.transforms import Affine2D
 fig,ax=plt.subplots(figsize=(14,8));ax.set_aspect('equal');ax.set_xlim(-.5,20.65);ax.set_ylim(-.5,11.85)
 for name,p,s in boxes:
  col='#777777' if name in ['room_shell','pillars'] else '#a1794e' if name.startswith('table') else '#343a40'
  q=Rectangle((-s[0]/2,-s[1]/2),s[0],s[1],facecolor=col,alpha=.7);q.set_transform(Affine2D().rotate(p[5]).translate(p[0],p[1])+ax.transData);ax.add_patch(q)
 xx,yy=zip(*(pts+[pts[0]]));ax.plot(xx,yy,color='#bcc1c5',linewidth=18,zorder=0);ax.plot(xx,yy,'w--',linewidth=1)
 s=c['spawn'];ax.add_patch(Circle((s['x'],s['y']),need,color='#35b65a'));ax.text(s['x'],s['y']+.4,'Spawn (8.0, 0.522)',ha='center');ax.set(xlabel='X [m]',ylabel='Y [m]',title='Kookmin track — drawing trace + estimated furniture (not a Gazebo screenshot)');ax.grid(alpha=.15);fig.tight_layout();fig.savefig(R/'docs/top_down_plan.png',dpi=150)
except ImportError:print('matplotlib unavailable; skipped optional plot')
