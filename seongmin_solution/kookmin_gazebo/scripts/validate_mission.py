#!/usr/bin/env python3
"""Check training supports are floor-connected and outside other collision bodies.
AABB checks are conservative; target boards use cardinal yaw angles.
"""
from pathlib import Path
import math,xml.etree.ElementTree as E
ROOT=Path(__file__).resolve().parents[1]
def pose(e):return list(map(float,e.findtext('pose','0 0 0 0 0 0').split()))
def bounds(model,collision):
 p=pose(model);q=pose(collision);sx,sy,sz=map(float,collision.findtext('geometry/box/size').split());a=p[5];b=a+q[5]
 x=p[0]+math.cos(a)*q[0]-math.sin(a)*q[1];y=p[1]+math.sin(a)*q[0]+math.cos(a)*q[1];z=p[2]+q[2]
 dx=abs(math.cos(b))*sx/2+abs(math.sin(b))*sy/2;dy=abs(math.sin(b))*sx/2+abs(math.cos(b))*sy/2
 return [x-dx,y-dy,z-sz/2,x+dx,y+dy,z+sz/2]
for file in ['kookmin_mission.sdf','osp_practice.sdf']:
 w=E.parse(ROOT/'worlds'/file).getroot().find('world');targets=[];others=[]
 for m in w.findall('model'):
  for co in m.findall('.//collision'):
   a=bounds(m,co)
   if m.get('name').startswith('training_target_'):targets.append((m.get('name'),a))
   else:others.append((m.get('name')+'/'+co.get('name'),a))
 assert len(targets)==3
 for name,a in targets:
  assert abs(a[2])<1e-6,(name,'support does not reach floor')
  for other,b in others:
   overlap=[min(a[k+3],b[k+3])-max(a[k],b[k]) for k in range(3)]
   assert not all(v>1e-5 for v in overlap),(file,name,other,overlap)
 print(file,': 3 floor-connected target supports, no obstacle overlap')
