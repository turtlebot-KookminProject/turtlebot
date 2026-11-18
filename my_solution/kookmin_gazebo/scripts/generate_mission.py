#!/usr/bin/env python3
"""Training-only targets, rendered as exact ArUco cell geometry (no texture paths).
The original photographed studio world is not modified. Ground truth is for scoring only.
"""
import argparse,json,math,random
from pathlib import Path
import xml.etree.ElementTree as E
import cv2
import numpy as np
ROOT=Path(__file__).resolve().parents[1]

def tag(parent,element,text=None,**attrs):
 e=E.SubElement(parent,element,attrs)
 if text is not None:e.text=str(text)
 return e

def box(parent,name,pose,size,color,collision=True):
 for kind in ['visual','collision'] if collision else ['visual']:
  e=tag(parent,kind,name=name+'_'+kind);tag(e,'pose',' '.join(map(str,pose)));tag(tag(tag(e,'geometry'),'box'),'size',' '.join(map(str,size)))
  if kind=='visual':
   mat=tag(e,'material');tag(mat,'ambient',color);tag(mat,'diffuse',color)

def add_target(world,mid,x,y,yaw,size,height=.4):
 m=tag(world,'model',name=f'training_target_{mid}');tag(m,'static','true');tag(m,'pose',f'{x} {y} 0 0 0 {yaw}');link=tag(m,'link',name='support')
 paper=size*9/7
 box(link,'floor_connected_support',[0,0,.4,0,0,0],[.08,max(.5,paper+.04),.8],'.8 .8 .8 1')
 box(link,'paper',[.041,0,height,0,0,0],[.002,paper,paper],'1 1 1 1',False)
 d=cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_ARUCO_ORIGINAL)
 image=cv2.aruco.generateImageMarker(d,mid,700) if hasattr(cv2.aruco,'generateImageMarker') else cv2.aruco.drawMarker(d,mid,700)
 padded=cv2.copyMakeBorder(image,100,100,100,100,cv2.BORDER_CONSTANT,value=255)
 out=ROOT/'models/aruco';out.mkdir(parents=True,exist_ok=True);cv2.imwrite(str(out/f'id_{mid}.png'),padded)
 cells=cv2.resize(image,(7,7),interpolation=cv2.INTER_NEAREST)
 for row,col in np.argwhere(cells<128):
  # Local +X is the outward normal, +Y image right, +Z image up.
  box(link,f'cell_{row}_{col}',[.043,(int(col)-3)*size/7,height+(3-int(row))*size/7,0,0,0],[.001,size/7+.00001,size/7+.00001],'0 0 0 1',False)
 return {'id':mid,'x':x+.044*math.cos(yaw),'y':y+.044*math.sin(yaw),'z':height,'yaw':yaw,'marker_size':size}

def build(seed=17):
 rng=random.Random(seed);ids=rng.sample(range(1024),3);size=[.21,.28,.35];rng.shuffle(size)
 tree=E.parse(ROOT/'worlds/kookmin_track.sdf');w=tree.getroot().find('world')
 targets=[add_target(w,mid,*p,s) for mid,p,s in zip(ids,[(13.,.15,math.pi/2),(19.38,9.,math.pi),(2.1,11.05,-math.pi/2)],size)]
 E.indent(tree);tree.write(ROOT/'worlds/kookmin_mission.sdf',encoding='utf-8',xml_declaration=True)
 meta={'training_only':True,'seed':seed,'world':'kookmin_track','spawn':{'x':8.,'y':.522,'z':.02,'yaw':0.},'targets':targets}
 (ROOT/'docs/mission_ground_truth.json').write_text(json.dumps(meta,indent=2)+'\n')
 # Small synthetic room for integration testing; not claimed to reproduce the venue.
 tree=E.parse(ROOT/'worlds/kookmin_track.sdf');w=tree.getroot().find('world')
 for m in list(w.findall('model')):w.remove(m)
 for f in list(w.findall('frame')):w.remove(f)
 m=tag(w,'model',name='synthetic_practice_room');tag(m,'static','true');l=tag(m,'link',name='room')
 box(l,'floor',[3,2.5,-.1,0,0,0],[6,5,.2],'.6 .6 .6 1')
 for i,(x,y,sx,sy) in enumerate([(3,-.075,6.3,.15),(3,5.075,6.3,.15),(-.075,2.5,.15,5),(6.075,2.5,.15,5)]):box(l,f'wall_{i}',[x,y,1,0,0,0],[sx,sy,2],'.85 .85 .85 1')
 for i,(x,y) in enumerate([(3,2.5),(4.3,3.4)]):box(l,f'obstacle_{i}',[x,y,.4,0,0,0],[.5,.65,.8],'.3 .5 .7 1')
 targets=[add_target(w,mid,*p,s) for mid,p,s in zip(ids,[(2.8,1.,math.pi),(4.8,4.8,-math.pi/2),(.2,3.8,0)],size)]
 camera=w.find('gui/plugin/camera_pose')
 if camera is not None:camera.text='3 2.5 8 0 1.570796 1.570796'
 E.indent(tree);tree.write(ROOT/'worlds/osp_practice.sdf',encoding='utf-8',xml_declaration=True)
 (ROOT/'docs/practice_ground_truth.json').write_text(json.dumps({'training_only':True,'seed':seed,'spawn':{'x':1.,'y':1.,'z':.02,'yaw':0.},'targets':targets},indent=2)+'\n')
 print('Generated studio mission + synthetic practice worlds; randomized training IDs:',ids)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=17);build(p.parse_args().seed)
