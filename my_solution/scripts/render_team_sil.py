#!/usr/bin/env python3
"""Offline 2-D playback of SIL truth logs, not a simulator screen recording."""
import argparse,csv,json,math
from pathlib import Path
import cv2,numpy as np
p=argparse.ArgumentParser();p.add_argument('experiment',type=Path);a=p.parse_args();root=a.experiment;run=(root/'current').resolve();w=json.loads((root/'sil/world_used.json').read_text());truth=list(csv.DictReader((root/'sil/truth.csv').open()));data=np.array([[float(r[k]) for k in ['wall_time','x','y','yaw']] for r in truth]);events=[json.loads(x) for x in (run/'events.jsonl').read_text().splitlines()];t0=next((e['time'] for e in events if e['event']=='started'),data[0,0]);end=next((e['time'] for e in events if e['event']=='finished'),data[-1,0]);data=data[(data[:,0]>=t0)&(data[:,0]<=end)];confirmed={e['id']:e['time'] for e in events if e['event']=='target_confirmed'}
width,height=1280,800;scale=52.;ox,oy=65.,735.
def xy(x,y):return int(ox+x*scale),int(oy-y*scale)
base=np.full((height,width,3),245,np.uint8)
for g in w.get('geometry',[]):
 x,y,z=g['center'];sx,sy,sz=g['size'];col=(190,190,190) if g.get('collision',True) else (225,225,225)
 # Furniture above the floor is a scene footprint, not a navigation costmap.
 cv2.rectangle(base,xy(x-sx/2,y+sy/2),xy(x+sx/2,y-sy/2),col,-1)
cv2.putText(base,'TEAM POLICY - CPU SIL - OFFLINE 2D REPLAY',(40,35),cv2.FONT_HERSHEY_SIMPLEX,.8,(20,20,20),2)
cv2.putText(base,'Scene truth for review only; not camera footage or policy input',(40,65),cv2.FONT_HERSHEY_SIMPLEX,.55,(60,60,60),1)
cv2.putText(base,'Gray: scene footprints across heights, not a navigation costmap',(40,125),cv2.FONT_HERSHEY_SIMPLEX,.5,(60,60,60),1)
points=np.array([xy(x,y) for x,y in data[:,1:3]],np.int32);writer=cv2.VideoWriter(str(root/'trajectory_4x.avi'),cv2.VideoWriter_fourcc(*'MJPG'),10,(width,height));last=None
for sec in np.arange(0,max(.1,end-t0),.4):
 i=min(len(data)-1,int(np.searchsorted(data[:,0],t0+sec)));frame=base.copy()
 if i>0:cv2.polylines(frame,[points[:i+1]],False,(200,100,20),2)
 for target in w['targets']:
  u,v=xy(*target['position'][:2]);done=confirmed.get(target['id'],math.inf)<=t0+sec;col=(30,160,40) if done else (0,150,220);cv2.circle(frame,(u,v),7,col,-1);cv2.putText(frame,f"ID {target['id']}"+(" OK" if done else ""),(u+9,v-8),cv2.FONT_HERSHEY_SIMPLEX,.5,col,1)
 _,x,y,yaw=data[i];u,v=xy(x,y);cv2.circle(frame,(u,v),12,(40,60,220),-1);cv2.arrowedLine(frame,(u,v),xy(x+.5*math.cos(yaw),y+.5*math.sin(yaw)),(20,20,20),2)
 cv2.putText(frame,f'Time {sec:.1f}s / {end-t0:.1f}s   Playback 4x',(40,100),cv2.FONT_HERSHEY_SIMPLEX,.6,(30,30,30),1);writer.write(frame);last=frame
writer.release()
if last is not None:cv2.imwrite(str(root/'trajectory_final.png'),last)
print(json.dumps({'frames':int((end-t0)/.4),'mission_seconds':end-t0,'kind':'offline_2d_truth_replay'}))
