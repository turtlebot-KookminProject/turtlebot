#!/usr/bin/env python3
"""Reproducible random studio targets with geometry-only feasibility certificates.

Simulator/evaluator input only: no target ID, size, pose or certificate is
published to the autonomy stack. No navigation performance is used in rejection.
"""
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
RES = .08
BOUNDS = [.24, .08, 19.94, 11.13]
CAMERA_Z = .24353


def solids(world,visual=False):
    result = []
    for item in world.get('geometry', []):
        # Collision-disabled windows/trim are still opaque in the renderer.
        if (visual or item.get('collision', True)) and 'size' in item:
            c, s = np.asarray(item['center']), np.asarray(item['size'])
            result.append((item['name'], c-s/2, c+s/2))
    for i, item in enumerate(world.get('walls', [])+world.get('boxes', [])):
        x, y, sx, sy = item
        result.append((f'legacy_{i}', np.array([x-sx/2,y-sy/2,0.]), np.array([x+sx/2,y+sy/2,1.2])))
    return result


def free_space(world):
    x0,y0,x1,y1 = BOUNDS
    rows,cols = int(math.ceil((y1-y0)/RES)),int(math.ceil((x1-x0)/RES))
    yy,xx = np.mgrid[:rows,:cols]; x=x0+(xx+.5)*RES;y=y0+(yy+.5)*RES
    blocked = (x>x1)|(y>y1)
    for _,lo,hi in solids(world):
        if lo[2] < .36 and hi[2] > .02:
            blocked |= (x>=lo[0])&(x<=hi[0])&(y>=lo[1])&(y<=hi[1])
    # Finite room boundaries are also obstacles for robot-centre clearance.
    blocked[[0,-1],:]=True;blocked[:,[0,-1]]=True
    clearance=ndimage.distance_transform_edt(~blocked)*RES
    safe=clearance>.32
    labels,_=ndimage.label(safe)
    sx,sy=world['start'][:2];r,c=int((sy-y0)/RES),int((sx-x0)/RES)
    lab=labels[r,c]
    if lab==0:raise ValueError('Start is not safely traversable')
    return labels==lab,clearance


def ray_clear(world,start,end,owner):
    delta=end-start
    for name,lo,hi in solids(world,visual=True):
        if name==owner:continue
        # Segment/AABB slab test, with support surface slightly inset for noise.
        enter,leave=0.,1.
        for axis in range(3):
            if abs(delta[axis])<1e-9:
                if start[axis]<lo[axis] or start[axis]>hi[axis]:break
            else:
                a=(lo[axis]-start[axis])/delta[axis];b=(hi[axis]-start[axis])/delta[axis]
                enter=max(enter,min(a,b));leave=min(leave,max(a,b))
                if enter>leave:break
        else:
            if enter<.995 and leave>.005:return False
    return True


def marker_embedded(world,target,owner):
    """Reject any black code region buried in an opaque cuboid, including trim."""
    p=np.asarray(target['position']);half=.5*target['size']
    axis=int(abs(math.sin(target['normal_yaw']))>.5);tangent=1-axis
    for name,lo,hi in solids(world,visual=True):
        if name==owner:continue
        if (lo[axis]-.001<=p[axis]<=hi[axis]+.001
                and lo[tangent]<p[tangent]+half and hi[tangent]>p[tangent]-half
                and lo[2]<p[2]+half and hi[2]>p[2]-half):return True
    return False


def rays_clear(start,ends,lo,hi):
    """Batched segment/AABB test, including collision-disabled visual occluders."""
    if not len(lo):return True
    delta=np.asarray(ends)-start
    parallel=np.abs(delta)<1e-10
    with np.errstate(divide='ignore',invalid='ignore'):
        a=(lo[None,:,:]-start)/delta[:,None,:]
        b=(hi[None,:,:]-start)/delta[:,None,:]
    near=np.where(parallel[:,None,:],-np.inf,np.minimum(a,b))
    far=np.where(parallel[:,None,:],np.inf,np.maximum(a,b))
    outside=np.any(parallel[:,None,:]&((start<lo)[None,:,:]|(start>hi)[None,:,:]),axis=2)
    hit=(~outside)&(np.maximum(near.max(axis=2),.005)<=np.minimum(far.min(axis=2),.995))
    return not bool(hit.any())


def certificate(world,target,owner):
    if marker_embedded(world,target,owner):return []
    safe,clearance=free_space(world)
    xy=np.array(target['position'][:2]);normal=np.array([math.cos(target['normal_yaw']),math.sin(target['normal_yaw'])]);right=np.array([-normal[1],normal[0]])
    half=.5*target['size']
    corners=[np.r_[xy+sign*half*right,target['position'][2]+up*half] for sign in (-1,1) for up in (-1,1)]
    samples=np.array([np.r_[xy+u*half*right,target['position'][2]+v*half]
                      for u in np.linspace(-1,1,9) for v in np.linspace(-1,1,9)])
    quiet=[]
    for axis in (0,1):
        for sign in (-1,1):
            uv=np.array([[sign*.60,t] if axis==0 else [t,sign*.60] for t in np.linspace(-.4,.4,5)])
            quiet.append(np.array([np.r_[xy+u*target['size']*right,target['position'][2]+v*target['size']] for u,v in uv]))
    bounds=[(lo,hi) for name,lo,hi in solids(world,visual=True) if name!=owner]
    lo=np.array([v[0] for v in bounds]);hi=np.array([v[1] for v in bounds])
    result=[]
    for distance in (1.1,1.4,1.7,1.85,.8):
        for bearing in (0.,-.30,.30,-.55,.55):
            position=xy+distance*(math.cos(bearing)*normal+math.sin(bearing)*right)
            row,col=int((position[1]-BOUNDS[1])/RES),int((position[0]-BOUNDS[0])/RES)
            if not (0<=row<safe.shape[0] and 0<=col<safe.shape[1] and safe[row,col]):continue
            yaw=math.atan2(xy[1]-position[1],xy[0]-position[0]);forward=np.array([math.cos(yaw),math.sin(yaw)])
            eye=np.r_[position-.0596*forward,CAMERA_Z];side=np.array([-forward[1],forward[0]])
            visible=True
            for corner in corners:
                d=corner-eye;front=np.dot(d[:2],forward)
                if front<=0 or abs(math.atan2(np.dot(d[:2],side),front))>math.radians(42) or abs(math.atan2(d[2],front))>math.radians(30):
                    visible=False;break
            if visible and rays_clear(eye,samples,lo,hi):
                sides=0
                for strip in quiet:
                    d=strip-eye;front=d[:,:2]@forward
                    inside=np.all((front>0)&(np.abs(np.arctan2(d[:,:2]@side,front))<math.radians(42))
                                  &(np.abs(np.arctan2(d[:,2],front))<math.radians(30)))
                    sides+=int(inside and rays_clear(eye,strip,lo,hi))
                if sides<3:continue
                result.append(dict(position=position.tolist(),yaw=yaw,centre_range_m=distance,clearance_m=float(clearance[row,col])))
    return result


def faces(world,kind,size):
    output=[]
    for item in world.get('geometry', []):
        if not item.get('collision',True) or 'size' not in item:continue
        name=item['name'];c=np.asarray(item['center']);s=np.asarray(item['size'])
        if c[2]-s[2]/2>.04 or s[2]<1.4*size+.08:continue
        if kind=='column' and not name.startswith('column_'):continue
        if kind=='wall' and not (name.endswith('_wall') or name.startswith('south_sill_')):continue
        if kind=='box' and not name.startswith('random_box_'):continue
        for axis in (0,1):
            tangent=1-axis
            if s[tangent]<1.4*size+.08:continue
            for sign in (-1,1):output.append((item,axis,sign))
    return output


def add_box(world,rng,index):
    for attempt in range(2000):
        centre=np.array([rng.uniform(.9,19.1),rng.uniform(.8,10.35),.60]);size=np.array([rng.uniform(.70,.95),rng.uniform(.70,.95),1.20])
        lo,hi=centre-size/2,centre+size/2
        if np.linalg.norm(centre[:2]-np.asarray(world['start'][:2]))<1.5:continue
        overlap=False
        for _,a,b in solids(world):
            if np.all(hi+.28>a) and np.all(lo-.28<b):overlap=True;break
        if overlap:continue
        candidate=dict(name=f'random_box_{index}',center=centre.tolist(),size=size.tolist(),color=[.65,.60,.50],collision=True)
        world['geometry'].append(candidate)
        return candidate
    raise RuntimeError('Could not find collision-free random box placement')


def draw_plan(world,path):
    scale=50;im=Image.new('RGB',(1050,660),'white');draw=ImageDraw.Draw(im)
    def pix(x,y):return int(20+x*scale),int(610-y*scale)
    for _,lo,hi in solids(world):
        if lo[2]<.36 and hi[2]>.02:
            x0,y1=pix(lo[0],lo[1]);x1,y0=pix(hi[0],hi[1]);draw.rectangle((x0,y0,x1,y1),fill='#444444')
    for target in world['targets']:
        x,y=pix(*target['position'][:2]);draw.ellipse((x-5,y-5,x+5,y+5),fill='#dc2626')
        draw.text((x+7,y-12),f"{target['id']} / {target['size']*100:.1f}cm",fill='#dc2626')
        witness=target['generation_certificate']['viewpoints'][0]['position'];vx,vy=pix(*witness)
        draw.line((x,y,vx,vy),fill='#0891b2',width=2);draw.ellipse((vx-4,vy-4,vx+4,vy+4),fill='#0891b2')
    x,y=pix(*world['start'][:2]);draw.ellipse((x-7,y-7,x+7,y+7),fill='#16a34a')
    draw.text((20,630),f"Ground truth only | seed {world['randomization']['seed']} | red: marker, cyan: feasible witness",fill='black')
    im.save(path)


def generate(base,seed,profile='mixed',size_range=(.12,.40),marker_sizes=None):
    rng=np.random.default_rng(seed)
    for scene_attempt in range(50):
        world=copy.deepcopy(base)
        world['geometry']=[x for x in world['geometry'] if not (x['name'].startswith('target_') and x['name'].endswith('_board'))]
        world['targets']=[]
        selected=rng.choice(1024,size=3,replace=False)
        ok=True
        for index,mid in enumerate(selected):
            chosen=None
            for attempt in range(600):
                size=float(size_range[0] if profile=='small' else (size_range[1] if profile=='large' else rng.uniform(*size_range)))
                kind=str(rng.choice(['wall','column','box'],p=[.45,.20,.35])) if profile not in ('columns','boxes') else ('column' if profile=='columns' else 'box')
                if profile=='columns':size=float(rng.uniform(size_range[0],max(size_range[0],min(size_range[1],.27))))
                if marker_sizes is not None:size=float(marker_sizes[index])
                if kind=='box' and not any(x['name'].startswith('random_box_') for x in world['geometry']):add_box(world,rng,index)
                choices=faces(world,kind,size)
                if not choices:continue
                item,axis,sign=choices[int(rng.integers(len(choices)))];c=np.asarray(item['center']);s=np.asarray(item['size']);tangent=1-axis
                position=c.copy();position[axis]+=sign*(s[axis]/2+.008)
                extent=s[tangent]/2-.7*size-.04
                position[tangent]+=rng.uniform(-extent,extent)
                low=max(.20,.7*size+.03);high=min(.95,c[2]+s[2]/2-.7*size-.03)
                if high<low:continue
                position[2]=rng.uniform(low,high)
                if any(np.linalg.norm(position[:2]-np.asarray(t['position'][:2]))<.65 for t in world['targets']):continue
                yaw=math.atan2(sign if axis==1 else 0.,sign if axis==0 else 0.)
                target=dict(id=int(mid),position=position.tolist(),normal_yaw=yaw,size=size)
                views=certificate(world,target,item['name'])
                if views:
                    target['generation_certificate']=dict(owner=item['name'],category=kind,viewpoints=views)
                    chosen=target;break
            if chosen is None:ok=False;break
            world['targets'].append(chosen)
        if not ok:continue
        # Every witness is recomputed with all added objects present.
        for target in world['targets']:
            target['generation_certificate']['viewpoints']=certificate(world,target,target['generation_certificate']['owner'])
        if not all(t['generation_certificate']['viewpoints'] for t in world['targets']):continue
        world['randomization']=dict(seed=int(seed),profile=profile,size_range_m=list(size_range),
            pose_distribution='Uniform valid vertical faces of room walls/columns and randomly placed floor-reaching boxes',
            fixed_start=True,scene_rejection_attempts=scene_attempt,
            validation='Geometry/reachability/camera-frustum only; no autonomy performance filtering',
            generator_version=2)
        if marker_sizes is not None:world['randomization']['marker_sizes_m']=list(marker_sizes)
        world['description']=f"Random marker studio seed={seed} profile={profile}; simulator/evaluator only"
        return world
    raise RuntimeError(f'No feasible scene for seed {seed}')


def textures():
    dictionary=cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_ARUCO_ORIGINAL)
    for mid in range(1024):
        path=ROOT/f'assets/marker_{mid}.png'
        if path.exists():continue
        marker=cv2.aruco.drawMarker(dictionary,mid,320)
        marker=cv2.copyMakeBorder(marker,64,64,64,64,cv2.BORDER_CONSTANT,value=255)
        temp=path.with_name(path.stem+'.tmp.png');cv2.imwrite(str(temp),marker);temp.replace(path)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--development',type=int,default=12);parser.add_argument('--holdout',type=int,default=24)
    parser.add_argument('--seed',type=int,default=20261103);args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False);base=json.loads((ROOT/'config/world.json').read_text())
    textures();rng=np.random.default_rng(args.seed);entries=[]
    profiles=['small','small','large','large','columns','columns','boxes','boxes']
    for split,count in [('development',args.development),('holdout',args.holdout),('stress',len(profiles))]:
        directory=args.output/split;directory.mkdir()
        for i in range(count):
            seed=int(rng.integers(0,2**31-1));profile=profiles[i] if split=='stress' else 'mixed'
            world=generate(base,seed,profile);name=f'{split}_{i:03d}';path=directory/(name+'.json')
            path.write_text(json.dumps(world,indent=2));draw_plan(world,directory/(name+'.png'))
            entries.append(dict(case=name,split=split,seed=seed,profile=profile,world=str(path.resolve()),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
            print(name,seed,[(x['id'],round(x['size'],3),x['generation_certificate']['category']) for x in world['targets']],flush=True)
    manifest=dict(generator_version=1,root_seed=args.seed,development_cases=args.development,holdout_cases=args.holdout,stress_cases=len(profiles),
        success_policy=dict(time_limit_sec=600,targets=3,approach_m=2,max_error_m=.10,static_clearance_m=.23),
        commitment='Cases frozen before first simulation. Holdout/stress not used to tune before final candidate freeze.',cases=entries)
    (args.output/'manifest.json').write_text(json.dumps(manifest,indent=2))


if __name__=='__main__':main()
