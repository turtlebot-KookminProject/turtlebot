"""ROS-independent geometry, frontier selection, and portable result files."""
from collections import deque
import json
import math
from pathlib import Path
import numpy as np
from scipy import ndimage


def rotation(q):
    x,y,z,w = q
    n=math.sqrt(x*x+y*y+z*z+w*w)
    if n<1e-12: raise ValueError('Invalid quaternion')
    x,y,z,w=x/n,y/n,z/n,w/n
    return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
                     [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
                     [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])


def transform_point(point, translation, quaternion):
    return rotation(quaternion) @ np.asarray(point) + np.asarray(translation)


def world_to_cell(x,y,origin,resolution):
    ox,oy,yaw=origin;dx=x-ox;dy=y-oy
    return (math.floor((-math.sin(yaw)*dx+math.cos(yaw)*dy)/resolution),
            math.floor((math.cos(yaw)*dx+math.sin(yaw)*dy)/resolution))


def cell_to_world(row,col,origin,resolution):
    ox,oy,yaw=origin;x=(col+.5)*resolution;y=(row+.5)*resolution
    return ox+math.cos(yaw)*x-math.sin(yaw)*y, oy+math.sin(yaw)*x+math.cos(yaw)*y


def frontier_goals(grid, resolution, origin, robot_xy, radius=.28, min_cells=4):
    """Reachable stand-off goals only; unknown and occupied are both non-traversable.

    Group free/unknown boundaries, then select a safe known-free stand-off point.
    Distances are computed over reachable cells, never through a wall.
    """
    grid=np.asarray(grid);free=(grid>=0)&(grid<=25);unknown=grid<0
    clearance=ndimage.distance_transform_edt(np.pad(free,1))[1:-1,1:-1]*resolution
    safe=free & (clearance>=radius)
    rr,cc=world_to_cell(*robot_xy,origin,resolution)
    if not (0<=rr<grid.shape[0] and 0<=cc<grid.shape[1]) or not safe[rr,cc]:return []
    reachable=np.zeros_like(safe);distance=np.full(grid.shape,np.inf);reachable[rr,cc]=True;distance[rr,cc]=0
    queue=deque([(rr,cc)])
    for_pop=[(-1,0),(1,0),(0,-1),(0,1)]
    while queue:
        r,c=queue.popleft()
        for dr,dc in for_pop:
            nr,nc=r+dr,c+dc
            if 0<=nr<grid.shape[0] and 0<=nc<grid.shape[1] and safe[nr,nc] and not reachable[nr,nc]:
                reachable[nr,nc]=True;distance[nr,nc]=distance[r,c]+resolution;queue.append((nr,nc))
    boundary=free & ndimage.binary_dilation(unknown)
    labels,n=ndimage.label(boundary)
    result=[]
    for label in range(1,n+1):
        cells=np.argwhere(labels==label)
        if len(cells)<min_cells:continue
        near=ndimage.distance_transform_edt(labels!=label)*resolution
        candidates=np.argwhere(reachable & (near<=max(.8,radius*2.5)) & (near>=radius*.8))
        if not len(candidates):continue
        # Favor progress towards the frontier and a short navigable path.
        costs=distance[candidates[:,0],candidates[:,1]]+3*near[candidates[:,0],candidates[:,1]]
        r,c=candidates[np.argmin(costs)];x,y=cell_to_world(r,c,origin,resolution)
        fr,fc=cells.mean(axis=0);fx,fy=cell_to_world(fr,fc,origin,resolution)
        result.append({'x':x,'y':y,'yaw':math.atan2(fy-y,fx-x),'gain':len(cells),
                       'distance':float(distance[r,c]),'score':len(cells)**.5/(1+distance[r,c])})
    return sorted(result,key=lambda p:p['score'],reverse=True)


def depth_point(depth, corners, K, min_depth=.15, max_depth=8.):
    """Use registered, rectified depth inside a shrunken marker polygon. No size prior."""
    import cv2
    poly=np.asarray(corners,dtype=float).reshape(4,2);u,v=poly.mean(axis=0)
    poly=np.round((poly-[u,v])*.5+[u,v]).astype(np.int32)
    mask=np.zeros(depth.shape,dtype=np.uint8);cv2.fillConvexPoly(mask,poly,1)
    values=depth[(mask>0)&np.isfinite(depth)&(depth>min_depth)&(depth<max_depth)]
    if len(values)<9:return None
    z=float(np.median(values))
    if float(np.median(np.abs(values-z)))>.08:return None
    fx,fy,cx,cy=K[0,0],K[1,1],K[0,2],K[1,2]
    if fx<=0 or fy<=0:return None
    return np.array([(u-cx)*z/fx,(v-cy)*z/fy,z])


def save_grid(directory, grid, resolution, origin):
    """ROS map-server trinary convention. Flip image rows, preserve YAML origin."""
    import yaml
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    a=np.asarray(grid);pixels=np.full(a.shape,205,np.uint8);pixels[(a>=0)&(a<=25)]=254;pixels[a>=65]=0
    # Non-binary uncertain occupancy remains unknown in trinary output.
    pgm=f'P5\n{a.shape[1]} {a.shape[0]}\n255\n'.encode()+np.flipud(pixels).tobytes()
    (directory/'map.pgm.tmp').write_bytes(pgm);(directory/'map.pgm.tmp').replace(directory/'map.pgm')
    info={'image':'map.pgm','mode':'trinary','resolution':float(resolution),
          'origin':list(map(float,origin)),'negate':0,'occupied_thresh':.65,'free_thresh':.196}
    (directory/'map.yaml.tmp').write_text(yaml.safe_dump(info,sort_keys=False));(directory/'map.yaml.tmp').replace(directory/'map.yaml')


def atomic_json(path, value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp');temp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');temp.replace(path)


def inspection_goals(grid,resolution,origin,robot_xy,radius=.28,spacing=.8):
    """Fallback camera inspection viewpoints from observed map only, not target truth.

    LiDAR may map a whole room from one pose while the camera cannot see its targets.
    Sample known safe cells within 2 m of an observed surface and inspect from there.
    """
    a=np.asarray(grid);free=(a>=0)&(a<=25)
    safe=ndimage.distance_transform_edt(np.pad(free,1))[1:-1,1:-1]*resolution>=radius
    rr,cc=world_to_cell(*robot_xy,origin,resolution)
    if not (0<=rr<a.shape[0] and 0<=cc<a.shape[1]) or not safe[rr,cc]:return []
    labels,_=ndimage.label(safe);reachable=labels==labels[rr,cc]
    occupied=a>=65
    if not occupied.any():return []
    surface_distance,indices=ndimage.distance_transform_edt(~occupied,return_indices=True)
    step=max(1,int(spacing/resolution));result=[]
    for r in range(step//2,a.shape[0],step):
        for c in range(step//2,a.shape[1],step):
            distance=surface_distance[r,c]*resolution
            if not reachable[r,c] or not (.45<distance<1.8):continue
            x,y=cell_to_world(r,c,origin,resolution);sr,sc=indices[:,r,c];sx,sy=cell_to_world(sr,sc,origin,resolution)
            d=math.hypot(x-robot_xy[0],y-robot_xy[1])
            result.append({'x':x,'y':y,'yaw':math.atan2(sy-y,sx-x),'distance':d,'score':1/(1+d),'gain':0})
    return sorted(result,key=lambda p:p['score'],reverse=True)


class LandmarkTrack:
    """Reject jumps; prefer the closest consistent views over biased distant views."""
    def __init__(self):self.samples=deque(maxlen=30)

    def __len__(self):return len(self.samples)

    @property
    def point(self):return np.median(np.array([p for p,_ in self.samples]),axis=0)

    def observe(self,point,distance):
        point=np.asarray(point,dtype=float)
        if not np.all(np.isfinite(point)) or not math.isfinite(distance) or distance<=0:return False
        if self.samples and np.linalg.norm(self.point-point)>.5:return False
        if self.samples and distance>min(d for _,d in self.samples)*1.25:return False
        self.samples.append((point,float(distance)))
        best=min(d for _,d in self.samples)
        self.samples=deque(((p,d) for p,d in self.samples if d<=best*1.25),maxlen=30)
        return True


class NavigationProgress:
    """Use remaining-path improvement, rather than a fixed total goal deadline.

    All timestamps come from the caller's ROS clock (simulation or real time).
    The mission deadline remains independent wall time.
    """
    def __init__(self, now, minimum_progress=.1):
        self.best_distance=math.inf
        self.last_progress=now
        self.minimum_progress=minimum_progress

    def update(self, distance, now):
        if math.isfinite(distance) and distance>=0 and self.best_distance-distance>=self.minimum_progress:
            self.best_distance=distance
            self.last_progress=now

    def stalled(self, now, timeout):
        return now-self.last_progress>timeout
