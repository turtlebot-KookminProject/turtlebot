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


def navigation_mask(grid,resolution,robot_cell,radius):
    """Inflate unknown/occupied; allow a short safe escape from margin-only pinch.

    Never relax the physical radius (radius - 7cm, minimum 25cm). Only the
    connected path from the current pose to a full-margin cell is added.
    """
    free=(grid>=0)&(grid<=25)
    clearance=ndimage.distance_transform_edt(np.pad(free,1))[1:-1,1:-1]*resolution
    safe=free&(clearance>=radius);rr,cc=robot_cell
    if not (0<=rr<grid.shape[0] and 0<=cc<grid.shape[1]):return safe
    if safe[rr,cc]:return safe
    physical=max(.25,radius-.07)
    if clearance[rr,cc]<physical:return safe
    queue=deque([(rr,cc)]);parents={(rr,cc):None};end=None
    while queue:
        r,c=queue.popleft()
        if safe[r,c]:end=(r,c);break
        for dr,dc in [(-1,0),(1,0),(0,-1),(0,1)]:
            nr,nc=r+dr,c+dc
            if (0<=nr<grid.shape[0] and 0<=nc<grid.shape[1] and
                (nr,nc) not in parents and math.hypot(nr-rr,nc-cc)*resolution<=.4 and
                free[nr,nc] and clearance[nr,nc]>=physical):
                parents[nr,nc]=(r,c);queue.append((nr,nc))
    while end is not None:
        safe[end]=True;end=parents[end]
    return safe


class TravelHistory:
    """Store measured travel in stable map-frame cells, independent of raster origin."""

    def __init__(self, spacing=.25):
        self.spacing = spacing
        self.counts = {}
        self.last = None
        self.distance = 0.
        self.revisited_distance = 0.

    def update(self, x, y):
        point = (x, y)
        key = tuple(math.floor(v/self.spacing) for v in point)
        if self.last is None:
            self.counts[key] = 1
        else:
            previous, previous_key = self.last
            distance = math.dist(previous, point)
            if distance > 1.:
                # A discontinuous localization correction is not travel.
                self.counts.setdefault(key, 1)
            elif distance >= .035:
                self.distance += distance
                if key != previous_key:
                    self.counts[key] = self.counts.get(key, 0) + 1
                if self.counts.get(key, 0) > 1:
                    self.revisited_distance += distance
            else:
                return
        self.last = point, key

    def multipliers(self, shape, origin, resolution, weight):
        if weight <= 0. or not self.counts:
            return None
        rows, cols = np.indices(shape)
        x = (cols+.5)*resolution
        y = (rows+.5)*resolution
        ox, oy, yaw = origin
        c, s = math.cos(yaw), math.sin(yaw)
        keys = np.stack((np.floor((ox+c*x-s*y)/self.spacing),
                         np.floor((oy+s*x+c*y)/self.spacing)), axis=-1).astype(int)
        unique, inverse = np.unique(keys.reshape(-1, 2), axis=0, return_inverse=True)
        counts = np.asarray([self.counts.get(tuple(k), 0) for k in unique])
        heat = np.minimum(counts[inverse].reshape(shape), 3)/3.
        return 1. + weight * ndimage.gaussian_filter(heat, max(1., .10/resolution))


def grid_travel_distances(safe,start,resolution,*,with_predecessors=False,multipliers=None):
    """Four-connected geodesic distances, using compiled sparse Dijkstra."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import dijkstra
    ids=np.arange(safe.size).reshape(safe.shape)
    horizontal=safe[:,:-1]&safe[:,1:];vertical=safe[:-1,:]&safe[1:,:]
    src=np.r_[ids[:,:-1][horizontal],ids[:-1,:][vertical]]
    dst=np.r_[ids[:,1:][horizontal],ids[1:,:][vertical]]
    weights = np.full(len(src), resolution, dtype=float)
    if multipliers is not None:
        cost = np.asarray(multipliers).ravel()
        weights *= .5 * (cost[src] + cost[dst])
    graph=csr_matrix((weights,(src,dst)),shape=(safe.size,safe.size))
    result = dijkstra(graph, directed=False, indices=int(ids[start]),
                      return_predecessors=with_predecessors)
    if with_predecessors:
        distances, predecessors = result
        return distances.reshape(safe.shape), predecessors
    return result.reshape(safe.shape)


def frontier_goals(grid, resolution, origin, robot_xy, radius=.28, min_cells=4, multipliers=None):
    """Reachable stand-off goals only; unknown and occupied are both non-traversable.

    Group free/unknown boundaries, then select a safe known-free stand-off point.
    Distances are computed over reachable cells, never through a wall.
    """
    grid=np.asarray(grid);free=(grid>=0)&(grid<=25);unknown=grid<0
    clearance=ndimage.distance_transform_edt(np.pad(free,1))[1:-1,1:-1]*resolution
    rr,cc=world_to_cell(*robot_xy,origin,resolution)
    safe=navigation_mask(grid,resolution,(rr,cc),radius)
    if not (0<=rr<grid.shape[0] and 0<=cc<grid.shape[1]) or not safe[rr,cc]:return []
    distance=grid_travel_distances(safe,(rr,cc),resolution,multipliers=multipliers);reachable=np.isfinite(distance)
    boundary=free & ndimage.binary_dilation(unknown)
    labels,n=ndimage.label(boundary)
    result=[]
    # Sparse LiDAR fringes produce thousands of tiny components. Avoid scanning
    # the entire grid for every label, and run each distance transform only in
    # the component's bounding box plus the maximum candidate stand-off range.
    sizes=np.bincount(labels.ravel())
    bounds=ndimage.find_objects(labels)
    max_near=max(.8,radius*2.5)
    margin=math.ceil(max_near/resolution)+1
    for label,box in enumerate(bounds,1):
        if box is None or sizes[label]<min_cells:continue
        rows,cols=box
        r0=max(0,rows.start-margin);r1=min(grid.shape[0],rows.stop+margin)
        c0=max(0,cols.start-margin);c1=min(grid.shape[1],cols.stop+margin)
        local_labels=labels[r0:r1,c0:c1]
        cells=np.argwhere(local_labels==label)
        near=ndimage.distance_transform_edt(local_labels!=label)*resolution
        local_distance=distance[r0:r1,c0:c1]
        candidates=np.argwhere(reachable[r0:r1,c0:c1] & (near<=max_near) & (near>=radius*.8))
        if not len(candidates):continue
        costs=local_distance[candidates[:,0],candidates[:,1]]+3*near[candidates[:,0],candidates[:,1]]
        lr,lc=candidates[np.argmin(costs)];r,c=lr+r0,lc+c0
        x,y=cell_to_world(r,c,origin,resolution)
        fr,fc=cells.mean(axis=0)+[r0,c0];fx,fy=cell_to_world(fr,fc,origin,resolution)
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
    rr,cc=world_to_cell(*robot_xy,origin,resolution)
    safe=navigation_mask(a,resolution,(rr,cc),radius)
    if not (0<=rr<a.shape[0] and 0<=cc<a.shape[1]) or not safe[rr,cc]:return []
    distances=grid_travel_distances(safe,(rr,cc),resolution);reachable=np.isfinite(distances)
    occupied=a>=65
    if not occupied.any():return []
    surface_distance,indices=ndimage.distance_transform_edt(~occupied,return_indices=True)
    step=max(1,int(spacing/resolution));result=[]
    for r in range(step//2,a.shape[0],step):
        for c in range(step//2,a.shape[1],step):
            distance=surface_distance[r,c]*resolution
            if not reachable[r,c] or not (.45<distance<1.8):continue
            x,y=cell_to_world(r,c,origin,resolution);sr,sc=indices[:,r,c];sx,sy=cell_to_world(sr,sc,origin,resolution)
            d=float(distances[r,c])
            result.append({'x':x,'y':y,'yaw':math.atan2(sy-y,sx-x),'distance':d,'score':1/(1+d),'gain':0})
    return sorted(result,key=lambda p:p['score'],reverse=True)


class LandmarkTrack:
    """Robust close-view estimate with conservative uncertainty and recovery.

    Repeated frames share SLAM error: covariance has a range-dependent floor
    and is never divided by the frame count. Reinitialization requires a
    persistent, mutually consistent set of closer observations, not one jump.
    """
    def __init__(self):
        self.samples=deque(maxlen=30)
        self.rejected=deque(maxlen=12)
        self.generation=0
        self.last_reset=False

    def __len__(self):return len(self.samples)

    @property
    def point(self):return np.median(np.array([p for p,_ in self.samples]),axis=0)

    @property
    def covariance(self):
        if not self.samples:return np.eye(3)
        points=np.array([p for p,_ in self.samples]);delta=points-self.point
        # Robust empirical scatter + common pose/depth uncertainty floor.
        scatter=(delta.T@delta)/max(1,len(points))
        sigma=.05+.015*min(d for _,d in self.samples)**2
        return scatter+np.eye(3)*sigma**2

    def observe(self,point,distance,stamp=None):
        self.last_reset=False
        point=np.asarray(point,dtype=float)
        if point.shape!=(3,) or not np.all(np.isfinite(point)) or not math.isfinite(distance) or distance<=0:return False
        if self.samples:
            best=min(d for _,d in self.samples)
            # Never replace close measurements with a farther inconsistent view.
            if distance>best*1.25:return False
            delta=point-self.point
            noise=np.eye(3)*(.05+.015*distance**2)**2
            mahalanobis=float(delta@np.linalg.solve(self.covariance+noise,delta))
            if np.linalg.norm(delta)>.5 or mahalanobis>11.345:
                if stamp is None or not math.isfinite(stamp):return False
                if self.rejected and (stamp<=self.rejected[-1][2] or
                    stamp-self.rejected[-1][2]>1. or np.linalg.norm(point-self.rejected[-1][0])>.12):
                    self.rejected.clear()
                self.rejected.append((point.copy(),float(distance),float(stamp)))
                if len(self.rejected)<5 or stamp-self.rejected[0][2]<.8:return False
                # Several seconds at the same inconsistent location should not
                # poison a track forever. Preserve evidence through generation.
                self.samples=deque(((p,d) for p,d,_ in self.rejected),maxlen=30)
                self.rejected.clear();self.generation+=1;self.last_reset=True
                return True
        self.rejected.clear()
        self.samples.append((point.copy(),float(distance)))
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


def reliable_marker_hint(marker):
    """A repeated low-uncertainty cue is a revisit hint, never confirmation."""
    cov=np.asarray(marker.get('covariance',[]),dtype=float)
    return bool(marker.get('observations',0)>=3 and cov.shape==(3,3) and
                np.all(np.isfinite(cov)) and np.all(np.linalg.eigvalsh(cov)>=0.) and np.trace(cov)<=.5)
