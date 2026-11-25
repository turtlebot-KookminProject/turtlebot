"""Read-only first-hit rays for planning; only accepted RGB-D hits write face memory."""
import math
import numpy as np
from osp_tb4.core import VisibilityPlanner
from view_incidence import ViewIncidence
from camera_framing import CAM_Z, decode_band
from furniture_ends import End, EndRecord


def wrap(a): return (a + np.pi) % (2*np.pi) - np.pi


class Faces:
    def __init__(self):
        self.rays = VisibilityPlanner()
        self.normals = ViewIncidence()
        self.seen = set()
        self.valid = False

    def update(self, n, grid):
        g,res,origin = grid
        layer = n.raised
        self.grid = (layer.augment(g,res,origin,key=n.map_version) if layer is not None else g,res,origin)
        self.normals.update(*self.grid,key=(n.map_version, getattr(layer,'version',0)))
        k = n.camera_k
        self.valid = k is not None and bool(n.camera_height_px and n.camera_width_px)
        if self.valid:
            self.size = n.seen_size_m or n.size_min
            self.k = k.copy(); self.height = n.camera_height_px
            self.half = math.atan((min(k[0,2],n.camera_width_px-k[0,2])-6)/k[0,0])
            # Viewpoints must frame both ends of the possible height interval.
            self.near = max(decode_band(z,self.size,self.size,1,k[0,0],k[1,1],k[1,2]-6,self.height-12)[0] for z in (.2,.9))
            self.far = min(n.visibility.max_range,k[0,0]*self.size/22)
            self.rays.max_range = self.far

    def geometry(self, p, viewer):
        vec = np.asarray(viewer)[:2]-p
        d = np.maximum(np.linalg.norm(vec,axis=1),1e-8)
        normals,known = self.normals.normals(p)
        dot = np.sum(normals*vec,axis=1)/d
        normals = normals*np.where(dot<0,-1,1)[:,None]
        ok = known & (abs(dot)>=.5) & (d<=self.far*1.0) & (d<=self.k[0,0]*self.size*abs(dot)/22)
        keys = np.column_stack((np.floor(p/.15),np.rint(np.arctan2(normals[:,1],normals[:,0])/(np.pi/4))%8)).astype(int)
        return d,ok,keys,normals

    def observe(self, p, camera, yaw):
        if not self.valid or not len(p) or camera is None or yaw is None: return
        p=p[(p[:,2]>=.2)&(p[:,2]<=.9),:2]
        d,ok,keys,_=self.geometry(p,camera)
        delta=p-camera; angle=wrap(np.arctan2(delta[:,1],delta[:,0])-yaw)
        ok &= (abs(angle)+np.arctan2(.5*self.size,d)<=self.half)&(d*np.cos(angle)>=self.near)
        self.seen.update(map(tuple,keys[ok]))

    def patches(self, xy):
        if not self.valid:return []
        a,p=self.rays.surfaces(*self.grid,np.asarray(xy)[:2]);d,ok,keys,normals=self.geometry(p,xy)
        out=[];used=set()
        for i in np.flatnonzero(ok & (d>=self.near)):
            key=tuple(keys[i]);
            if key in self.seen or key in used:continue
            used.add(key);out.append((float(a[i]),p[i],normals[i],key,float(d[i])))
        return out

    def best(self, xy):
        patches=self.patches(xy)
        if not patches:return None
        angles=np.array([p[0] for p in patches]);d=np.array([p[4] for p in patches]);margin=np.arctan2(.5*self.size,d)
        angle=wrap(angles[:,None]-angles)
        counts=((abs(angle)+margin<=self.half)&(d*np.cos(angle)>=self.near)).sum(axis=1)
        i=int(np.argmax(counts));return (int(counts[i]),float(angles[i]),patches[i][1]) if counts[i] else None

    def rank(self, candidates, robot):
        best=None
        for xy in candidates:
            hit=self.best(xy)
            if not hit:continue
            count,yaw,patch=hit;score=count/(1+.5*np.linalg.norm(np.asarray(xy)-robot))
            if best is None or score>best[0]:best=(score,xy,yaw,count,patch)
        return best

    def side(self, pose):
        records=[]
        for a,p,n,key,d in self.patches(pose[:2]):
            delta=abs(wrap(a-pose[2]));
            if math.radians(60)-1e-9<=delta<=math.radians(120)+1e-9:
                ident='surf:'+':'.join(str(x) for x in key)
                records.append((delta,EndRecord(ident,End(tuple(p),tuple(n),.55,'surface'))))
        return [r for _,r in sorted(records,key=lambda q:q[0])]
