"""CPU pinhole renderer. Rays are parameterised by optical z, not range."""
import numpy as np
import cv2
from scipy.spatial.transform import Rotation
import xml.etree.ElementTree as ET

K=np.array([[509.276,0,319.799],[0,509.276,193.784],[0,0,1.]])

def urdf_frames(text):
    root=ET.fromstring(text); edges={}; movable=[]
    for j in root.findall('joint'):
        o=j.find('origin'); T=np.eye(4)
        if o is not None:
            T[:3,3]=np.fromstring(o.get('xyz','0 0 0'),sep=' ')
            T[:3,:3]=Rotation.from_euler('xyz',np.fromstring(o.get('rpy','0 0 0'),sep=' ')).as_matrix()
        edges[j.find('child').get('link')]=(j.find('parent').get('link'),T)
        if j.get('type')!='fixed': movable.append(j.get('name'))
    def lookup(name):
        if name=='base_link':return np.eye(4)
        parent,T=edges[name];return lookup(parent)@T
    return lookup,movable

def pose_matrix(p):
    T=np.eye(4);T[:3,:3]=Rotation.from_euler('z',p[2]).as_matrix();T[:2,3]=p[:2];return T

class Scene:
    def __init__(self,world):
        self.world=world;g=world['geometry'];self.names=[b['name'] for b in g]
        c=np.array([b['center'] for b in g]);s=np.array([b['size'] for b in g]);self.lo=c-s/2;self.hi=c+s/2
        self.colors=np.array([b.get('color',[.5]*3)[::-1] for b in g])*255
        self.solid=np.array([b.get('collision',True) for b in g])&(self.lo[:,2]<.35)&(self.hi[:,2]>.001)
        # Field replica (make_field_world.py): LiDAR-transparent glass and planar mirrors.
        transparent=set(world.get('lidar_transparent',[]))
        self.lidar_ok=np.array([b['name'] not in transparent for b in g])
        self.mirrors=world.get('lidar_mirrors',[])
        # Optional field decode limit (fake_tb4 --marker-min-edge-px): a marker whose projected edge
        # (narrower of top/bottom) is below this many px is drawn as a blank plate. 0 = off.
        self.min_edge_px=0.
        self.markers=[];dic=cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_ARUCO_ORIGINAL)
        for t in world['targets']:
            im=np.full((420,420),255,np.uint8)
            if hasattr(cv2.aruco,'generateImageMarker'): code=cv2.aruco.generateImageMarker(dic,t['id'],280)
            else: code=cv2.aruco.drawMarker(dic,t['id'],280)
            im[70:350,70:350]=code;self.markers.append((t,im))
        y,x=np.mgrid[:90,:160];self.rays=np.stack(((x*4+1.5-K[0,2])/K[0,0],(y*4+1.5-K[1,2])/K[1,1],np.ones_like(x)),axis=-1).reshape(-1,3)
        y,x=np.mgrid[:360,:640];self.full=np.stack(((x-K[0,2])/K[0,0],(y-K[1,2])/K[1,1],np.ones_like(x)),axis=-1)
    def collision(self,p):
        q=np.clip(p[:2],self.lo[:,:2],self.hi[:,:2]);d=np.linalg.norm(q-p[:2],axis=1)
        ids=np.flatnonzero(self.solid&(d<.175));return self.names[ids[0]] if len(ids) else None
    def ranges(self,origin,directions,mask=None):
        lo=self.lo if mask is None else self.lo[mask];hi=self.hi if mask is None else self.hi[mask]
        inv=1/np.where(np.abs(directions)<1e-12,1e-12,directions)
        a=(lo[None,:,:]-origin)*inv[:,None,:];b=(hi[None,:,:]-origin)*inv[:,None,:]
        near=np.minimum(a,b).max(2);far=np.maximum(a,b).min(2)
        return np.where((far>=np.maximum(near,0)),np.maximum(near,0),np.inf).min(1)
    def ranges_after(self,origin,directions,tmin,mask):
        """First box entered at distance >= tmin (per ray); boxes straddling tmin are skipped."""
        lo=self.lo[mask];hi=self.hi[mask]
        inv=1/np.where(np.abs(directions)<1e-12,1e-12,directions)
        a=(lo[None,:,:]-origin)*inv[:,None,:];b=(hi[None,:,:]-origin)*inv[:,None,:]
        near=np.minimum(a,b).max(2);far=np.maximum(a,b).min(2);tm=tmin[:,None]
        return np.where((far>=near)&(near>=tm),near,np.inf).min(1)
    def lidar(self,origin,directions,mask):
        """LiDAR ranges with transparent boxes removed and one specular bounce per mirror."""
        mask=mask&self.lidar_ok
        r=self.ranges(origin,directions,mask)
        for m in self.mirrors:
            ax=m['axis'];o=origin[ax];d=directions[:,ax]
            with np.errstate(divide='ignore',invalid='ignore'):t=(m['value']-o)/d
            hit=origin[None,:]+t[:,None]*directions;other=1-ax
            ok=(t>0)&np.isfinite(t)&(t<=r+.03)&(hit[:,other]>=m['span'][0])&(hit[:,other]<=m['span'][1])&(hit[:,2]>=m['z'][0])&(hit[:,2]<=m['z'][1])
            if not ok.any():continue
            vo=origin.copy();vo[ax]=2*m['value']-o;vd=directions[ok].copy();vd[:,ax]*=-1
            # boxes on the mirror plane (the wall behind it) are skipped by ranges_after
            r[ok]=self.ranges_after(vo,vd,t[ok]+.01,mask)
        return r
    def render(self,T):
        o=T[:3,3];R=T[:3,:3];d=self.rays@R.T
        with np.errstate(divide='ignore',invalid='ignore'):
            floor=-o[2]/d[:,2];ceiling=(3.2-o[2])/d[:,2]
        depth=np.where(floor>0,floor,np.where(ceiling>0,ceiling,np.inf));rgb=np.tile([135.,135.,135.],(len(d),1));rgb[ceiling>0]=[190,190,190]
        inv=1/np.where(np.abs(d)<1e-12,1e-12,d)
        # Per-box broad-phase camera projection avoids the large rays x boxes tensor.
        for i,(lo,hi) in enumerate(zip(self.lo,self.hi)):
            corners=np.array([[x,y,z] for x in (lo[0],hi[0]) for y in (lo[1],hi[1]) for z in (lo[2],hi[2])]);cam=(corners-o)@R
            if cam[:,2].max()<=0:continue
            if cam[:,2].min()>.02:
                uv=cam[:,:2]/cam[:,2,None];uv=uv*np.array([K[0,0],K[1,1]])+K[:2,2]
                x0,y0=np.maximum(np.floor((uv.min(0)-2)/4),[0,0]).astype(int);x1,y1=np.minimum(np.ceil((uv.max(0)+2)/4),[160,90]).astype(int)
                if x0>=x1 or y0>=y1:continue
                yy,xx=np.mgrid[y0:y1,x0:x1];ix=(yy*160+xx).ravel()
            else:ix=np.arange(len(d))
            a=(lo-o)*inv[ix];b=(hi-o)*inv[ix];near=np.minimum(a,b);tn=near.max(1);tf=np.maximum(a,b).min(1);hit=(tf>=np.maximum(tn,0))&(tn>0)&(tn<depth[ix]);idx=ix[hit]
            depth[idx]=tn[hit];axes=near[hit].argmax(1);rgb[idx]=self.colors[i]*np.choose(axes,[.82,.70,1.])[:,None]
        depth=cv2.resize(depth.reshape(90,160).astype(np.float32),(640,360),interpolation=cv2.INTER_NEAREST)
        rgb=cv2.resize(rgb.reshape(90,160,3).astype(np.uint8),(640,360),interpolation=cv2.INTER_NEAREST)
        for t,im in self.markers:
            n=np.array([np.cos(t['normal_yaw']),np.sin(t['normal_yaw']),0]);p=np.array(t['position'])+.002*n
            if np.dot(o-p,n)<=0:continue
            right=np.array([-n[1],n[0],0]);up=np.array([0,0,1]);h=.75*t['size']
            pts=np.array([p-h*right+h*up,p+h*right+h*up,p+h*right-h*up,p-h*right-h*up]);c=(pts-o)@R
            if c[:,2].min()<=.05:continue
            uv=(c[:,:2]/c[:,2,None])*[K[0,0],K[1,1]]+K[:2,2]
            if uv[:,0].max()<0 or uv[:,0].min()>639 or uv[:,1].max()<0 or uv[:,1].min()>359:continue
            blank=self.min_edge_px>0 and min(np.linalg.norm(uv[1]-uv[0]),np.linalg.norm(uv[2]-uv[3]))/1.5<self.min_edge_px
            H=cv2.getPerspectiveTransform(np.array([[0,0],[419,0],[419,419],[0,419]],np.float32),uv.astype(np.float32))
            warped=cv2.warpPerspective(np.full_like(im,255) if blank else im,H,(640,360),flags=cv2.INTER_NEAREST,borderValue=255)
            mask=cv2.warpPerspective(np.full_like(im,255),H,(640,360),flags=cv2.INTER_NEAREST)>0
            den=self.full@(R.T@n);z=np.dot(p-o,n)/np.where(abs(den)<1e-10,1e-10,den)
            # Refine occlusion at full resolution for plate pixels, including thin objects.
            ys,xs=np.nonzero(mask);rays=self.full[ys,xs]@R.T
            # Only boxes intersecting the camera-to-plate frustum AABB can occlude.
            frustum=np.vstack((o,pts));low=frustum.min(0)-.001;high=frustum.max(0)+.001
            candidates=np.all(self.hi>=low,axis=1)&np.all(self.lo<=high,axis=1)
            exact=self.ranges(o,rays,candidates) if candidates.any() else np.full(len(rays),np.inf)
            visible=(z[ys,xs]>0)&(z[ys,xs]<=exact+.0005)
            ys=ys[visible];xs=xs[visible];rgb[ys,xs]=warped[ys,xs,None];depth[ys,xs]=z[ys,xs]
        depth=np.where((depth>=.2)&(depth<=10),np.rint(depth*1000),0).astype(np.uint16)
        return rgb,depth
