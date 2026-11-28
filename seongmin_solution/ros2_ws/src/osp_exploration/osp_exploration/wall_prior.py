"""Wall-only prior registration and fusion; never imports historical furniture/free space.

FFT coarse registration + trimmed ICP follows the approach evaluated in the
team's prior_room.py. The live SLAM frame remains the mission start frame.
"""
import math
from pathlib import Path
import cv2,numpy as np,yaml
from scipy.spatial import cKDTree
from .core import cell_to_world,world_to_cell


def thin(points,cell=.1):
    points=np.asarray(points,float)
    if not len(points):return points.reshape(0,2)
    keys=np.unique(np.floor(points/cell).astype(int),axis=0)
    return (keys+.5)*cell


def grid_points(grid,res,origin):
    r,c=np.nonzero(np.asarray(grid)>=65);x=(c+.5)*res;y=(r+.5)*res;a=origin[2]
    return np.c_[origin[0]+np.cos(a)*x-np.sin(a)*y,origin[1]+np.sin(a)*x+np.cos(a)*y]


def long_wall_points(grid,res,origin):
    """Suppress movable boxes using supported straight segments longer than 2m."""
    mask=(np.asarray(grid)>=65).astype(np.uint8);lines=cv2.HoughLinesP(mask*255,1,np.pi/360,threshold=max(15,int(1.2/res)),minLineLength=int(2.1/res),maxLineGap=max(1,int(.15/res)))
    support=np.zeros(mask.shape,np.uint8);directions=[]
    if lines is None:return np.empty((0,2)),0
    for x1,y1,x2,y2 in lines[:,0]:
        cv2.line(support,(int(x1),int(y1)),(int(x2),int(y2)),1,max(2,int(.16/res)))
        directions.append(math.atan2(y2-y1,x2-x1))
    # Two nonparallel supports are needed for observable 2-D translation.
    axes=2 if any(abs(math.sin(a-b))>.7 for a in directions for b in directions) else 1
    return thin(grid_points(np.where(mask&support,100,-1),res,origin)),axes


def rigid(a,b):
    ca=a.mean(0);cb=b.mean(0);u,_,v=np.linalg.svd((a-ca).T@(b-cb));R=v.T@u.T
    if np.linalg.det(R)<0:v[-1]*=-1;R=v.T@u.T
    return R,cb-R@ca


class WallPrior:
    def __init__(self,path):
        p=Path(path);m=yaml.safe_load(p.read_text());im=cv2.imread(str(p.parent/m['image']),0)
        if im is None:raise ValueError('Prior image not readable')
        self.res=float(m['resolution']);self.origin=tuple(m['origin']);self.grid=np.where(np.flipud(im)<80,100,-1).astype(np.int16)
        self.wall_cells=grid_points(self.grid,self.res,self.origin);self.points=thin(self.wall_cells);self.tree=cKDTree(self.points)
        self.polygon=np.asarray(m.get('boundary_polygon',[]),np.float32);self.bounds=np.asarray(m['room_bounds'],float);self.coarse=.12
        low=self.points.min(0)-8;high=self.points.max(0)+8;self.low=low;self.shape=tuple(np.ceil((high-low)[::-1]/self.coarse).astype(int));self.center=(low+high)/2
        self.F=np.fft.rfft2(self.raster(self.points))

    def raster(self,points):
        ids=np.floor((points-self.low)/self.coarse).astype(int);a=np.zeros(self.shape,np.float32);ok=(ids[:,0]>=0)&(ids[:,0]<a.shape[1])&(ids[:,1]>=0)&(ids[:,1]<a.shape[0]);a[ids[ok,1],ids[ok,0]]=1
        return cv2.GaussianBlur(a,(0,0),.8)

    def register(self,points,axes,yaw_hint=None,full_points=None):
        live=thin(points)
        if len(live)<120 or axes<2:return {'ok':False,'reason':'Need 120 supported wall cells and two nonparallel walls','wall_cells':len(live),'axes':axes}
        angles=np.arange(-12,12.01,3)+math.degrees(yaw_hint) if yaw_hint is not None else np.arange(0,360,3)
        candidates=[];centroid=live.mean(0)
        for degrees in angles:
            a=math.radians(degrees);R=np.array([[math.cos(a),-math.sin(a)],[math.sin(a),math.cos(a)]])
            rot=(live-centroid)@R.T+self.center;corr=np.fft.irfft2(self.F*np.conj(np.fft.rfft2(self.raster(rot))),s=self.shape)
            rr,cc=np.unravel_index(np.argmax(corr),corr.shape);dr=rr if rr<self.shape[0]//2 else rr-self.shape[0];dc=cc if cc<self.shape[1]//2 else cc-self.shape[1]
            t=self.center-R@centroid+np.array([dc,dr])*self.coarse;candidates.append((float(corr[rr,cc]),degrees,R,t))
        candidates.sort(key=lambda x:x[0],reverse=True);best=candidates[0]
        second=next((c[0] for c in candidates[1:] if abs((c[1]-best[1]+180)%360-180)>20),0.)
        def refine(candidate):
            R,t=candidate[2:]
            for _ in range(15):
                dist,j=self.tree.query(live@R.T+t);keep=dist<=max(.12,float(np.percentile(dist,70)))
                if keep.sum()<30:break
                R,t=rigid(live[keep],self.points[j[keep]])
            dist,_=self.tree.query(live@R.T+t)
            return R,t,float(np.mean(dist<.18)),float(np.median(dist))
        R,t,inlier,median=refine(best);ambiguity=best[0]/max(second,1e-6);basis='heading_hint' if yaw_hint is not None else 'rotation_correlation'
        min_ambiguity=1.08 if yaw_hint is None else 1.03
        if yaw_hint is None and ambiguity<min_ambiguity and full_points is not None:
            left,right,south,north=self.bounds;ref=self.points
            depth=np.minimum.reduce([abs(ref[:,0]-left),abs(ref[:,0]-right),abs(ref[:,1]-south),abs(ref[:,1]-north)])
            features=ref[depth>.15]
            if len(features):
                raw=thin(full_points);choices=[];used=[]
                for c in candidates:
                    if any(abs((c[1]-d+180)%360-180)<20 for d in used):continue
                    used.append(c[1]);cr,ct,ci,cm=refine(c)
                    # Only asymmetrical fixed wall piers can resolve rectangular
                    # orientation symmetry. Movable interior boxes are not used
                    # as historical correspondences.
                    tree=cKDTree(raw@cr.T+ct);fd,_=tree.query(features);support=float(np.mean(fd<.14))
                    choices.append((support,cr,ct,ci,cm))
                    if len(choices)>=4:break
                choices.sort(key=lambda x:x[0],reverse=True)
                if len(choices)>1 and choices[0][0]>=.3 and choices[0][0]-choices[1][0]>=.15:
                    support,R,t,inlier,median=choices[0];ambiguity=min_ambiguity+support-choices[1][0];basis='observed_wall_piers'
        yaw=math.atan2(R[1,0],R[0,0]);hint_ok=yaw_hint is None or abs(math.atan2(math.sin(yaw-yaw_hint),math.cos(yaw-yaw_hint)))<math.radians(15)
        left,right,south,north=self.bounds
        moved=live@R.T+t
        contained=float(np.mean((moved[:,0]>=left-.25)&(moved[:,0]<=right+.25)&(moved[:,1]>=south-.25)&(moved[:,1]<=north+.25)))
        origin_inside=left<t[0]<right and south<t[1]<north
        return {'ok':bool(inlier>=.65 and median<=.1 and ambiguity>=min_ambiguity and hint_ok and origin_inside and contained>=.85),'R':R.tolist(),'t':t.tolist(),'yaw':yaw,'inlier':inlier,'median_m':median,'ambiguity_ratio':ambiguity,'wall_cells':len(live),'axes':axes,'heading_hint_used':yaw_hint is not None,'ambiguity_basis':basis,'wall_points_inside_fraction':contained,'start_inside_room':bool(origin_inside)}

    def evaluate(self,points,reg):
        """Measure how well live wall points match the currently locked prior transform."""
        live=thin(points)
        if len(live)<30 or reg is None:return None
        R=np.asarray(reg['R'],float);t=np.asarray(reg['t'],float)
        moved=live@R.T+t
        dist,_=self.tree.query(moved)
        left,right,south,north=self.bounds
        contained=float(np.mean((moved[:,0]>=left-.25)&(moved[:,0]<=right+.25)&(moved[:,1]>=south-.25)&(moved[:,1]<=north+.25)))
        return {'wall_cells':len(live),'inlier':float(np.mean(dist<.18)),'median_m':float(np.median(dist)),'contained':contained}

    @staticmethod
    def agree(a,b):
        return math.dist(a['t'],b['t'])<.25 and abs(math.atan2(math.sin(a['yaw']-b['yaw']),math.cos(a['yaw']-b['yaw'])))<math.radians(3)

    def fuse(self,grid,res,origin,reg):
        R=np.asarray(reg['R']);t=np.asarray(reg['t']);left,right,south,north=self.bounds
        corners=np.array([[left,south],[right,south],[left,north],[right,north]])
        local=(corners-t)@R;low=local.min(0)-.3;high=local.max(0)+.3;out_origin=(math.floor(low[0]/res)*res,math.floor(low[1]/res)*res,0.)
        shape=np.ceil((high-np.array(out_origin[:2]))[::-1]/res).astype(int);out=np.full(tuple(shape),-1,np.int16)
        rr,cc=np.indices(out.shape);xy=np.c_[(cc.ravel()+.5)*res+out_origin[0],(rr.ravel()+.5)*res+out_origin[1]];ref=xy@R.T+t
        inside=(ref[:,0]>left)&(ref[:,0]<right)&(ref[:,1]>south)&(ref[:,1]<north)
        if len(self.polygon):
            # Vectorized ray crossing keeps the exterior beside recesses unknown.
            inside=np.zeros(len(ref),bool);px,py=ref[:,0],ref[:,1]
            for i in range(len(self.polygon)):
                ax,ay=self.polygon[i-1];bx,by=self.polygon[i]
                if ay!=by:inside^=((ay>py)!=(by>py))&(px<(bx-ax)*(py-ay)/(by-ay)+ax)
        dx=xy[:,0]-origin[0];dy=xy[:,1]-origin[1];a=origin[2];c=np.floor((np.cos(a)*dx+np.sin(a)*dy)/res).astype(int);r=np.floor((-np.sin(a)*dx+np.cos(a)*dy)/res).astype(int)
        valid=inside&(r>=0)&(r<grid.shape[0])&(c>=0)&(c<grid.shape[1]);out.ravel()[valid]=grid[r[valid],c[valid]]
        # Only historical occupied wall cells are imported. Every unseen interior
        # cell remains unknown; today's observations supply all free/interior data.
        # Inverse raster sampling preserves entire occupied cell areas. Forward
        # splatting decimated registration points left dotted walls and gaps.
        from scipy import ndimage
        pc=np.floor((ref[:,0]-self.origin[0])/self.res).astype(int)
        pr=np.floor((ref[:,1]-self.origin[1])/self.res).astype(int)
        pv=(pr>=0)&(pr<self.grid.shape[0])&(pc>=0)&(pc<self.grid.shape[1])
        walls=np.zeros(out.size,bool);walls[pv]=self.grid[pr[pv],pc[pv]]>=65
        # One output cell of conservative aliasing protection at rotated or
        # differently phased boundaries; never opens unknown/free space.
        walls=ndimage.binary_dilation(walls.reshape(out.shape),iterations=1)
        out[walls]=100
        known=float(np.mean(out.ravel()[inside]>=0)) if inside.any() else 0.
        return out,out_origin,known
