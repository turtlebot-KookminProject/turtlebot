"""Run-scoped adapter for blind corner probes. Each outline gets one bounded look."""
import math
from collections import Counter

import numpy as np

from corner_probe import cell, cost_mask, cost_masks, interior, propose
from surface_route import View

DWELL=1.4
MAX_GOALS=3
RESERVE=24.
MAX_LEG=23.


def stamp(header):
    return (header.stamp.sec,header.stamp.nanosec,header.frame_id)


def seconds(key):
    return key[0]+key[1]*1e-9


class CornerRoute:
    def __init__(self,radius,*,max_goals=MAX_GOALS,cooldown_s=30.):
        if not math.isfinite(radius) or not 0.<radius<=1.:
            raise ValueError("corner probes require the configured circular Nav2 footprint radius")
        self.clearance=max(.23,radius+.035)
        self.max_goals=int(max_goals)
        self.cooldown_s=float(cooldown_s)
        self.choice=self.active=self.waiting=None
        self.next_plan=-math.inf
        self.attempted=[]
        self.plans={}
        self.rgb={}
        self.depth={}
        self.samples={}
        self.seen={}
        self.arrived=-math.inf
        self.hits=set()
        self.stats={}

    def due(self,now,remaining,missing,has_frontier):
        if self.active or missing<=0 or len(self.attempted)>=self.max_goals or remaining<=RESERVE+8. or now<self.next_plan:
            return False
        self.next_plan=now+5.
        return True

    def _expire(self,node):
        if self.waiting and node.now()>self.arrived+DWELL:
            node.event('corner_probe_visibility',verified=False,matched_frames=len(self.hits))
            self.waiting=None
        for cache in (self.rgb,self.depth,self.samples):
            for k in list(cache):
                if not 0<=node.now()-seconds(k)<=1.:
                    del cache[k]

    def paired(self,node,header):
        self._expire(node)
        k=stamp(header)
        if k[2] and 0<=node.now()-seconds(k)<=1.:
            self.rgb[k]=True
            self._match(node,k)

    def measured(self,node,header,points,camera,yaw,half_fov):
        self._expire(node)
        if camera is None or yaw is None:
            return
        k=stamp(header)
        if not 0<=node.now()-seconds(k)<=1.:
            return
        p=np.asarray(points)
        if p.ndim!=2 or p.shape[1]!=3 or not len(p):
            return
        # Only paired, stationary observations retire a directional patch.
        sample=p[::max(1,math.ceil(len(p)/768))]
        delta=sample[:,:2]-camera
        dist=np.linalg.norm(delta,axis=1)
        bearing=np.arctan2(delta[:,1],delta[:,0])
        visible=(dist>=.32)&(dist<=1.35)&(np.cos(bearing-yaw)>=math.cos(half_fov))
        visible &= (sample[:,2]>.15)&(sample[:,2]<1.1)
        patch=np.floor(sample[visible,:2]/.15).astype(int)
        side=np.rint((bearing[visible]+math.pi)/(math.pi/4)).astype(int)%8
        self.samples[k]=[key for key,n in Counter(map(tuple,np.column_stack((patch,side)))).items() if n>=3]
        self._match(node,k)
        if self.waiting is None or seconds(k)<=self.arrived:
            return
        if math.dist(camera,self.waiting.xy)>.32 or math.cos(yaw-self.waiting.yaw)<.85:
            return
        xy=p[:,:2]
        delta=xy-camera
        angles=np.arctan2(delta[:,1],delta[:,0])-yaw
        mask=(np.linalg.norm(xy-self.waiting.target,axis=1)<=.18)&(p[:,2]>.15)&(p[:,2]<1.1)
        mask &= (np.linalg.norm(delta,axis=1)<1.6)&(np.cos(angles)>=math.cos(half_fov))
        if len(np.unique(np.round(p[mask]/.025),axis=0))>=3:
            self.depth[k]=True
            self._match(node,k)

    def _match(self,node,k):
        if k in self.rgb and k in self.samples:
            for key in self.samples.pop(k):
                self.seen[key]=True
            while len(self.seen)>8192:
                self.seen.pop(next(iter(self.seen)))
        if self.waiting and self.arrived<seconds(k)<=self.arrived+DWELL and k in self.rgb and k in self.depth:
            self.hits.add(k)
            if len(self.hits)>=2:
                node.event('corner_probe_visibility',verified=True,matched_frames=len(self.hits),
                           target=self.waiting.target)
                self.waiting=None

    def _live_masks(self,node,grid,res,origin,clearances,diag=None):
        now=node.now()
        self._expire(node)
        m=node.sweep_cost
        slam=node.map_msg
        def reject(reason):
            if diag is not None:
                diag['input_gate']=reason
            return None

        if diag is not None:
            diag.update(rank_stamp=now,
                        rgb_stamp=max((seconds(k) for k in self.rgb),default=None),
                        cost_stamp=seconds(stamp(m.header)) if m is not None else None,
                        slam_stamp=seconds(stamp(slam.header)) if slam is not None else None)
        if not self.rgb:
            return reject("no_fresh_rgbd_pair")
        if m is None:
            return reject("no_costmap")
        if slam is None:
            return reject("no_slam")
        if grid.size>512*1024:
            return reject("slam_size")
        for field,msg,age in (("cost",m,2.5),("slam",slam,8.)):
            if msg.header.frame_id!='map':
                return reject(field+"_frame")
            if not 0<=now-seconds(stamp(msg.header))<=age:
                return reject(field+"_stamp")
        info=m.info
        if info.height*info.width>512*1024 or not .01<=info.resolution<=.2 or info.height*info.width!=len(m.data) or min(info.width,info.height)<1:
            return reject("cost_geometry")
        pos=info.origin.position
        q=info.origin.orientation
        if not all(map(math.isfinite,(pos.x,pos.y,q.x,q.y,q.z,q.w))) or abs(q.x)+abs(q.y)>.001 or abs(math.hypot(q.z,q.w)-1.)>.001:
            return reject("cost_origin")
        if diag is not None:
            diag["input_gate"]="passed"
        base=(pos.x,pos.y,2.*math.atan2(q.z,q.w))
        cost=np.asarray(m.data).reshape(info.height,info.width)
        return cost_masks(cost,info.resolution,base,grid.shape,res,origin,*clearances)

    def _live_mask(self,node,grid,res,origin,diag=None,clearance=None):
        masks=self._live_masks(node,grid,res,origin,(self.clearance if clearance is None else clearance,),diag)
        return None if masks is None else masks[0]

    def _path_allowed(self,node,path,grid,res,origin):
        return node._goal_mask(path,grid,res,origin,max(self.clearance,node.scan_clearance),
                               max(self.clearance,node.virtual_clearance),soft=True)

    def _travel_allowed(self,node,path,grid,res,origin):
        return node._goal_mask(path,grid,res,origin,self.clearance,
                               max(self.clearance,node.virtual_clearance),soft=True)

    def _policy_mask(self,node,path,grid,res,origin):
        return np.all(self._path_allowed(node,path,grid,res,origin))

    def rank(self,node,grid,res,origin,robot,yaw,remaining):
        self.plans={}
        self.stats={'survey_mode':'box_corner_probe','corner_status':'sensor_gate'}
        counts=Counter()
        diag=dict(pose=[float(robot[0]),float(robot[1]),float(yaw)],remaining_s=float(remaining),counts=counts,outlines=[])
        self.stats['corner_diag']=diag
        safe=self._live_mask(node,grid,res,origin,diag)
        if safe is None:
            return []
        self.stats['corner_status']='no_eligible_outline'
        views=[]
        def path_allowed(points):
            return self._path_allowed(node,points,grid,res,origin)
        for p in propose(grid,res,origin,robot,safe,clearance=self.clearance,path_allowed=path_allowed,
                         counts=counts,outlines=diag["outlines"]):
            counts['outline_paths'] += 1
            x,y=np.floor(np.asarray(p.target)/.15).astype(int)
            side=round((p.yaw+math.pi)/(math.pi/4))%8
            if (x,y,side) in self.seen:
                counts["already_seen"] += 1
                continue
            if any(math.dist(p.center,t)<.45 for t in self.attempted):
                counts["already_attempted"] += 1
                continue
            turn=abs(math.remainder(p.yaw-yaw,2*math.pi))
            estimate=1.2*p.path_m/max(.03,node.travel_speed)+turn/max(.1,node.max_w)+2.+DWELL
            if estimate>MAX_LEG:
                counts["leg_time"] += 1
                continue
            if remaining<estimate+6.+RESERVE:
                counts["time_reserve"] += 1
                continue
            if not self._policy_mask(node,p.path,grid,res,origin):
                counts["path_policy_recheck"] += 1
                continue
            view=View(p.xy,p.yaw,p.target,math.atan2(p.xy[1]-p.center[1],p.xy[0]-p.center[0]),
                      0,p.center,p.path_m,estimate,p.score)
            self.plans[view.xy]=p
            views.append(view)
        if views:
            self.stats['corner_status']='eligible'
            self.stats['corner_staging_views']=sum(self.plans[v.xy].stage for v in views)
        return views

    def record_selection(self,views,allowed,res,origin):
        diag=self.stats['corner_diag']
        counts=diag['counts']
        counts.update(shortlisted=len(views),tier_removed=len(views)-len(allowed),
                      after_tier=len(allowed),selected=int(bool(allowed)))
        if allowed:
            view=allowed[0]
            p=self.plans[view.xy]
            rc=cell(p.path,res,origin)
            directions={(1,0):"N",(-1,0):"S",(0,1):"E",(0,-1):"W"}
            diag['chosen']=dict(start_rc=rc[0].tolist(),origin=list(origin),resolution=res,
                                moves="".join(directions.get(tuple(d),"?") for d in np.diff(rc,axis=0)),
                                center=p.center,target=p.target,goal=view.xy,stage=p.stage,
                                path_m=p.path_m,estimated_s=view.seconds)

    def _start_tolerance(self,res):
        return .30

    def _path_valid(self,node,p,rc,grid,res,origin,mask):
        foot=interior((grid>=0)&(grid<25),res,self.clearance)
        return bool(np.all(mask[tuple(rc.T)]&foot[tuple(rc.T)]))

    def valid(self,node,view):
        p=self.plans.get(view.xy)
        if p is None or node.limit-(node.now()-node.started)<view.seconds+6.+RESERVE:
            return False
        grid,res,origin=node.grid_info()
        mask=self._live_mask(node,grid,res,origin)
        if mask is None:
            return False
        robot=node.robot()
        if robot is None or math.dist(tuple(map(float,robot[:2])), tuple(map(float,p.path[0][:2]))) > self._start_tolerance(res):
            return False
        rc=cell(p.path,res,origin)
        if np.any(rc<0) or np.any(rc>=grid.shape):
            return False
        return bool(self._path_valid(node,p,rc,grid,res,origin,mask) and self._policy_mask(node,p.path,grid,res,origin))

    def dispatch(self,view,now):
        self.active=view
        self.attempted.append(self.plans[view.xy].center)
        self.next_plan=now+view.seconds+self.cooldown_s

    def result(self,node,view,status,cancelled):
        self.waiting=view if status==4 and not cancelled else None
        self.arrived=node.now()
        self.hits.clear()
        if self.waiting:
            node.event('corner_probe_arrived',stage=self.plans[view.xy].stage,verified=False)
            node.observe_until=max(node.observe_until,self.arrived+DWELL)
