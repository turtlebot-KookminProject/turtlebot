"""Bounded, sensor-only tours. A tour never owns an action client."""
import math
from collections import Counter, deque
from functools import lru_cache
from statistics import median

from osp_tb4.core import safe_grid, geodesic_field, world_to_cell
from furniture_ends import Look


def pair_cost(grid, res, origin, robot, clearance):
    safe = safe_grid(grid, res, robot, origin, clearance=clearance)

    @lru_cache(maxsize=8)
    def field(xy):
        return geodesic_field(safe, res, origin, xy)

    def distance(a, b):
        r, c = world_to_cell(b, res, origin)
        if not (0 <= r < safe.shape[0] and 0 <= c < safe.shape[1] and safe[r,c]):
            return math.inf
        return float(field(tuple(a))[r,c])
    return distance


def order(poses, start, dest, cost):
    route = []
    here = start
    while poses and len(route) < 5:
        p = min(poses, key=lambda p: (cost(here,p.xy), abs(p.angle), p.record.id))
        route.append(p)
        here = p.xy
        poses = [q for q in poses if q.record.id != p.record.id]
    def length(seq):
        pts = [start] + [p.xy for p in seq] + ([] if dest is None else [dest])
        return sum(cost(a,b) for a,b in zip(pts,pts[1:]))
    while len(route) > 1:
        best = min((route[:i]+route[i:j][::-1]+route[j:] for i in range(len(route))
                    for j in range(i+1,len(route)+1)),key=length)
        if length(best) >= length(route)-1e-8:
            break
        route = best
    return route


def prefix(route, start, yaw, destination, cost, speed, max_w, dwell, remaining, cap):
    used, out = 0., []
    refund = 0.
    for p in route:
        meters = cost(start,p.xy)
        leg = meters/speed + abs(math.remainder(p.yaw-yaw,math.tau))/max_w
        ret = 0. if destination is None else cost(p.xy,destination)/speed
        if used+leg+dwell > min(cap, remaining-60.-ret):
            break
        used += leg+dwell
        out.append(Look(p.record,p.xy,p.yaw,p.angle,'end_batch',meters,leg+dwell,leg))
        start,yaw,refund = p.xy,p.yaw,ret
    return out, used, refund


class Batch:
    def __init__(self):
        self.resume = None
        self.queue = []
        self.started = None
        self.until = self.last_stats = -math.inf
        self.stats = Counter()
        self.failed = {}
        self.speeds = deque(maxlen=100)

    def emit(self,n,phase,**kw):
        self.stats[phase] += 1
        n.event('end_batch',batch=self.stats['planned'],phase=phase,**kw)

    def stop(self,n,phase,reason):
        if self.started is None: return
        self.emit(n,phase,reason=reason,actual_s=round(n.now()-self.started,3))
        self.resume = self.dest if phase == 'done' else None
        self.queue.clear()
        self.started,self.until = None,n.now()+30.

    def failure(self,n,p,reason):
        if self.started is None: return
        failed = self.failed.setdefault(p.record.id,[])
        failed.append(p.angle)
        self.emit(n,'deferred',end_id=p.record.id,angle=p.angle,reason=reason,give_up=len(failed)>=2)
        self.stop(n,'aborted',reason)

    def choose(self,n,poses,scene,res,origin,robot,yaw,dest,late,dwell):
        now = n.now()
        if now < self.until or self.marker(n,now): return None
        start = tuple(robot[:2]); active = self.started is not None
        dest = self.dest if active else (tuple(dest[:2]) if dest is not None else None)
        cost = pair_cost(scene,res,origin,start,max(.32,n.scan_clearance))
        views = []
        for rec,xy,h,a in poses:
            bad = self.failed.get(rec.id,[]); xy = tuple(map(float,xy))
            if len(bad)<2 and a not in bad and math.isfinite(cost(start,xy)):
                views.append(Look(rec,xy,h,a,'end_batch',0.,0.,0.))
        self.stats['probes'] += 1
        speed = min(n.travel_speed,median(self.speeds) if self.speeds else n.travel_speed)
        if active:
            old = self.queue[0]
            match = [p for p in views if (p.record.id,p.angle)==(old.record.id,old.angle)]
            if not match:
                if old.record.completed: self.stop(n,'done','already_observed')
                else: self.failure(n,old,'no_path_or_pose')
                return None
            seq = [min(match,key=lambda p:math.dist(p.xy,old.xy))]
        else:
            if not views or (not late and len({p.record.id for p in views})<3): return None
            seq = order(views,start,dest,cost)
        cap = self.deadline-now if active else getattr(n,'end_batch_budget',60.)
        fitted,est,ret = prefix(seq,start,yaw,dest,cost,speed,n.max_w,dwell,n.limit-(now-n.started),cap)
        if not fitted:
            self.stats['budget_rejected'] += 1
            self.stop(n,'aborted','budget_or_return'); return None
        if not active:
            self.started,self.dest,self.queue = now,dest,fitted[:]
            self.emit(n,'planned',poses=[dict(id=p.record.id,xy=p.xy,yaw=p.yaw,angle=p.angle) for p in fitted],est_s=est,return_s=ret,speed=speed,destination=dest)
        self.deadline = min(self.deadline if active else now+getattr(n,'end_batch_budget',60.),n.started+n.limit-60.-ret)
        return fitted[0]

    @staticmethod
    def marker(n,now):
        return any(not t['confirmed'] and t['stamps'] and now-t['stamps'][-1]<2. for t in n.tracks.values())

    def tick(self,n,now):
        if now-self.last_stats >= 30.:
            n.event('end_batch_stats',**self.stats); self.last_stats=now
        if self.started is None: return
        marker = self.marker(n,now)
        if marker or now >= self.deadline or n.rec is not None:
            self.stop(n,'yielded' if marker else 'aborted','marker' if marker else ('recovery' if n.rec else 'deadline'))
            if n.furniture_dwell is not None:
                n._end_furniture_dwell('interrupted'); n.observe_until=now
            if n.furniture_goal is not None and not n.cancel_requested: n.cancel()

    def arrived(self,n,p):
        if self.started is None: return
        self.emit(n,'executed',end_id=p.record.id,est_s=p.travel_sec,actual_s=n.now()-n.action_start)
        p.record.attempted=True
        self.queue.pop(0)
