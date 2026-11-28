"""Blind, bounded map-space probe for the far side of a compact LiDAR outline.

Inputs are measured occupancy, a co-registered conservative costmap mask and
the robot pose. Unknown is allowed at a look target, never under the footprint.
"""
import math
from collections import Counter
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class Probe:
    xy: tuple
    target: tuple
    center: tuple
    yaw: float
    path: tuple
    path_m: float
    stage: bool
    score: float


def world(rc, res, origin):
    xy = (np.asarray(rc)[..., ::-1] + .5) * res
    c,s = math.cos(origin[2]), math.sin(origin[2])
    x,y = xy[...,0],xy[...,1]
    return np.stack((c*x-s*y,s*x+c*y),axis=-1) + origin[:2]


def cell(xy, res, origin):
    c,s = math.cos(origin[2]), math.sin(origin[2])
    return np.floor((np.asarray(xy)-origin[:2]) @ np.array([[c,-s],[s,c]]) / res).astype(int)[..., ::-1]


def interior(free, res, clearance):
    # Pad the map boundary and allow for obstacle cell extent and motion between samples.
    dist = cv2.distanceTransform(np.pad(free.astype('uint8'),1), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    return dist[1:-1,1:-1]*res >= clearance + 1.5*res


def cost_masks(grid, res, origin, shape, other_res, other_origin, *clearances):
    """Evaluate one or more clearances on a costmap raster without repeating distance transform or reprojection."""
    dist = cv2.distanceTransform(np.pad(((grid >= 0) & (grid < 100)).astype('uint8'), 1),
                                 cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[1:-1, 1:-1] * res
    non_inscribed = (grid >= 0) & (grid < 99)
    rr, cc = np.indices(shape)
    look = cell(world(np.stack((rr, cc), axis=-1), other_res, other_origin), res, origin)
    r, c = look[..., 0], look[..., 1]
    in_bounds = (r >= 0) & (c >= 0) & (r < grid.shape[0]) & (c < grid.shape[1])
    pad = max(0., other_res - res) * .5
    masks = []
    for clr in clearances:
        safe = (dist >= (clr + pad) + 1.5 * res) & non_inscribed
        out = in_bounds.copy()
        out[in_bounds] = safe[r[in_bounds], c[in_bounds]]
        masks.append(out)
    return masks


def cost_mask(grid, res, origin, shape, other_res, other_origin, clearance):
    """Treat unknown and inscribed/lethal costs as obstacles, without double-eroding inflation halos."""
    return cost_masks(grid, res, origin, shape, other_res, other_origin, clearance)[0]


def _distances(safe,start,steps):
    d = np.full(safe.shape,-1,np.int16)
    if not safe[start]:
        return d
    front = np.zeros(safe.shape,np.uint8)
    front[start] = 1
    d[start] = 0
    cross = cv2.getStructuringElement(cv2.MORPH_CROSS,(3,3))
    for i in range(1,steps+1):
        front = (cv2.dilate(front,cross).astype(bool) & safe & (d<0)).astype(np.uint8)
        if not front.any():
            break
        d[front!=0] = i
    return d


def _path(d,go):
    path = [go]
    while d[go] > 0:
        r,c = go
        go = next((a,b) for a,b in ((r-1,c),(r,c-1),(r+1,c),(r,c+1))
                  if 0<=a<d.shape[0] and 0<=b<d.shape[1] and d[a,b]==d[r,c]-1)
        path.append(go)
    return path[::-1]


def propose(grid,res,origin,robot,allowed,max_path=3.5,clearance=.23,path_allowed=None,counts=None,outlines=None):
    """Return one first move per compact component, sorted across all nearby outlines.

    The crop is bounded by path budget; clipped components receive no priority.
    Cost/footprint barriers apply throughout a four-connected path, with no start snapping.
    """
    counts = Counter() if counts is None else counts
    if allowed is None or allowed.shape!=grid.shape or not .015<=res<=.15 or max_path<.5:
        counts["unsupported_grid"] += 1
        return []
    start = cell(robot,res,origin)
    if np.any(start<0) or np.any(start>=grid.shape):
        counts["start_outside"] += 1
        return []
    radius = math.ceil((max_path+2.)/res)
    lo = np.maximum(0,start-radius)
    hi = np.minimum(grid.shape,start+radius+1)
    sl = tuple(slice(a,b) for a,b in zip(lo,hi))
    raw = grid[sl]
    footprint = interior((raw>=0)&(raw<25),res,clearance)
    global_ok = allowed[sl]
    safe = global_ok & footprint
    start = tuple(start-lo)
    steps = int(max_path/res)
    if path_allowed is not None:
        cells = np.argwhere(safe)
        nearby = cells[np.abs(cells-start).sum(axis=1)<=steps]
        if len(nearby):
            permitted = path_allowed(world(nearby+lo,res,origin))
            counts["policy_cells_tested"] = len(nearby)
            counts["policy_cells_excluded"] = len(nearby)-int(np.count_nonzero(permitted))
            safe[tuple(nearby.T)] &= permitted
    d = _distances(safe,start,steps)
    if d.max()<1:
        if not footprint[start]:
            counts["start_footprint"] += 1
        elif not global_ok[start]:
            counts["start_global"] += 1
        elif not safe[start]:
            counts["start_policy"] += 1
        else:
            counts["start_no_exit"] += 1
        return []
    num,labels,stats,_ = cv2.connectedComponentsWithStats((raw>=65).astype('uint8'),connectivity=4)
    counts["components"] = int(num)-1
    options=[]
    for label in range(1,num):
        x,y,w,h,area=stats[label]
        if area<6 or min(w,h)<3 or max(w,h)*res>1.8 or x*y==0 or x+w==raw.shape[1] or y+h==raw.shape[0]:
            counts["component_size_or_border"] += 1
            continue
        occupied=np.argwhere(labels[y:y+h,x:x+w]==label)+[y,x]
        # Reject a straight sliver, even when diagonal in the map frame.
        (_, _), spans, _=cv2.minAreaRect(occupied.astype('float32'))
        if (min(spans)+1)*res<.15:
            counts["component_sliver"] += 1
            continue
        center=(occupied.max(0)+occupied.min(0))*.5
        center_xy=world(center+lo,res,origin)
        if np.linalg.norm(np.asarray(robot)-center_xy)>max_path:
            counts["component_too_far"] += 1
            continue
        counts["compact_nearby"] += 1
        before=counts.copy() if outlines is not None and len(outlines)<4 else None
        rear=math.atan2(start[0]-center[0],start[1]-center[1])
        best=None
        for degrees in (180,150,-150,120,-120,90,-90):
            direction=rear+math.radians(degrees)
            unit=np.array([math.sin(direction),math.cos(direction)])
            extent=max((occupied-center) @ unit)
            for standoff in (.65,.85,.48):
                end=center+(extent+standoff/res)*unit
                # A lateral position may see the shadow even if the far-side
                # standoff is unmapped. Never move the goal into an unknown cell.
                go=tuple(np.rint(end).astype(int))
                counts["endpoint_trials"] += 1
                if any(a<0 or a>=n for a,n in zip(go,d.shape)):
                    counts["endpoint_outside"] += 1
                    continue
                if d[go]<=0:
                    if raw[go]<0:
                        reason="endpoint_unknown"
                    elif raw[go]>=25:
                        reason="endpoint_nonfree"
                    elif not footprint[go]:
                        reason="endpoint_footprint"
                    elif not global_ok[go]:
                        reason="endpoint_global"
                    elif not safe[go]:
                        reason="endpoint_policy"
                    elif go==start:
                        reason="endpoint_at_start"
                    else:
                        reason="no_path_within_budget"
                    counts[reason] += 1
                    continue
                delta=center-go
                n=int(np.ceil(np.linalg.norm(delta)*2))+1
                ray=np.rint(np.linspace(go,center,n)).astype(int)
                obstacle=np.flatnonzero((raw[tuple(ray.T)]<0)|(raw[tuple(ray.T)]>=25))
                if not len(obstacle):
                    counts["no_ray_hit"] += 1
                    continue
                hit=ray[obstacle[0]]
                staging=raw[tuple(hit)]<0
                if not staging and labels[tuple(hit)]!=label:
                    counts["occluding_return"] += 1
                    continue
                if staging and np.min(np.linalg.norm(occupied-hit,axis=1))*res>.48:
                    counts["unrelated_unknown"] += 1
                    continue
                goal_xy=world(np.array(go)+lo,res,origin)
                target_xy=world(hit+lo,res,origin)
                distance=np.linalg.norm(goal_xy-target_xy)
                if not .32<=distance<=1.35:
                    counts["standoff_range"] += 1
                    continue
                # Require positive evidence of an unresolved edge. Trace a small
                # fan across this measured component; a fully mapped face or
                # unrelated frontier cannot spend the dedicated probe budget.
                # Unknown near this side must be the first blocked sample.
                lateral=np.array([-unit[1],unit[0]])
                unresolved=0
                for shift in (-.12,-.06,0.,.06,.12):
                    tip=center+shift/res*lateral
                    fan=np.rint(np.linspace(go,tip,n)).astype(int)
                    if np.any(fan<0) or np.any(fan>=raw.shape):
                        continue
                    values=raw[tuple(fan.T)]
                    idx=np.flatnonzero((values<0)|(values>=25))
                    if len(idx) and values[idx[0]]<0:
                        shadow=fan[idx[0]]
                        if np.min(np.linalg.norm(occupied-shadow,axis=1))*res<=.33:
                            unresolved+=1
                if unresolved==0:
                    counts["no_outline_shadow"] += 1
                    continue
                counts["supported_standoff"] += 1
                path_m=d[go]*res
                score=.25*unresolved+abs(degrees)/90-.30*path_m-.30*abs(distance-.70)
                if best is None or score>best[0]:
                    best=(score,go,goal_xy,target_xy,path_m,staging)
        if before is not None:
            outlines.append(dict(center=center_xy.tolist(),occupied_cells=int(area),
                                 counts=dict(counts-before)))
        if best is not None:
            score,go,goal_xy,target_xy,path_m,staging=best
            path=world(np.asarray(_path(d,go))+lo,res,origin)
            yaw=math.atan2(*(target_xy-goal_xy)[::-1])
            options.append(Probe(tuple(goal_xy),tuple(target_xy),tuple(center_xy),yaw,
                                 tuple(map(tuple,path)),float(path_m),bool(staging),float(score)))
    return sorted(options,key=lambda x:-x.score)
