"""Public map bearing selector from the pinned arrival replay."""
import math

from outline_inspection import cell, crop_at, first_hit, outlines


def bearings(grid,res,origin,pose):
    start=cell(pose[:2],res,origin)
    raw,lo,_=crop_at(grid,start,math.ceil(3./res))
    labels,_,centers=outlines(raw,lo,res,origin,pose[:2],sense_radius=2.,max_objects=raw.size)
    choices=[]
    for label,center in centers.items():
        dx,dy=center[0]-pose[0],center[1]-pose[1]
        distance=math.hypot(dx,dy)
        if not .40<=distance<=1.5:continue
        heading=math.atan2(dy,dx)
        turn=math.remainder(heading-pose[2],math.tau)
        if not math.radians(22)<abs(turn)<=.53*3.:continue
        hit=first_hit(raw,start-lo,cell(center,res,origin)-lo)
        choices.append(dict(center=list(center),range_m=distance,yaw=heading,turn=turn,
                            first_hit_same=bool(hit is not None and labels[tuple(hit)]==label)))
    return sorted(choices,key=lambda c:(c['range_m'],abs(c['turn'])))
