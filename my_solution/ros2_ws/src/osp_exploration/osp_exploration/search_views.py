"""Map-only next-best-view search: ray visibility gain / safe travel distance.

Inspired by occupancy-grid view planning (Sjö et al., Object Search and Localization), not a
reproduction of its probabilistic object model. 2-D visibility is a proxy;
only the detector can confirm a target or a valid RGB capture.
"""
import math
import numpy as np
from .core import inspection_goals,world_to_cell,cell_to_world


def visible_surfaces(grid,resolution,origin,pose,view_range=2.5,fov=math.radians(65)):
    """First occupied hit of each camera ray; unknown and obstacles stop rays."""
    x,y,yaw=pose
    angles=yaw+np.linspace(-fov/2,fov/2,25)
    steps=np.arange(resolution,view_range+resolution/2,resolution)
    wx=x+np.cos(angles[:,None])*steps;wy=y+np.sin(angles[:,None])*steps
    ox,oy,theta=origin;dx=wx-ox;dy=wy-oy
    rr=np.floor((-math.sin(theta)*dx+math.cos(theta)*dy)/resolution).astype(int)
    cc=np.floor((math.cos(theta)*dx+math.sin(theta)*dy)/resolution).astype(int)
    valid=(rr>=0)&(rr<grid.shape[0])&(cc>=0)&(cc<grid.shape[1])
    vals=grid[np.clip(rr,0,grid.shape[0]-1),np.clip(cc,0,grid.shape[1]-1)]
    stop=(~valid)|(vals<0)|(vals>25)
    j=np.argmax(stop,axis=1);i=np.arange(len(angles))
    hit=stop.any(axis=1)&valid[i,j]&(vals[i,j]>=65)
    hr=rr[i[hit],j[hit]];hc=cc[i[hit],j[hit]]
    hx=ox+math.cos(theta)*(hc+.5)*resolution-math.sin(theta)*(hr+.5)*resolution
    hy=oy+math.sin(theta)*(hc+.5)*resolution+math.cos(theta)*(hr+.5)*resolution
    return set(zip(np.floor(hx/.15).astype(int).tolist(),np.floor(hy/.15).astype(int).tolist()))



def sector_key(x,y,size=4.0):
    return math.floor(x/size),math.floor(y/size)


def completed_view(pose,completed):
    x,y,yaw=pose
    return any(math.hypot(x-px,y-py)<1.0 and
               abs(math.atan2(math.sin(yaw-pa),math.cos(yaw-pa)))<.9
               for px,py,pa in completed)


def search_view_goals(grid,resolution,origin,robot_xy,observed,radius=.32,blocked=(),
                      completed=(),sector_visits=None,sector_size=4.0):
    """Visit unobserved regions before refining already visited regions.

    Sector membership uses map coordinates, independent of map raster origin.
    A sector visit is a coverage proxy, never evidence of marker capture.
    """
    visits=sector_visits or {}
    candidates=inspection_goals(grid,resolution,origin,robot_xy,radius,spacing=1.0)
    candidates.sort(key=lambda p:(visits.get(sector_key(p['x'],p['y'],sector_size),0),p['distance']))
    result=[];chosen_visits=None
    for p in candidates:
        sector=sector_key(p['x'],p['y'],sector_size);count=visits.get(sector,0)
        if chosen_visits is not None and count>chosen_visits:break
        center=((sector[0]+.5)*sector_size,(sector[1]+.5)*sector_size)
        centering=math.hypot(p['x']-center[0],p['y']-center[1])
        for yaw in np.arange(8)*math.pi/4:
            pose=(p['x'],p['y'],float(yaw))
            if completed_view(pose,completed):continue
            if any(math.hypot(p['x']-x,p['y']-y)<.6 and abs(math.atan2(math.sin(yaw-a),math.cos(yaw-a)))<.6 for x,y,a in blocked):continue
            hits=visible_surfaces(grid,resolution,origin,pose)
            if not hits:continue
            gain=len(hits-observed)
            # An unvisited camera region still needs inspection even if LiDAR
            # surfaces there were modeled as visible from another region.
            utility=max(float(gain),.25*len(hits))
            score=utility/(1.+.25*p['distance']+.8*centering)
            chosen_visits=count
            result.append(dict(p,yaw=float(yaw),gain=gain,score=score,search_view=True,
                               sector=list(sector),sector_visits=int(count),
                               reason='coverage_first_pass' if count==0 else 'coverage_revisit'))
    return sorted(result,key=lambda p:p['score'],reverse=True)
