"""Conditional, bounded furniture-end looks; only Nav2 collision-checked Spin owns motion."""
import math
import time
import numpy as np
from camera_framing import decode_band


def wrap(a): return math.atan2(math.sin(a), math.cos(a))


def angle_to_end(pose, end, k, height, size):
    x,y,h = pose; dx,dy=end.xy[0]-x,end.xy[1]-y; d=math.hypot(dx,dy)
    if not d or k is None or not height: return None
    bearing=wrap(math.atan2(dy,dx)-h); cosine=-(dx*end.normal[0]+dy*end.normal[1])/d
    near,far=decode_band(end.height,size,size,cosine,k[0][0],k[1][1],k[1][2],height)
    if cosine>=.5 and near<=d+.0596<=far and math.radians(60)-1e-9<=abs(bearing)<=math.radians(120)+1e-9: return bearing


def tick(n,now):
    g=n._glance
    if not g and (not n.goal or n.pending or n.cancel_requested or n.action_kind not in ('explore','coverage','structure_view') or n.furniture_goal or n.odom_v<.035 or now-n._glance_probe<1 or now-n._glance_last<8 or n._glance_spent+12>36): return False
    n._glance_probe=now
    st=n.__dict__.setdefault('_glance_stats',{})  # diagnostics only; never changes a decision
    st['probes']=st.get('probes',0)+1
    if now-st.get('_emit',-math.inf)>=30:
        st['_emit']=now; n.event('abeam_stats',**{k:v for k,v in st.items() if k!='_emit'})
    def finish(reason):
        n.event('abeam_glance',reason=reason,pose=list(pose) if pose else None,target=g['xy'],end_id=g['id']); n._glance_spent+=max(0,now-g['start']);n._glance_last=now;n._glance=None
    pose=None
    from tf2_ros import TransformException
    try: pose=tuple(n._pose())
    except TransformException: pass
    safe=bool(pose and not n.perimeter_guard_hold and n.guard_radial is not None and n.guard_radial>=.32 and time.monotonic()-getattr(n,'_guard_at',-math.inf)<1.5 and time.monotonic()-n.odom_wall<.5 and n.map_msg is not None)
    priority=n.rec is not None or n.finished or now+1>=n.started+n.limit or any(not t['confirmed'] and t['stamps'] and now-t['stamps'][-1]<2 for t in n.tracks.values())
    if g:
        if priority or not safe or now-g['start']>=12:
            if (n.goal or n.pending) and n.action_kind=='scan' and not n.cancel_requested: n.cancel()
            finish('priority' if priority else 'clearance_or_timeout'); return False
        if n.goal or n.pending: return True
        phase=g['phase']; yaw=pose[2]; err=wrap(g['yaw']-yaw)
        if phase=='stop':
            if n.odom_v>.035: return True
            g['phase']='out'; n._sector_turn(err); return True
        if phase=='out':
            if abs(err)>.15: finish('turn_incomplete');return False
            n.event('abeam_phase', phase='hold', end_id=g['id']); g.update(phase='hold',hold=now,frames=0,stamp=None);return True
        if phase=='hold':
            if now-g['hold']<.4 or g['frames']<2:return True
            n.event('abeam_phase', phase='return', frames=g['frames'], end_id=g['id']); g['phase']='back';n._sector_turn(wrap(g['home']-yaw));return True
        finish('complete' if abs(wrap(g['home']-yaw))<=.15 else 'return_incomplete');return False
    if priority or not pose or n.camera_k is None or n.map_msg is None or now+12>=n.started+n.limit:
        st['blocked']=st.get('blocked',0)+1; return False
    grid=n.grid_info(); memory=n._glance_memory
    if n.raised is not None: memory.refresh(*grid,n.raised,n.map_version)
    xy=np.array(pose[:2]); size=n.seen_size_m or n.size_min
    st['ends_max']=max(st.get('ends_max',0),len(memory.current))
    extra = []
    if getattr(n,'_faces',None) is not None:
        n._faces.update(n,grid)
        extra = n._faces.side(pose)
        st['surface_candidates']=st.get('surface_candidates',0)+len(extra)
    for record in (list(memory.current) if n.raised is not None else [])+extra:
        e=record.end; angle=angle_to_end(pose,e,n.camera_k,n.camera_height_px,size)
        why='geometry' if angle is None else 'completed' if record.completed else 'already' if record.id in n._glance_ends else None
        if why: st[why]=st.get(why,0)+1; continue
        if getattr(e,"sensor",None) != "surface" and not n.visibility.novel_mask(np.array([e.xy]))[0]: st['seen']=st.get('seen',0)+1; continue
        st['candidate']=st.get('candidate',0)+1
        if not safe or not n._weave_safe(grid,xy[None,:]) or not memory.clear(e,xy,*grid):
            n.event('abeam_glance',reason='skip_clearance_or_ray',pose=list(pose),target=list(e.xy),end_id=record.id);continue
        n._glance=dict(phase='stop',home=pose[2],yaw=pose[2]+angle,start=now,id=record.id,xy=list(e.xy));n._glance_ends.add(record.id);n.event('abeam_glance',reason='fired',pose=list(pose),target=list(e.xy),end_id=record.id);n.cancel();return True
    return False
