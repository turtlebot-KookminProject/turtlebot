"""Single arrival look. No truth input, memory writes, or navigation destinations."""
import math
import numpy as np
from osp_tb4.core import VisibilityPlanner, cells_to_world
from view_incidence import ViewIncidence


def choose(points, normals, pose, cell, radius, speed, budget, edge, fx_size, min_cos=0.5, overhead_s=0.0):
    """Connected unique unseen cells with similar normals; rank by count then turn."""
    eff_budget = max(0.0, float(budget) - max(0.0, float(overhead_s)))
    max_turn = max(0.0, float(speed)) * eff_budget
    if max_turn < math.radians(20):
        return None
    groups = {}
    for p, n in zip(points, normals):
        v = p - pose[:2]; d = np.linalg.norm(v)
        if not 0 < d <= radius: continue
        cosine = abs(v @ n) / d
        if cosine < min_cos or fx_size*cosine < edge*d: continue
        groups.setdefault(tuple(np.floor(p/cell).astype(int)), (p,n))
    best = None
    while groups:
        key = next(iter(groups)); stack = [key]; ref = groups[key][1]; patch = [groups.pop(key)[0]]
        while stack:
            x,y = stack.pop()
            for dx in (-1,0,1):
                for dy in (-1,0,1):
                    k = (x+dx,y+dy)
                    if k in groups and abs(groups[k][1] @ ref) >= .9:
                        patch.append(groups.pop(k)[0]); stack.append(k)
        target = np.mean(patch,axis=0); v = target-pose[:2]
        a = math.atan2(v[1],v[0])-pose[2]; turn = math.atan2(math.sin(a),math.cos(a))
        if math.radians(20) <= abs(turn) <= max_turn:
            rank = (len(patch),-abs(turn))
            if best is None or rank > best[0]: best = (rank,turn,target.tolist())
    return None if best is None else (best[1],best[2],best[0][0])


def select(n,pose):
    g,res,o=n.grid_info(); scene=g.copy(); h,w=g.shape
    if n.raised is not None:
        from demo_autopilot import _cells
        xyz,_=n.raised.geometry(); xy=xyz[(xyz[:,2]>=.2)&(xyz[:,2]<=1.),:2]
        r,c=_cells(xy,res,o); ok=(r>=0)&(r<h)&(c>=0)&(c<w); scene[r[ok],c[ok]]=100
    fx=n.camera_k[0,0]; size=n.seen_size_m or n.size_min
    far=n.arrival_range or fx*size/22.; vis=n.tiers.planner(n.visibility) if n.tiers else n.visibility
    if far <= .20: return None
    rays=VisibilityPlanner(max_range=far); rays.angles=np.arange(360)*math.pi/180
    _,hits=rays.surfaces(scene,res,o,pose[:2]);
    if not len(hits): return None
    from demo_autopilot import _cells
    r,c=np.unique(np.array(_cells(hits,res,o)),axis=1); pts=cells_to_world(r,c,res,o)
    pts = pts[n._face_novel(pts, pose[:2]) if getattr(n, "face_bins", 0) > 0 and hasattr(n, "_face_novel") else vis.novel_mask(pts)]
    if not len(pts): return None
    inc=ViewIncidence(hybrid_normal=getattr(n, "seen_hybrid_normal", False)); inc.update(scene,res,o); normals,known=inc.normals(pts)
    wide=n.tiers and n.tiers.tier==1; rule=n.tiers.inc if wide else n.incidence
    min_cos = max(0.5, float(getattr(rule, "cos_min", 0.0)))
    overhead_s = max(0.0, float(getattr(n, "arrival_turn_overhead_s", 0.0) or 0.0))
    return choose(pts[known],normals[known],pose,vis.cell_size,far,n.scan_w,n.arrival_budget,rule.min_edge_px,fx*rule.size,min_cos=min_cos,overhead_s=overhead_s)
