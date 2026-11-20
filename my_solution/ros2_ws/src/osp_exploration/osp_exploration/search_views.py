"""Map-only next-best-view search: ray visibility gain / safe travel distance.

Inspired by occupancy-grid view planning (Sjö et al., Object Search and Localization), not a
reproduction of its probabilistic object model. 2-D visibility is a proxy;
only the detector can confirm a target or a valid RGB capture.
"""
import math
import numpy as np
from .core import inspection_goals,world_to_cell,cell_to_world


class SurfaceReadability:
    """Approximate projected width for a design-size tag on a mapped surface."""
    def __init__(self, grid, resolution, marker_size_m, focal_px, min_px=14.):
        from scipy.ndimage import gaussian_filter

        free = ((grid >= 0) & (grid <= 25)).astype(np.float32)
        sigma = max(1., .12 / resolution)
        nr, nc = np.gradient(gaussian_filter(free, sigma))
        self.normals = nr, nc
        self.pixel_metres = marker_size_m * focal_px
        self.min_px = min_px

    def readable(self, rows, cols, ray_angles, depth, origin_yaw):
        nr, nc = (axis[rows, cols] for axis in self.normals)
        normal_length = np.hypot(nr, nc)
        angles = ray_angles - origin_yaw
        incidence = np.divide(
            np.abs(nc*np.cos(angles) + nr*np.sin(angles)), normal_length,
            out=np.ones_like(depth), where=normal_length > 1e-4)
        return self.pixel_metres * np.minimum(1., incidence) >= self.min_px * depth


def visible_surface_batch(grid, resolution, origin, poses, view_range, fov, face_bins, readability):
    """Trace one bounded batch of camera frusta on the same occupancy grid."""
    poses = np.asarray(poses, dtype=float)
    x, y, yaw = poses.T
    angles = yaw[:, None] + np.linspace(-fov/2, fov/2, 25)
    steps = np.arange(resolution, view_range + resolution/2, resolution)
    ox, oy, theta = origin
    ct, st = math.cos(theta), math.sin(theta)
    dx = (x[:, None, None] + np.cos(angles)[..., None]*steps) - ox
    dy = (y[:, None, None] + np.sin(angles)[..., None]*steps) - oy
    rows = np.floor((-st*dx + ct*dy)/resolution).astype(int)
    cols = np.floor((ct*dx + st*dy)/resolution).astype(int)
    valid = ((rows>=0) & (rows<grid.shape[0]) & (cols>=0) & (cols<grid.shape[1]))
    vals = grid[rows.clip(0, grid.shape[0]-1), cols.clip(0, grid.shape[1]-1)]
    stops = ~valid | (vals<0) | (vals>25)
    step = np.argmax(stops, axis=2)
    views, rays = np.indices(step.shape)
    hit = stops.any(axis=2) & valid[views,rays,step] & (vals[views,rays,step]>=65)
    views, rays = np.nonzero(hit)
    step = step[views,rays]
    rows, cols = rows[views,rays,step], cols[views,rays,step]
    if readability is not None:
        depth = steps[step] * np.cos(angles[views,rays] - yaw[views])
        keep = readability.readable(rows, cols, angles[views,rays], depth, theta)
        views, rows, cols = views[keep], rows[keep], cols[keep]
    hx = ox + ct*(cols+.5)*resolution - st*(rows+.5)*resolution
    hy = oy + st*(cols+.5)*resolution + ct*(rows+.5)*resolution
    keys = [np.floor(hx/.15).astype(int).tolist(), np.floor(hy/.15).astype(int).tolist()]
    if face_bins:
        bearings = np.arctan2(y[views]-hy,x[views]-hx)
        faces = np.floor((bearings+math.pi+math.pi/face_bins)/(2*math.pi/face_bins)).astype(int)%face_bins
        keys.append(faces.tolist())
    result = [set() for _ in poses]
    for view, key in zip(views.tolist(), zip(*keys)):
        result[view].add(key)
    return result


def visible_surfaces(grid,resolution,origin,pose,view_range=2.5,fov=math.radians(65),face_bins=0,readability=None):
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
    if readability is not None:
        rays = i[hit]
        depth = steps[j[rays]] * np.cos(angles[rays] - yaw)
        hit[rays] = readability.readable(rr[rays,j[rays]], cc[rays,j[rays]],
                                          angles[rays], depth, theta)
    hr=rr[i[hit],j[hit]];hc=cc[i[hit],j[hit]]
    hx=ox+math.cos(theta)*(hc+.5)*resolution-math.sin(theta)*(hr+.5)*resolution
    hy=oy+math.sin(theta)*(hc+.5)*resolution+math.cos(theta)*(hr+.5)*resolution
    keys=list(zip(np.floor(hx/.15).astype(int).tolist(),np.floor(hy/.15).astype(int).tolist()))
    if face_bins:
        bearings=np.arctan2(y-hy,x-hx)
        faces=np.floor((bearings+math.pi+math.pi/face_bins)/(2*math.pi/face_bins)).astype(int)%face_bins
        return {(*key,int(face)) for key,face in zip(keys,faces)}
    return set(keys)



def sector_key(x,y,size=4.0):
    return math.floor(x/size),math.floor(y/size)


def completed_view(pose,completed):
    x,y,yaw=pose
    return any(math.hypot(x-px,y-py)<1.0 and
               abs(math.atan2(math.sin(yaw-pa),math.cos(yaw-pa)))<.9
               for px,py,pa in completed)


def search_view_goals(grid,resolution,origin,robot_xy,observed,radius=.32,blocked=(),
                      completed=(),sector_visits=None,sector_size=4.0,view_range=2.5,face_bins=0,spacing=1.0,local_surfaces=False,robot_yaw=None,camera_offset=(0.,0.),camera_yaw_offset=0.,whole_map=False,readability=None,fov=math.radians(65),excluded_xy=()):
    """Visit unobserved regions before refining already visited regions.

    Sector membership uses map coordinates, independent of map raster origin.
    A sector visit is a coverage proxy, never evidence of marker capture.
    """
    visits=sector_visits or {}
    candidates=inspection_goals(grid,resolution,origin,robot_xy,radius,spacing=spacing)
    candidates.sort(key=(lambda p:p['distance']) if local_surfaces else (lambda p:(visits.get(sector_key(p['x'],p['y'],sector_size),0),p['distance'])))
    result=[];chosen_visits=None
    pending = []
    for candidate_index,p in enumerate(candidates):
        if local_surfaces and not whole_map and candidate_index>=64 and result:break
        if any(math.hypot(p['x'] - x, p['y'] - y) < .45 for x, y in excluded_xy):
            continue
        sector=sector_key(p['x'],p['y'],sector_size);count=visits.get(sector,0)
        if not local_surfaces and chosen_visits is not None and count>chosen_visits:break
        center=((sector[0]+.5)*sector_size,(sector[1]+.5)*sector_size)
        centering=math.hypot(p['x']-center[0],p['y']-center[1])
        headings=list(np.arange(8)*math.pi/4)
        if local_surfaces:headings=[p['yaw']-camera_yaw_offset,p['yaw']-camera_yaw_offset-.4,p['yaw']-camera_yaw_offset+.4]+headings
        for yaw in headings:
            pose=(p['x'],p['y'],float(yaw))
            if local_surfaces:
                if any(math.hypot(pose[0]-x,pose[1]-y)<.45 and abs(math.atan2(math.sin(yaw-a),math.cos(yaw-a)))<.55 for x,y,a in completed):continue
            elif completed_view(pose,completed):continue
            if any(math.hypot(p['x']-x,p['y']-y)<.6 and abs(math.atan2(math.sin(yaw-a),math.cos(yaw-a)))<.6 for x,y,a in blocked):continue
            cam_pose=(pose[0]+math.cos(yaw)*camera_offset[0]-math.sin(yaw)*camera_offset[1],pose[1]+math.sin(yaw)*camera_offset[0]+math.cos(yaw)*camera_offset[1],yaw+camera_yaw_offset)
            if whole_map and local_surfaces:
                pending.append((p, float(yaw), cam_pose, sector, count))
                continue
            hits=visible_surfaces(grid,resolution,origin,cam_pose,view_range=view_range,face_bins=face_bins,readability=readability,fov=fov)
            if not hits:continue
            gain=len(hits-observed)
            # An unvisited camera region still needs inspection even if LiDAR
            # surfaces there were modeled as visible from another region.
            if local_surfaces and gain<(1 if whole_map else 2):continue
            utility=max(float(gain),.25*len(hits))
            score=utility/(1.+.25*p['distance']+.8*centering)
            if local_surfaces:
                turn=0. if robot_yaw is None else abs(math.atan2(math.sin(yaw-robot_yaw),math.cos(yaw-robot_yaw)))
                score=utility/((1.+.8*p['distance']+.3*turn)*(1.+.6*count))
            chosen_visits=count
            result.append(dict(p,yaw=float(yaw),gain=gain,score=score,search_view=True,
                               sector=list(sector),sector_visits=int(count),
                               reason=('surface_coverage' if local_surfaces else ('coverage_first_pass' if count==0 else 'coverage_revisit'))))
            if whole_map:result[-1]['surface_keys']=hits-observed
    for first in range(0, len(pending), 32):
        batch = pending[first:first+32]
        hits_by_view = visible_surface_batch(
            grid, resolution, origin, [view[2] for view in batch],
            view_range, fov, face_bins, readability)
        for (p, yaw, _, sector, count), hits in zip(batch, hits_by_view):
            unseen = hits - observed
            if not unseen:
                continue
            turn = 0. if robot_yaw is None else abs(math.atan2(math.sin(yaw-robot_yaw),math.cos(yaw-robot_yaw)))
            utility = max(float(len(unseen)), .25*len(hits))
            score = utility / ((1.+.8*p['distance']+.3*turn)*(1.+.6*count))
            result.append(dict(p, yaw=yaw, gain=len(unseen), score=score,
                               search_view=True, sector=list(sector), sector_visits=int(count),
                               reason='surface_coverage', surface_keys=unseen))
    return sorted(result,key=lambda p:p['score'],reverse=True)


def coverage_route(grid, resolution, origin, robot_xy, observed, *, safe, start_cell,
                   max_stops=12, dispersion_weight=.18, multipliers=None, **view_options):
    """Approximate an open coverage tour over reachable camera viewpoints."""
    from .core import grid_travel_distances

    candidates = search_view_goals(grid, resolution, origin, robot_xy, observed,
                                   local_surfaces=True, whole_map=True, **view_options)
    if multipliers is not None:
        travel = grid_travel_distances(safe, start_cell, resolution, multipliers=multipliers)
        for candidate in candidates:
            cell = world_to_cell(candidate['x'], candidate['y'], origin, resolution)
            candidate['travel_cost'] = float(travel[cell])
    remaining = set().union(*(p['surface_keys'] for p in candidates))
    total = len(remaining)
    stops = []
    if candidates:
        from scipy.sparse import csr_matrix

        # Score all views against the same uncovered surface mask. Nearby
        # headings still compete, but don't consume the entire pass.
        keys = {key: index for index, key in enumerate(sorted(remaining))}
        rows, cols = zip(*((i, keys[key]) for i, view in enumerate(candidates)
                           for key in view['surface_keys']))
        incidence = csr_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)),
                               shape=(len(candidates), total))
        uncovered = np.ones(total, dtype=np.int16)
        positions = np.array([(view['x'], view['y']) for view in candidates])
        cost = 1. + .08 * np.array([view.get('travel_cost',view['distance']) for view in candidates])
        for _ in range(max_stops):
            gains = incidence @ uncovered
            index = int(np.argmax(gains / cost))
            gain = int(gains[index])
            if not gain:
                break
            best = candidates[index]
            uncovered[incidence.indices[incidence.indptr[index]:incidence.indptr[index+1]]] = 0
            remaining.difference_update(best['surface_keys'])
            stops.append(dict(best, planned_gain=gain))
            separation = np.linalg.norm(positions-positions[index], axis=1)
            cost += dispersion_weight * np.exp(-.5 * (separation/1.15)**2)
    if not stops:
        return [], {'candidate_surface_bins': total, 'planned_surface_bins': 0}

    cells = [start_cell] + [world_to_cell(p['x'], p['y'], origin, resolution) for p in stops]
    costs = []
    for cell in cells:
        distances = grid_travel_distances(safe, cell, resolution, multipliers=multipliers)
        costs.append([distances[target] for target in cells])
    costs = np.asarray(costs)
    unvisited = set(range(1, len(cells)))
    order = [0]
    while unvisited:
        nxt = min(unvisited, key=lambda i: (costs[order[-1], i], i))
        order.append(nxt)
        unvisited.remove(nxt)

    def length(path):
        return sum(costs[a, b] for a, b in zip(path, path[1:]))

    original_length = length(order)
    # Open-tour 2-opt, with the robot's current pose fixed at index zero.
    while True:
        alternatives = (order[:i] + order[i:j][::-1] + order[j:]
                        for i in range(1, len(order)-1)
                        for j in range(i+2, len(order)+1))
        best = min(alternatives, key=length, default=order)
        if length(best) >= length(order) - 1e-6:
            break
        order = best
    route = []
    for a, b in zip(order, order[1:]):
        stop = dict(stops[b-1], distance=float(costs[a,b]))
        route.append(stop)
    return route, {'candidate_surface_bins': total, 'planned_surface_bins': total-len(remaining),
                   'stops': len(route), 'nearest_neighbor_m': float(original_length),
                   'optimized_m': float(length(order)), 'weighted_travel': multipliers is not None}



def transit_camera_view(grid, resolution, origin, safe, start, goal, *,
                        camera_offset=(0., 0.), camera_yaw_offset=0.,
                        view_range=1., face_bins=8, fov=1.1, readability=None):
    """Predict observations along the reachable approach, with tangential yaw."""
    from .core import grid_travel_distances

    destination = world_to_cell(goal['x'], goal['y'], origin, resolution)
    distances, parents = grid_travel_distances(safe, start, resolution,
                                               with_predecessors=True)
    distance = float(distances[destination])
    if not math.isfinite(distance) or distance < .45:
        return None, set(), distance
    first = np.ravel_multi_index(start, safe.shape)
    cursor = np.ravel_multi_index(destination, safe.shape)
    cells = [destination]
    while cursor != first:
        cursor = int(parents[cursor])
        cells.append(np.unravel_index(cursor, safe.shape))
    points = np.array([cell_to_world(*cell, origin, resolution) for cell in cells[::-1]])
    stride = max(1, round(.20 / resolution))
    hits = set()
    for index in sorted(set(range(stride, len(points), stride)) | {len(points)-1}):
        x, y = points[index]
        dx, dy = points[min(index+stride, len(points)-1)] - points[max(0,index-stride)]
        yaw = math.atan2(dy, dx)
        camera_pose = (x + math.cos(yaw)*camera_offset[0] - math.sin(yaw)*camera_offset[1],
                       y + math.sin(yaw)*camera_offset[0] + math.cos(yaw)*camera_offset[1],
                       yaw + camera_yaw_offset)
        hits.update(visible_surfaces(grid, resolution, origin, camera_pose,
                                     view_range=view_range, face_bins=face_bins, fov=fov, readability=readability))
    return yaw, hits, distance
