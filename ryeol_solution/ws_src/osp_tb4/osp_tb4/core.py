"""ROS-independent geometry and frontier routines, shared with meaningful tests."""
import math
import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

# Original has 5 code cells plus a one-cell black border on either side.
# Three image pixels per cell avoid accepting the measured low-resolution ID aliases.
MIN_CONFIRM_EDGE_PX = 21.


def observation_standoff(height, measured_size, focal_px):
    """Fit the unobstructed upper FOV, allowing goal tolerance and turning creep."""
    margin=.10  # 0.06 m goal tolerance plus bounded physical turning drift.
    preferred=1.3
    if measured_size>0:
        preferred=float(np.clip(focal_px*measured_size/(MIN_CONFIRM_EDGE_PX+3)-.0596-margin,.8,1.3))
    # The official mesh's upper platform occludes the top of the nominal FOV.
    framing=(abs(height-.24353)+.7*measured_size)/math.tan(math.radians(30.))-.0596+margin
    return float(np.clip(max(preferred,framing),.8,1.75))


def needs_inspection(raw_count, quality_count, last_seen, last_attempt, now):
    """Inspect a geometrically validated marker-like location before trusting its ID.

    A distant, briefly visible tag may only decode once. Keep its location until
    a navigation attempt is actually sent; only high-resolution repeated views
    can subsequently confirm the ID. Exhausted single glimpses need new data.
    """
    return bool(raw_count>=1 and now-last_attempt>25.
                and (last_seen>last_attempt or quality_count>=5))


def aruco_components():
    import cv2
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_ARUCO_ORIGINAL)
    params = (cv2.aruco.DetectorParameters_create() if hasattr(cv2.aruco, 'DetectorParameters_create')
              else cv2.aruco.DetectorParameters())
    detector = cv2.aruco.ArucoDetector(dictionary, params) if hasattr(cv2.aruco, 'ArucoDetector') else None
    return dictionary, params, detector


def depth_grid(rgb_shape, depth_shape, k):
    """Scale an aligned pinhole model between equal-FOV image grids."""
    h,w=rgb_shape[:2]; dh,dw=depth_shape[:2]
    if min(h,w,dh,dw)<=0 or w*dh!=dw*h:
        raise ValueError('incompatible aligned grids')
    scale=np.array([dw/w,dh/h],dtype=np.float32)
    dk=np.array(k,dtype=float,copy=True); dk[:2]*=scale[:,None]
    return scale,dk


def project_depth(corners, depth, k):
    """Use aligned optical-axis depth, never physical marker size, to lift its centre."""
    import cv2
    c = np.asarray(corners, dtype=np.float32).reshape(4, 2)
    # Projective centre: intersection of diagonals, rather than mean of image corners.
    h = cv2.getPerspectiveTransform(np.float32([[0, 0], [1, 0], [1, 1], [0, 1]]), c)
    uv = cv2.perspectiveTransform(np.float32([[[.5, .5]]]), h)[0, 0]
    mask = np.zeros(depth.shape, np.uint8)
    cv2.fillConvexPoly(mask, np.round(uv + .45 * (c - uv)).astype(np.int32), 1)
    valid = (mask != 0) & np.isfinite(depth) & (depth > .15) & (depth < 10.)
    z = depth[valid]
    if len(z) < 9:
        return None
    med = float(np.median(z))
    if float(np.median(np.abs(z - med))) > max(.12, med * .08):
        return None
    fx, fy, cx, cy = k[0, 0], k[1, 1], k[0, 2], k[1, 2]
    return np.array([(uv[0] - cx) * med / fx, (uv[1] - cy) * med / fy, med])


def marker_geometry(corners, depth, k, scale=None):
    """Infer metric size and the camera-facing plane normal from registered depth."""
    import cv2
    c=np.asarray(corners,dtype=np.float32).reshape(4,2)
    edges=np.linalg.norm(np.roll(c,-1,axis=0)-c,axis=1)
    if edges.min()<8 or cv2.contourArea(c)<100:
        return None
    h=cv2.getPerspectiveTransform(np.float32([[0,0],[1,0],[1,1],[0,1]]),c)
    inset=cv2.perspectiveTransform(np.float32([[[.12,.12],[.88,.12],[.88,.88],[.12,.88]]]),h)[0]
    if scale is not None: inset=inset*scale
    points=[]
    for u,v in inset:
        x,y=round(float(u)),round(float(v))
        patch=depth[max(0,y-1):y+2,max(0,x-1):x+2]
        valid=patch[np.isfinite(patch)&(patch>.15)&(patch<10.)]
        if len(valid)<4:return None
        z=float(np.median(valid))
        points.append([(u-k[0,2])*z/k[0,0],(v-k[1,2])*z/k[1,1],z])
    points=np.array(points)
    vectors=np.roll(points,-1,axis=0)-points
    lengths=np.linalg.norm(vectors,axis=1)
    if lengths.min()<=1e-8:return None
    unit=vectors/lengths[:,None]
    normal=np.cross(vectors[0],vectors[1])
    if np.linalg.norm(normal)<1e-8:return None
    normal/=np.linalg.norm(normal)
    if np.dot(normal,points.mean(axis=0))>0:normal=-normal
    return dict(normal=normal, size_m=float(np.median(lengths)/.76),
                minimum_edge_px=float(edges.min()), side_ratio=float(lengths.max()/lengths.min()),
                angle_error=float(np.max(np.abs(np.sum(unit*np.roll(unit,-1,axis=0),axis=1)))))


def square_marker_candidate(corners, depth, k, vertical_axis=None, geometry=None):
    """Metric square/vertical check without any physical size or ID whitelist."""
    geometry=marker_geometry(corners,depth,k) if geometry is None else geometry
    if geometry is None or geometry['side_ratio']>1.6 or geometry['angle_error']>=.45:return False
    if vertical_axis is not None:
        up=np.asarray(vertical_axis);up=up/np.linalg.norm(up)
        if abs(np.dot(geometry['normal'],up))>.35:return False
    return True


def quiet_zone_sides(corners, gray):
    """Check the white paper margin around the black ArUco border.

    Bright cabinet hardware against a dark door can decode as a low-entropy
    dictionary ID. It lacks the marker's surrounding white quiet zone.
    """
    import cv2
    c=np.asarray(corners,dtype=np.float32).reshape(4,2)
    h=cv2.getPerspectiveTransform(c,np.float32([[12,12],[112,12],[112,112],[12,112]]))
    patch=cv2.warpPerspective(gray,h,(125,125),borderMode=cv2.BORDER_CONSTANT,borderValue=0)
    black=np.median(np.r_[patch[16:23,25:100].ravel(),patch[101:108,25:100].ravel(),
                          patch[25:100,16:23].ravel(),patch[25:100,101:108].ravel()])
    white=np.percentile(patch[28:97,28:97],85)
    if white-black<40:return 0
    threshold=black+.6*(white-black)
    quiet=[patch[2:8,20:105],patch[117:123,20:105],patch[20:105,2:8],patch[20:105,117:123]]
    return int(sum(float(np.median(strip))>threshold for strip in quiet))


def phone_bezel(corners, gray):
    """Two opposite quiet sides and two aligned dark strips beyond the corners."""
    import cv2
    c = np.asarray(corners, np.float32).reshape(4, 2)
    dst = np.float32([[25,25],[125,25],[125,125],[25,125]])
    h = cv2.getPerspectiveTransform(c, dst)
    bounds = cv2.perspectiveTransform(np.float32([[[6,6],[144,6],[144,144],[6,144]]]), np.linalg.inv(h))[0]
    if np.any(bounds < 0) or np.any(bounds >= [gray.shape[1]-1, gray.shape[0]-1]): return False
    p = cv2.warpPerspective(gray, h, (151,151)).astype(float)
    sides = [np.rot90(p,i) for i in range(4)]
    b = np.median([s[29:36,38:113] for s in sides]); delta = np.percentile(p[41:110,41:110],85)-b
    if delta < 40: return False
    white = [np.median(s[15:21,33:118]) > b+.6*delta for s in sides]
    if sum(white)!=2 or white[0]!=white[2]: return False
    # Search a common offset on BOTH sides. Strip ends must remain dark
    # beyond both marker corners; black image padding cannot qualify.
    for offset in range(7,16):
        bands = [s[25-offset-3:25-offset,21:130] for s,w in zip(sides,white) if not w]
        if all(np.percentile(a,90)<b+.38*delta and np.ptp(np.percentile(a,[10,90]))<.32*delta
               and max(np.median(a[:,:4]),np.median(a[:,-4:]))<b+.38*delta for a in bands): return True
    return False


def phone_view(history, stamp, xyz, camera_xy):
    """Independent acquisition stamps, consistent centre and actual camera baseline."""
    xyz=np.asarray(xyz); ray=np.asarray(camera_xy)-xyz[:2]
    if np.linalg.norm(ray)<.01 or not np.all(np.isfinite(ray)): return False
    if history and stamp<=history[-1][0]: return False
    history[:] = [v for v in history if stamp-v[0]<=120 and np.linalg.norm(v[1]-xyz)<=.15][-255:]
    direction=ray/np.linalg.norm(ray); history.append((stamp,xyz.copy(),direction))
    return len(history)>=5 and stamp-history[0][0]>=.8 and any(v[2]@direction <= math.cos(math.radians(15)) for v in history)


def white_quiet_zone(corners,gray):
    return quiet_zone_sides(corners,gray)>=3


def transform_point(point, translation, quaternion):
    x, y, z, w = quaternion
    q = np.array([x, y, z], float)
    p = np.asarray(point, float)
    return p + 2 * np.cross(q, np.cross(q, p) + w * p) + np.asarray(translation)


def cell_to_world(row, col, resolution, origin):
    x, y = (col + .5) * resolution, (row + .5) * resolution
    ox, oy, yaw = origin
    return np.array([ox + math.cos(yaw)*x - math.sin(yaw)*y,
                     oy + math.sin(yaw)*x + math.cos(yaw)*y])


def cells_to_world(rows, cols, resolution, origin):
    """Vectorized cell centres, preserving row-major order and rotated origins."""
    x, y = (np.asarray(cols)+.5)*resolution, (np.asarray(rows)+.5)*resolution
    ox, oy, yaw = origin
    cs, sn = math.cos(yaw), math.sin(yaw)
    return np.column_stack((ox+cs*x-sn*y, oy+sn*x+cs*y))


def world_to_cell(xy, resolution, origin):
    dx, dy = np.asarray(xy) - origin[:2]
    a = origin[2]
    return (int(math.floor((-math.sin(a)*dx + math.cos(a)*dy) / resolution)),
            int(math.floor((math.cos(a)*dx + math.sin(a)*dy) / resolution)))


def safe_grid(grid, resolution, robot_xy, origin, clearance=.30):
    # Unknown cells are not traversable. Obstacles alone define robot clearance.
    free = (grid >= 0) & (grid < 65)
    safe = free & (ndimage.distance_transform_edt(grid < 65) * resolution > clearance)
    r, c = world_to_cell(robot_xy, resolution, origin)
    if not (0 <= r < grid.shape[0] and 0 <= c < grid.shape[1]):
        return np.zeros_like(safe)
    labels, _ = ndimage.label(safe)
    lab = labels[r, c]
    if not lab:
        # A scan originates at the lidar, so a few cells under the base can
        # remain unknown. Seed a nearby safe cell within the robot footprint.
        cells = np.argwhere(safe)
        if len(cells):
            distances = np.linalg.norm(cells-np.array([r, c]), axis=1)*resolution
            nearest = int(np.argmin(distances))
            if distances[nearest] <= .35:
                lab = labels[tuple(cells[nearest])]
    if not lab:
        return np.zeros_like(safe)
    return labels == lab


def geodesic_field(reachable, resolution, origin, robot):
    """Shortest collision-free 8-connected distances; diagonal corner cutting forbidden."""
    distance = np.full(reachable.shape, np.inf)
    cells = np.argwhere(reachable)
    if not len(cells):
        return distance
    rc = np.asarray(world_to_cell(robot, resolution, origin))
    nearest = int(np.argmin(np.linalg.norm(cells-rc, axis=1)))
    start = cells[nearest]
    if np.linalg.norm(start-rc)*resolution > .35:
        return distance
    h, w = reachable.shape
    ids = np.arange(h*w).reshape(h, w)
    starts, ends, weights = [], [], []
    for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
        r0, r1 = max(0, -dr), min(h, h-dr)
        c0, c1 = max(0, -dc), min(w, w-dc)
        valid = reachable[r0:r1, c0:c1]&reachable[r0+dr:r1+dr, c0+dc:c1+dc]
        if dr and dc:
            valid = valid&reachable[r0+dr:r1+dr, c0:c1]&reachable[r0:r1, c0+dc:c1+dc]
        a, b = ids[r0:r1, c0:c1][valid], ids[r0+dr:r1+dr, c0+dc:c1+dc][valid]
        starts.append(a); ends.append(b)
        weights.append(np.full(len(a), resolution*math.hypot(dr, dc)))
    graph = coo_matrix((np.concatenate(weights), (np.concatenate(starts), np.concatenate(ends))),
                       shape=(h*w, h*w)).tocsr()
    result = dijkstra(graph, directed=False, indices=int(ids[tuple(start)]))
    distance[:] = result.reshape(h, w)
    return distance


def frontier_goals(grid, resolution, origin, robot_xy, visited=()):
    """Reachable, inflated free cells near unknown boundaries, scored by information gain."""
    reachable = safe_grid(grid, resolution, robot_xy, origin)
    path_distance = geodesic_field(reachable, resolution, origin, robot_xy)
    unknown = grid < 0
    near_unknown = ndimage.maximum_filter(unknown.astype(np.uint8), size=5) > 0
    front = reachable & near_unknown
    labels, n = ndimage.label(front, structure=np.ones((3, 3)))
    gain = ndimage.uniform_filter(unknown.astype(float), size=21)
    candidates = []
    for label in range(1, n + 1):
        cells = np.argwhere(labels == label)
        if len(cells) < 3:
            continue
        # A frontier can surround the robot. Its centroid then lies under the
        # robot and is not a useful representative. Score actual frontier cells.
        points = cells_to_world(cells[:, 0], cells[:, 1], resolution, origin)
        distances = path_distance[cells[:, 0], cells[:, 1]]
        eligible = np.isfinite(distances)&(distances >= .55)
        for v in visited:
            eligible &= np.linalg.norm(points-np.asarray(v), axis=1) >= .55
        if not np.any(eligible):
            continue
        scores = (1 + 5*gain[cells[:,0], cells[:,1]] + min(len(cells),150)/100.) / (1+.45*distances)
        scores[~eligible] = -np.inf
        best = int(np.argmax(scores))
        candidates.append((float(scores[best]), points[best]))
    return [xy for _, xy in sorted(candidates, key=lambda item: item[0], reverse=True)]


def line_of_sight(grid, resolution, origin, start, target, endpoint_margin=.20):
    """Known free sightline, excluding the target's own supporting surface."""
    start, target = np.asarray(start), np.asarray(target)
    distance = np.linalg.norm(target-start)
    if distance <= endpoint_margin:
        return True
    t = np.arange(0., distance-endpoint_margin, resolution*.5)/distance
    points = start[None, :]+t[:, None]*(target-start)[None, :]
    cs, sn = math.cos(origin[2]), math.sin(origin[2])
    delta = points-np.asarray(origin[:2])
    col = np.floor((cs*delta[:, 0]+sn*delta[:, 1])/resolution).astype(int)
    row = np.floor((-sn*delta[:, 0]+cs*delta[:, 1])/resolution).astype(int)
    inside = (row >= 0)&(row < grid.shape[0])&(col >= 0)&(col < grid.shape[1])
    return bool(inside.all() and np.all((grid[row, col] >= 0)&(grid[row, col] < 65)))


def approach_goal(grid, resolution, origin, robot_xy, target_xy, standoff=1.1,
                  require_visibility=False, surface_normal=None, view_bearing=0.):
    reachable = safe_grid(grid, resolution, robot_xy, origin)
    cells = np.argwhere(reachable)
    if len(cells) == 0:
        return None
    # Prefer a visible-side point along the current viewing ray, allowing nearby alternatives.
    robot, target = np.asarray(robot_xy), np.asarray(target_xy)
    direction = robot-target if surface_normal is None else np.asarray(surface_normal, float).copy()
    direction /= max(np.linalg.norm(direction), 1e-6)
    cs,sn=math.cos(view_bearing),math.sin(view_bearing)
    view_direction=np.array([[cs,-sn],[sn,cs]])@direction
    desired = target + standoff*view_direction
    points = cells_to_world(cells[:, 0], cells[:, 1], resolution, origin)
    distances = np.linalg.norm(points-target, axis=1)
    good = (distances > .65) & (distances < 1.8)
    if surface_normal is not None:
        good &= ((points-target)@direction)/np.maximum(distances,1e-6)>.7
    if not np.any(good):
        return None
    points = points[good]
    score = np.linalg.norm(points-desired, axis=1) + .15*np.linalg.norm(points-robot, axis=1)
    if not require_visibility:
        return points[np.argmin(score)]
    # Check a short list instead of raycasting every free cell.
    for index in np.argsort(score)[:80]:
        if line_of_sight(grid, resolution, origin, points[index], target):
            return points[index]
    return None


def occupancy_to_pgm(grid):
    image = np.full(grid.shape, 205, np.uint8)
    image[(grid >= 0) & (grid <= 25)] = 254
    image[grid >= 65] = 0
    return np.flipud(image)


def sample_reachable_cells(reachable,resolution,spacing=.8,fine_spacing=.2):
    """Cover safe pockets even when a fixed coarse lattice misses them entirely.

    One actual reachable cell represents every populated coarse bin. Add finer
    representatives near the boundary of inflated free space, where camera
    viewpoints between furniture are easily missed by an 80 cm lattice.
    """
    cells=np.argwhere(reachable)
    if not len(cells):return np.empty((0,2),dtype=int)
    def representatives(selected,metres):
        step=max(1,round(metres/resolution))
        bins=(selected[:,0]//step)*math.ceil(reachable.shape[1]/step)+selected[:,1]//step
        score=np.sum((selected%step-(step-1)/2)**2,axis=1)
        order=np.lexsort((score,bins));first=np.r_[True,np.diff(bins[order])!=0]
        return selected[order[first]]
    coarse=representatives(cells,spacing)
    distance=ndimage.distance_transform_edt(reachable)*resolution
    boundary=cells[distance[cells[:,0],cells[:,1]]<=.25]
    fine=representatives(boundary,fine_spacing) if len(boundary) else np.empty((0,2),int)
    return np.unique(np.vstack([coarse,fine]),axis=0)


def coverage_goals(grid, resolution, origin, robot, observed, attempted=()):
    """Continue visual search after LiDAR frontiers disappear, using only mapped free space.

    A complete range map does not imply that the RGB camera has viewed nearby
    targets. Choose a reachable viewpoint outside past full-scan neighbourhoods.
    """
    reachable=safe_grid(grid,resolution,robot,origin)
    cells=sample_reachable_cells(reachable,resolution,spacing=.4)
    rows,cols=cells[:,0],cells[:,1]
    if not len(rows):return []
    points=cells_to_world(rows,cols,resolution,origin)
    seen=np.array(list(observed) or [robot])
    novelty=np.min(np.linalg.norm(points[:,None,:]-seen[None,:,:],axis=2),axis=1)
    good=novelty>2.2
    if len(attempted):
        good &= np.min(np.linalg.norm(points[:,None,:]-np.asarray(attempted)[None,:,:],axis=2),axis=1)>.65
    points=points[good]
    if not len(points):return []
    return list(points[np.argsort(np.linalg.norm(points-robot,axis=1))[:5]])


def structure_viewpoints(grid,resolution,origin,robot,target):
    """Inspect other sides of a compact mapped support after finding a marker.

    Component shape comes only from live occupied cells. Long walls are excluded;
    every candidate must belong to connected known free space and see its face.
    """
    occupied=grid>=65
    labels,_=ndimage.label(occupied,structure=np.ones((3,3)))
    cells=np.argwhere(occupied)
    if not len(cells):return None,[]
    world=cells_to_world(cells[:,0],cells[:,1],resolution,origin)
    nearest=int(np.argmin(np.linalg.norm(world-np.asarray(target),axis=1)))
    if np.linalg.norm(world[nearest]-target)>.35:return None,[]
    component=labels==labels[tuple(cells[nearest])]
    rows,cols=np.nonzero(component)
    r0,r1,c0,c1=rows.min(),rows.max(),cols.min(),cols.max()
    dimensions=np.array([r1-r0+1,c1-c0+1])*resolution
    if dimensions.max()>2.5 or dimensions.max()<.25:return None,[]
    rm,cm=(r0+r1)/2,(c0+c1)/2
    centre=cell_to_world(rm,cm,resolution,origin)
    reachable=safe_grid(grid,resolution,robot,origin)
    distance=geodesic_field(reachable,resolution,origin,robot)
    rr,cc=np.nonzero(reachable)
    points=cells_to_world(rr,cc,resolution,origin)
    if not len(points):return centre,[]
    # Four face centres; the current face is skipped if already nearby.
    faces=((rm,c0-.5,0,-1),(rm,c1+.5,0,1),(r0-.5,cm,-1,0),(r1+.5,cm,1,0))
    result=[]
    for r,c,dr,dc in faces:
        face=cell_to_world(r,c,resolution,origin)
        normal=cell_to_world(r+dr,c+dc,resolution,origin)-face
        normal/=np.linalg.norm(normal)
        desired=face+1.4*normal
        offset=np.linalg.norm(points-desired,axis=1)
        valid=(offset<.45)&(np.linalg.norm(points-np.asarray(robot),axis=1)>.7)
        valid&=((points-face)@normal)>1.15
        valid&=np.isfinite(distance[rr,cc])
        indices=np.flatnonzero(valid)
        score=offset[indices]+.1*distance[rr[indices],cc[indices]]
        for index in indices[np.argsort(score)[:12]]:
            xy=points[index]
            if line_of_sight(grid,resolution,origin,xy,face):
                result.append((float(distance[rr[index],cc[index]]),xy,face))
                break
    result.sort(key=lambda v:v[0])
    return centre,[(xy,face) for _,xy,face in result[:3]]


class VisibilityPlanner:
    """Lightweight occlusion-aware NBV adaptation; no simulator truth input.

    Actual RGB-D surface hits populate memory. The 2-D live occupancy grid
    predicts visibility of floor-reaching structures when ranking viewpoints.
    This is deliberately not the human reconstruction pipeline of OA-NBV.
    """
    def __init__(self, cell_size=.15, max_range=2.0):
        self.cell_size, self.max_range = cell_size, max_range
        self.seen = set()
        self.angles = np.arange(72)*2*math.pi/72

    def observe_points(self, points):
        points = np.asarray(points)
        if not len(points):
            return
        keys = np.floor(points[:, :2]/self.cell_size).astype(int)
        self.seen.update(map(tuple, keys))

    def novel_mask(self, points):
        if not self.seen:return np.ones(len(points),dtype=bool)
        keys = np.floor(np.asarray(points)/self.cell_size).astype(int)
        return np.array([not any((x+dx, y+dy) in self.seen
                                for dx in (-1, 0, 1) for dy in (-1, 0, 1))
                         for x, y in keys], dtype=bool)

    def surfaces(self, grid, resolution, origin, robot):
        steps = np.arange(.20, self.max_range, resolution*.8)
        directions = np.column_stack((np.cos(self.angles), np.sin(self.angles)))
        rays = np.asarray(robot)[None, None, :]+directions[:, None, :]*steps[None, :, None]
        delta = rays-np.asarray(origin[:2])
        cs, sn = math.cos(origin[2]), math.sin(origin[2])
        cols = np.floor((cs*delta[:, :, 0]+sn*delta[:, :, 1])/resolution).astype(int)
        rows = np.floor((-sn*delta[:, :, 0]+cs*delta[:, :, 1])/resolution).astype(int)
        inside = (rows >= 0)&(rows < grid.shape[0])&(cols >= 0)&(cols < grid.shape[1])
        values = np.full(rows.shape, -1, dtype=np.int16)
        values[inside] = grid[rows[inside], cols[inside]]
        blocked = (values < 0)|(values >= 65)
        first = np.argmax(blocked, axis=1)
        hit = blocked.any(axis=1)&(values[np.arange(len(first)), first] >= 65)
        return self.angles[hit], rays[np.arange(len(first)), first][hit]

    def scan_angle(self, grid, resolution, origin, robot, yaw):
        angles, points = self.surfaces(grid, resolution, origin, robot)
        novel = self.novel_mask(points)
        angles = angles[novel]
        if not len(angles):
            return 0., 0
        half_fov = math.radians(38)  # conservative inner part of a 90-degree camera
        relative = (angles-yaw+math.pi)%(2*math.pi)-math.pi
        outside = np.abs(relative) > half_fov
        if not outside.any():
            return 0., int(len(angles))
        forward = float(np.max((relative[outside]-half_fov)%(2*math.pi)))
        backward = float(np.max((-relative[outside]-half_fov)%(2*math.pi)))
        turn = forward if forward <= backward else -backward
        # Small allowance for the final edge of the camera and action tolerance.
        return math.copysign(min(abs(turn)+.15, 2*math.pi), turn), int(len(angles))

    def goals(self, grid, resolution, origin, robot, attempted=()):
        reachable = safe_grid(grid, resolution, robot, origin)
        path_distance = geodesic_field(reachable, resolution, origin, robot)
        cells=sample_reachable_cells(reachable,resolution)
        rows,cols=cells[:,0],cells[:,1]
        points = cells_to_world(rows, cols, resolution, origin)
        if not len(points):
            return []
        distance = path_distance[rows, cols]
        eligible = np.isfinite(distance)&(distance > .8)
        for previous in attempted:
            eligible &= np.linalg.norm(points-np.asarray(previous), axis=1) > .65
        candidates = []
        for xy, dist in zip(points[eligible], distance[eligible]):
            angles, surfaces = self.surfaces(grid, resolution, origin, xy)
            unseen = surfaces[self.novel_mask(surfaces)]
            if not len(unseen):
                continue
            gain = len(np.unique(np.floor(unseen/self.cell_size).astype(int), axis=0))
            if gain >= 3:
                candidates.append((gain/(1.+.5*dist), xy))
        return [xy for _, xy in sorted(candidates, key=lambda item: item[0], reverse=True)[:5]]


def annotated_map_image(grid, resolution, origin, targets):
    import cv2
    image = cv2.cvtColor(occupancy_to_pgm(grid), cv2.COLOR_GRAY2BGR)
    image = cv2.resize(image, None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST)
    padding = 64
    image = cv2.copyMakeBorder(image, padding, padding, padding, padding,
                              cv2.BORDER_CONSTANT, value=(245,245,245))
    for target in targets:
        if not target.get('confirmed', False):
            continue
        row, col = world_to_cell([target['x'], target['y']], resolution, origin)
        at = (int((col+.5)*4)+padding, int((grid.shape[0]-row-.5)*4)+padding)
        cv2.circle(image, at, 7, (35,160,35), -1)
        cv2.putText(image, f"ID {target['id']}", (at[0]+8, at[1]-8),
                    cv2.FONT_HERSHEY_SIMPLEX, .6, (25,105,25), 2)
    return image
