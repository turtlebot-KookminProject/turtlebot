"""ROS에 의존하지 않는 기하 계산, 프런티어 선택, 결과 파일 저장."""
from collections import deque
import json
import math
from pathlib import Path
import numpy as np
from scipy import ndimage


def rotation(q):
    x,y,z,w = q
    n=math.sqrt(x*x+y*y+z*z+w*w)
    if n<1e-12: raise ValueError('Invalid quaternion')
    x,y,z,w=x/n,y/n,z/n,w/n
    return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
                     [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
                     [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])


def transform_point(point, translation, quaternion):
    return rotation(quaternion) @ np.asarray(point) + np.asarray(translation)


def world_to_cell(x,y,origin,resolution):
    ox,oy,yaw=origin;dx=x-ox;dy=y-oy
    return (math.floor((-math.sin(yaw)*dx+math.cos(yaw)*dy)/resolution),
            math.floor((math.cos(yaw)*dx+math.sin(yaw)*dy)/resolution))


def cell_to_world(row,col,origin,resolution):
    ox,oy,yaw=origin;x=(col+.5)*resolution;y=(row+.5)*resolution
    return ox+math.cos(yaw)*x-math.sin(yaw)*y, oy+math.sin(yaw)*x+math.cos(yaw)*y


def same_marker_position(a,b):
    """가까운 두 ID 관측이 같은 물리 표식일 수 있는 범위."""
    return math.dist(a,b)<=.12


def footprint_cells(grid, resolution, robot_cell, radius):
    """Return map cells whose centers fall inside the circular robot footprint."""
    row, col = robot_cell
    reach = math.ceil(radius / resolution)
    r0, r1 = max(0, row - reach), min(grid.shape[0], row + reach + 1)
    c0, c1 = max(0, col - reach), min(grid.shape[1], col + reach + 1)
    rows, cols = np.ogrid[r0:r1, c0:c1]
    inside = np.hypot(rows - row, cols - col) * resolution < radius
    return grid[r0:r1, c0:c1][inside]


def forward_escape_clear(grid, resolution, origin, pose, radius, distance, scan_clear=None):
    """Check the straight swept footprint, allowing unknown cells only under the stationary robot."""
    x, y, yaw = pose
    row, col = world_to_cell(x, y, origin, resolution)
    cells = math.ceil((radius + distance) / resolution) + 1
    if not (cells <= row < grid.shape[0] - cells and cells <= col < grid.shape[1] - cells):
        return False
    rows, cols = np.ogrid[row-cells:row+cells+1, col-cells:col+cells+1]
    ox, oy, map_yaw = origin
    local_x = (cols + .5) * resolution
    local_y = (rows + .5) * resolution
    dx = ox + math.cos(map_yaw) * local_x - math.sin(map_yaw) * local_y - x
    dy = oy + math.sin(map_yaw) * local_x + math.cos(map_yaw) * local_y - y
    along = math.cos(yaw) * dx + math.sin(yaw) * dy
    across = -math.sin(yaw) * dx + math.cos(yaw) * dy
    swept = np.hypot(along - np.clip(along, 0., distance), across) <= radius
    current_footprint = np.hypot(along, across) <= radius
    limits = grid[row-cells:row+cells+1, col-cells:col+cells+1]
    if np.any(swept & (limits > 25)):
        return False
    unknown = swept & (limits < 0) & ~current_footprint
    return not np.any(unknown) or (
        scan_clear is not None and scan_clear(along[unknown], across[unknown], resolution)
    )


def scan_clears_cells(xs, ys, resolution, sensor_pose, ranges, angle_min, angle_step,
                      range_min, range_max):
    """Verify unknown grid cells using adjacent valid LiDAR rays past each cell."""
    if angle_step == 0 or len(ranges) < 2:
        return False
    x, y, yaw = sensor_pose
    dx, dy = xs - x, ys - y
    angles = (np.arctan2(dy, dx) - yaw - angle_min + math.pi) % (2 * math.pi) - math.pi
    span = (len(ranges) - 1) * abs(angle_step)
    full_circle = span >= 2 * math.pi - 2 * abs(angle_step)
    indices = angles / angle_step
    if full_circle:
        indices %= len(ranges)
    elif np.any((indices < 0) | (indices >= len(ranges) - 1)):
        return False
    before = np.floor(indices).astype(int)
    after = (before + 1) % len(ranges)
    rays = np.asarray(ranges)[np.stack((before, after))]
    distance = np.hypot(dx, dy)
    margin = resolution / math.sqrt(2)
    return bool(np.all((distance - margin >= range_min) &
                       np.all(np.isfinite(rays) & (rays <= range_max) &
                              (rays > distance + margin), axis=0)))



def navigation_region(grid, resolution, robot_cell, radius):
    """Build a known-free path mask and choose its start near the robot.

    Unknown cells do not inflate obstacles. When the robot center is unknown,
    search its existing footprint for a known-free seed without crossing occupied cells.
    """
    free = (grid >= 0) & (grid <= 25)
    clearance = ndimage.distance_transform_edt(np.pad(grid <= 25, 1))[1:-1, 1:-1] * resolution
    safe = free & (clearance >= radius)
    row, col = robot_cell
    if not (0 <= row < grid.shape[0] and 0 <= col < grid.shape[1]):
        return safe, None
    physical = max(.20, radius - .07)
    if clearance[robot_cell] < physical:
        return safe, None
    if safe[robot_cell]:
        return safe, robot_cell

    unknown_start = grid[robot_cell] < 0
    queue = deque([robot_cell])
    parents = {robot_cell: None}
    while queue:
        cell = queue.popleft()
        if safe[cell]:
            seed = cell
            while cell is not None and free[cell]:
                safe[cell] = True
                seed, cell = cell, parents[cell]
            return safe, seed
        r, c = cell
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nr, nc = r + dr, c + dc
            neighbor = (nr, nc)
            if (neighbor in parents or not (0 <= nr < grid.shape[0] and 0 <= nc < grid.shape[1])
                    or clearance[neighbor] < physical):
                continue
            offset = math.hypot(nr - row, nc - col) * resolution
            if offset <= .35 and (free[neighbor] or
                                  (unknown_start and grid[cell] < 0 and offset <= physical)):
                parents[neighbor] = cell
                queue.append(neighbor)
    return safe, None


def navigation_mask(grid, resolution, robot_cell, radius):
    return navigation_region(grid, resolution, robot_cell, radius)[0]


class TravelHistory:
    """격자의 원점이 달라져도 이동 기록을 유지하도록 지도 좌표계의 셀에 저장한다."""

    def __init__(self, spacing=.25, sample_spacing=5.):
        self.spacing = spacing
        self.counts = {}
        self.sample_spacing = sample_spacing
        self.samples = []
        self.last = None
        self.distance = 0.
        self.revisited_distance = 0.

    def update(self, x, y):
        point = (x, y)
        key = tuple(math.floor(v/self.spacing) for v in point)
        if self.last is None:
            self.counts[key] = 1
            self.samples.append(point)
        else:
            previous, previous_key = self.last
            distance = math.dist(previous, point)
            if distance > 1.:
                # 위치 추정이 갑자기 보정되며 생긴 좌표 차이는 이동 거리로 세지 않는다.
                self.counts.setdefault(key, 1)
            elif distance >= .035:
                previous_distance = self.distance
                self.distance += distance
                # 구간 끝에 찍지 않고 누적 거리가 5m 배수에 도달하는 위치를 보간한다.
                while len(self.samples)*self.sample_spacing <= self.distance:
                    fraction = (len(self.samples)*self.sample_spacing-previous_distance)/distance
                    self.samples.append(tuple(a+fraction*(b-a) for a,b in zip(previous,point)))
                # 실제 궤적 구간을 이어, 놓친 중간 셀도 비용 씨앗에 포함한다.
                steps = math.ceil(distance/(self.spacing/2))
                for i in range(1,steps):
                    crossed = tuple(math.floor((a+(b-a)*i/steps)/self.spacing)
                                    for a,b in zip(previous,point))
                    if crossed != key:
                        self.counts.setdefault(crossed,1)
                if key != previous_key:
                    self.counts[key] = self.counts.get(key, 0) + 1
                if self.counts.get(key, 0) > 1:
                    self.revisited_distance += distance
            else:
                return
        self.last = point, key

    def multipliers(self, shape, origin, resolution, weight, *,
                    radius=5., sigma=5./3., captured_xy=(), capture_radius=3., capture_weight=.25):
        """방문 경로는 가우시안으로, 확정된 마커 주위는 선형으로 비용을 낮춘다."""
        if (weight <= 0. or not self.counts) and (capture_weight <= 0. or not captured_xy):
            return None
        from scipy.spatial import cKDTree

        rows, cols = np.indices(shape)
        x, y = (cols+.5)*resolution, (rows+.5)*resolution
        ox, oy, yaw = origin
        c, s = math.cos(yaw), math.sin(yaw)
        centers = np.stack((ox+c*x-s*y, oy+s*x+c*y), axis=-1)

        def falloff(points, spread):
            distances, _ = cKDTree(points).query(centers, distance_upper_bound=spread)
            return np.maximum(0., 1.-distances/spread)

        travel = np.zeros(shape)
        if weight > 0. and radius > 0. and sigma > 0.:
            for count in range(1,4):
                points = [((i+.5)*self.spacing,(j+.5)*self.spacing)
                          for (i,j), hits in self.counts.items() if hits >= count]
                if points:
                    distances, _ = cKDTree(points).query(centers, distance_upper_bound=radius)
                    smoothed = np.exp(-.5*(distances/sigma)**2)
                    np.maximum(travel, (count/3.)*smoothed, out=travel)
        capture = falloff(captured_xy,capture_radius) if captured_xy and capture_radius > 0. else 0.
        return 1. + max(0.,weight)*travel + max(0.,capture_weight)*capture


def grid_travel_distances(safe,start,resolution,*,with_predecessors=False,multipliers=None):
    """안전한 셀을 상하좌우로 잇고, 희소 그래프에서 다익스트라로 최저 이동 비용을 계산한다."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import dijkstra
    ids=np.arange(safe.size).reshape(safe.shape)
    horizontal=safe[:,:-1]&safe[:,1:];vertical=safe[:-1,:]&safe[1:,:]
    src=np.r_[ids[:,:-1][horizontal],ids[:-1,:][vertical]]
    dst=np.r_[ids[:,1:][horizontal],ids[1:,:][vertical]]
    weights = np.full(len(src), resolution, dtype=float)
    if multipliers is not None:
        cost = np.asarray(multipliers).ravel()
        weights *= .5 * (cost[src] + cost[dst])
    graph=csr_matrix((weights,(src,dst)),shape=(safe.size,safe.size))
    result = dijkstra(graph, directed=False, indices=int(ids[start]),
                      return_predecessors=with_predecessors)
    if with_predecessors:
        distances, predecessors = result
        return distances.reshape(safe.shape), predecessors
    return result.reshape(safe.shape)


def frontier_goals(grid, resolution, origin, robot_xy, radius=.28, min_cells=4, multipliers=None, *, min_distance=0.):
    """도달 가능한 안전 지점만 목표로 삼는다. 미탐색 셀과 점유 셀은 통과할 수 없다.

    자유 공간과 미탐색 영역의 경계를 묶고, 경계에서 여유를 둔 자유 셀을 고른다.
    이동 비용은 도달 가능한 셀을 따라 계산한다."""
    grid=np.asarray(grid);free=(grid>=0)&(grid<=25);unknown=grid<0
    robot_cell = world_to_cell(*robot_xy, origin, resolution)
    safe, seed = navigation_region(grid, resolution, robot_cell, radius)
    if seed is None:
        return []
    distance = grid_travel_distances(safe, seed, resolution, multipliers=multipliers)
    distance += math.hypot(seed[0] - robot_cell[0], seed[1] - robot_cell[1]) * resolution
    reachable = np.isfinite(distance)
    boundary=free & ndimage.binary_dilation(unknown)
    labels,n=ndimage.label(boundary)
    result=[]
    # 라이다 관측 가장자리에는 작은 경계 조각이 많이 생긴다.
    # 조각마다 전체 지도를 훑는 대신, 조각을 둘러싼 범위에
    # 후보까지의 최대 여유 거리를 더한 영역에서만 거리 변환을 계산한다.
    sizes=np.bincount(labels.ravel())
    bounds=ndimage.find_objects(labels)
    max_near=max(.8,radius*2.5)
    margin=math.ceil(max_near/resolution)+1
    for label,box in enumerate(bounds,1):
        if box is None or sizes[label]<min_cells:continue
        rows,cols=box
        r0=max(0,rows.start-margin);r1=min(grid.shape[0],rows.stop+margin)
        c0=max(0,cols.start-margin);c1=min(grid.shape[1],cols.stop+margin)
        local_labels=labels[r0:r1,c0:c1]
        cells=np.argwhere(local_labels==label)
        near=ndimage.distance_transform_edt(local_labels!=label)*resolution
        local_distance=distance[r0:r1,c0:c1]
        candidates=np.argwhere(reachable[r0:r1,c0:c1] & (local_distance>=min_distance) & (near<=max_near) & (near>=radius*.8))
        if not len(candidates):continue
        costs=local_distance[candidates[:,0],candidates[:,1]]+3*near[candidates[:,0],candidates[:,1]]
        lr,lc=candidates[np.argmin(costs)];r,c=lr+r0,lc+c0
        x,y=cell_to_world(r,c,origin,resolution)
        fr,fc=cells.mean(axis=0)+[r0,c0];fx,fy=cell_to_world(fr,fc,origin,resolution)
        result.append({'x':x,'y':y,'yaw':math.atan2(fy-y,fx-x),'gain':len(cells),
                       'distance':float(distance[r,c]),'score':len(cells)**.5/(1+distance[r,c])})
    return sorted(result,key=lambda p:p['score'],reverse=True)


def depth_point(depth, corners, K, min_depth=.15, max_depth=8.):
    """RGB에 맞춰 정합한 깊이 영상에서 마커 테두리 안쪽만 사용한다. 마커 크기는 가정하지 않는다."""
    import cv2
    poly=np.asarray(corners,dtype=float).reshape(4,2);u,v=poly.mean(axis=0)
    poly=np.round((poly-[u,v])*.5+[u,v]).astype(np.int32)
    mask=np.zeros(depth.shape,dtype=np.uint8);cv2.fillConvexPoly(mask,poly,1)
    values=depth[(mask>0)&np.isfinite(depth)&(depth>min_depth)&(depth<max_depth)]
    if len(values)<9:return None
    z=float(np.median(values))
    if float(np.median(np.abs(values-z)))>.08:return None
    fx,fy,cx,cy=K[0,0],K[1,1],K[0,2],K[1,2]
    if fx<=0 or fy<=0:return None
    return np.array([(u-cx)*z/fx,(v-cy)*z/fy,z])


def save_grid(directory, grid, resolution, origin):
    """ROS 지도 서버의 3값 규칙을 따른다. 이미지 행을 뒤집고 YAML 원점은 유지한다."""
    import yaml
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    a=np.asarray(grid);pixels=np.full(a.shape,205,np.uint8);pixels[(a>=0)&(a<=25)]=254;pixels[a>=65]=0
    # 점유 여부가 불확실한 셀은 3값 지도에서 미탐색으로 저장한다.
    pgm=f'P5\n{a.shape[1]} {a.shape[0]}\n255\n'.encode()+np.flipud(pixels).tobytes()
    (directory/'map.pgm.tmp').write_bytes(pgm);(directory/'map.pgm.tmp').replace(directory/'map.pgm')
    info={'image':'map.pgm','mode':'trinary','resolution':float(resolution),
          'origin':list(map(float,origin)),'negate':0,'occupied_thresh':.65,'free_thresh':.196}
    (directory/'map.yaml.tmp').write_text(yaml.safe_dump(info,sort_keys=False));(directory/'map.yaml.tmp').replace(directory/'map.yaml')


def atomic_json(path, value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp');temp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');temp.replace(path)


def inspection_goals(grid,resolution,origin,robot_xy,radius=.28,spacing=.8):
    """현재 관측한 지도에서 카메라 관측 후보를 만든다. 시뮬레이터 정답 좌표는 사용하지 않는다.

    라이다가 한 위치에서 방을 넓게 그려도 카메라에는 마커가 안 보일 수 있다.
    이미 관측한 면에서 2m 이내의 안전한 셀을 표본으로 고른다."""
    a=np.asarray(grid);free=(a>=0)&(a<=25)
    rr,cc=world_to_cell(*robot_xy,origin,resolution)
    safe, seed = navigation_region(a, resolution, (rr, cc), radius)
    if seed is None:
        return []
    distances = grid_travel_distances(safe, seed, resolution)
    distances += math.hypot(seed[0] - rr, seed[1] - cc) * resolution
    reachable = np.isfinite(distances)
    occupied=a>=65
    if not occupied.any():return []
    surface_distance,indices=ndimage.distance_transform_edt(~occupied,return_indices=True)
    step=max(1,int(spacing/resolution));result=[]
    for r in range(step//2,a.shape[0],step):
        for c in range(step//2,a.shape[1],step):
            distance=surface_distance[r,c]*resolution
            if not reachable[r,c] or not (.45<distance<1.8):continue
            x,y=cell_to_world(r,c,origin,resolution);sr,sc=indices[:,r,c];sx,sy=cell_to_world(sr,sc,origin,resolution)
            d=float(distances[r,c])
            result.append({'x':x,'y':y,'yaw':math.atan2(sy-y,sx-x),'distance':d,'score':1/(1+d),'gain':0})
    return sorted(result,key=lambda p:p['score'],reverse=True)


class LandmarkTrack:
    """가까운 관측으로 위치를 추정하고, 불확실성과 추정값 재설정을 보수적으로 처리한다.

    연속 프레임은 SLAM 오차를 공유하므로 거리에 따른 공분산 하한을 두고 프레임 수로 나누지 않는다.
    추정값을 재설정하려면 더 가까운 관측에서 일관된 위치가 반복돼야 한다."""
    def __init__(self):
        self.samples=deque(maxlen=30)
        self.rejected=deque(maxlen=12)
        self.generation=0
        self.last_reset=False

    def __len__(self):return len(self.samples)

    @property
    def point(self):return np.median(np.array([p for p,_ in self.samples]),axis=0)

    @property
    def covariance(self):
        if not self.samples:return np.eye(3)
        points=np.array([p for p,_ in self.samples]);delta=points-self.point
        # 관측값의 강건한 산포에 위치 추정과 깊이 오차의 공통 하한을 더한다.
        scatter=(delta.T@delta)/max(1,len(points))
        sigma=.05+.015*min(d for _,d in self.samples)**2
        return scatter+np.eye(3)*sigma**2

    def observe(self,point,distance,stamp=None):
        self.last_reset=False
        point=np.asarray(point,dtype=float)
        if point.shape!=(3,) or not np.all(np.isfinite(point)) or not math.isfinite(distance) or distance<=0:return False
        if self.samples:
            best=min(d for _,d in self.samples)
            # 먼 곳에서 얻은 불일치 관측으로 가까운 측정값을 덮어쓰지 않는다.
            if distance>best*1.25:return False
            delta=point-self.point
            noise=np.eye(3)*(.05+.015*distance**2)**2
            mahalanobis=float(delta@np.linalg.solve(self.covariance+noise,delta))
            if np.linalg.norm(delta)>.5 or mahalanobis>11.345:
                if stamp is None or not math.isfinite(stamp):return False
                # 미확정 단발 원거리 관측이 자리를 선점한 경우, 훨씬 가까운 일관된 2회 관측으로 즉시 재설정한다.
                fast_closer=len(self.samples)==1 and distance<best*.75
                max_gap=2.5 if fast_closer else 1.
                max_jitter=.30 if fast_closer else .12
                min_count=2 if fast_closer else 5
                min_span=.25 if fast_closer else .8
                if self.rejected and (stamp<=self.rejected[-1][2] or
                    stamp-self.rejected[-1][2]>max_gap or np.linalg.norm(point-self.rejected[-1][0])>max_jitter):
                    self.rejected.clear()
                self.rejected.append((point.copy(),float(distance),float(stamp)))
                if len(self.rejected)<min_count or stamp-self.rejected[0][2]<min_span:return False
                # 일치하지 않는 위치가 일관되게 관측되면 다시 추정할 수 있어야 한다.
                # 관측 기록은 추정 세대별로 보존한다.
                self.samples=deque(((p,d) for p,d,_ in self.rejected),maxlen=30)
                self.rejected.clear();self.generation+=1;self.last_reset=True
                return True
        self.rejected.clear()
        self.samples.append((point.copy(),float(distance)))
        best=min(d for _,d in self.samples)
        self.samples=deque(((p,d) for p,d in self.samples if d<=best*1.25),maxlen=30)
        return True


class NavigationProgress:
    """고정된 목표 제한시간 대신 남은 경로가 줄어드는지로 진행 여부를 판단한다.

    입력 시각은 호출 측 ROS 시계(시뮬레이션 또는 실시간)를 쓴다.
    전체 임무 제한시간은 별도의 실제 경과시간으로 계산한다."""
    def __init__(self, now, minimum_progress=.1):
        self.best_distance=math.inf
        self.last_progress=now
        self.minimum_progress=minimum_progress

    def update(self, distance, now):
        if math.isfinite(distance) and distance>=0 and self.best_distance-distance>=self.minimum_progress:
            self.best_distance=distance
            self.last_progress=now

    def stalled(self, now, timeout):
        return now-self.last_progress>timeout


def reliable_marker_hint(marker):
    """불확실성이 낮은 관측이 반복되면 재방문 후보로만 사용한다."""
    cov=np.asarray(marker.get('covariance',[]),dtype=float)
    return bool(marker.get('observations',0)>=3 and cov.shape==(3,3) and
                np.all(np.isfinite(cov)) and np.all(np.linalg.eigvalsh(cov)>=0.) and np.trace(cov)<=.5)
