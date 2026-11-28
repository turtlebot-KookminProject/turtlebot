"""마커 면의 위치와 방향을 이용해 접근 지점을 고르고 정지 상태의 RGB 촬영 품질을 검사한다."""
import math
from pathlib import Path
import cv2
import numpy as np
from scipy import ndimage
from .core import world_to_cell,cell_to_world,atomic_json,navigation_region


def surface_normal(depth,corners,K):
    poly=np.asarray(corners,float).reshape(4,2);center=poly.mean(axis=0)
    poly=np.round((poly-center)*.75+center).astype(np.int32)
    mask=np.zeros(depth.shape,np.uint8);cv2.fillConvexPoly(mask,poly,1)
    rows,cols=np.nonzero((mask>0)&np.isfinite(depth)&(depth>.15)&(depth<8.))
    if len(rows)<12:return None
    z=depth[rows,cols]
    med=float(np.median(z))
    keep=np.abs(z-med)<=max(.05,.08*med)
    rows,cols,z=rows[keep],cols[keep],z[keep]
    if len(rows)<12:return None
    stride=max(1,len(rows)//250);rows=rows[::stride];cols=cols[::stride];z=z[::stride]
    points=np.column_stack(((cols-K[0,2])*z/K[0,0],(rows-K[1,2])*z/K[1,1],z))
    _,singular,v=np.linalg.svd(points-points.mean(axis=0),full_matrices=False)
    if singular[1]<.005 or singular[2]/singular[1]>.30:return None
    normal=v[-1]
    if normal@points.mean(axis=0)>0:normal=-normal
    return normal


def pnp_surface_normal(corners,K):
    """마커 물리 크기를 가정하지 않고 정사각형 PnP로 카메라 기준 단위 법선을 추정한다."""
    img=np.asarray(corners,np.float64).reshape(4,2)
    if not np.isfinite(img).all():return None
    short_edge=float(np.min(np.linalg.norm(img-np.roll(img,1,axis=0),axis=1)))
    if short_edge<6.:return None
    obj=np.array([[-.5,-.5,0.],[.5,-.5,0.],[.5,.5,0.],[-.5,.5,0.]],np.float64)
    K64=np.asarray(K,np.float64).reshape(3,3)
    try:
        ok,rvec,tvec=cv2.solvePnP(obj,img,K64,None,flags=cv2.SOLVEPNP_IPPE)
    except cv2.error:
        return None
    if not ok or not np.isfinite(rvec).all() or not np.isfinite(tvec).all() or float(tvec[2,0])<=0.:
        return None
    proj,_=cv2.projectPoints(obj,rvec,tvec,K64,None)
    reproj=float(np.mean(np.linalg.norm(proj.reshape(4,2)-img,axis=1)))
    if reproj>max(3.,.08*short_edge):return None
    R,_=cv2.Rodrigues(rvec)
    normal=R[:,2]
    length=float(np.linalg.norm(normal))
    if not np.isfinite(length) or length<1e-6:return None
    normal=normal/length
    if float(normal@tvec.ravel())>0.:normal=-normal
    return normal


def quiet_zone_sides(corners,gray):
    """검은 ArUco 테두리 바깥쪽의 흰 여백(quiet zone)이 있는 변 개수(0~4)를 센다."""
    c=np.asarray(corners,dtype=np.float32).reshape(4,2)
    if not np.isfinite(c).all():return 0
    h=cv2.getPerspectiveTransform(c,np.float32([[12,12],[112,12],[112,112],[12,112]]))
    patch=cv2.warpPerspective(gray,h,(125,125),borderMode=cv2.BORDER_CONSTANT,borderValue=0)
    black=float(np.median(np.r_[
        patch[16:23,25:100].ravel(),patch[101:108,25:100].ravel(),
        patch[25:100,16:23].ravel(),patch[25:100,101:108].ravel(),
    ]))
    white=float(np.percentile(patch[28:97,28:97],85))
    if white-black<40.:return 0
    threshold=black+.55*(white-black)
    strips=(patch[2:8,20:105],patch[117:123,20:105],patch[20:105,2:8],patch[20:105,117:123])
    return int(sum(float(np.median(strip))>threshold for strip in strips))


def marker_shape_valid(corners,normal=None,R_cm=None,max_side_ratio=1.8,min_angle_deg=30.,max_angle_deg=150.):
    """가는 틈/창틀/바닥 반사 오탐을 걸러내기 위해 2D 사각형 비율·내각 및 수직면을 검증한다."""
    pts=np.asarray(corners,dtype=float).reshape(4,2)
    if not np.isfinite(pts).all():return False
    edges=np.linalg.norm(pts-np.roll(pts,1,axis=0),axis=1)
    min_e,max_e=float(np.min(edges)),float(np.max(edges))
    if min_e<1e-3 or max_e/min_e>max_side_ratio:return False
    for i in range(4):
        v1=pts[(i-1)%4]-pts[i];v2=pts[(i+1)%4]-pts[i]
        denom=float(np.linalg.norm(v1)*np.linalg.norm(v2))
        if denom<1e-6:return False
        cos_a=float(np.clip(np.dot(v1,v2)/denom,-1.,1.))
        deg=math.degrees(math.acos(cos_a))
        if not (min_angle_deg<=deg<=max_angle_deg):return False
    if normal is not None and R_cm is not None:
        world_n=np.asarray(R_cm,float)@np.asarray(normal,float)
        length=float(np.linalg.norm(world_n))
        if length>1e-6 and abs(float(world_n[2])/length)>.45:
            return False
    return True


def marker_view_goal(grid,resolution,origin,robot_xy,marker,radius=.32):
    """관측된 면의 바깥쪽 방향에서 마커와 거리를 둔, 도달 가능한 자유 공간을 찾는다."""
    if all(k in marker for k in ('normal_x','normal_y')):
        normal=np.array([marker['normal_x'],marker['normal_y']],float)
    elif 'observer_xy' in marker:
        normal=np.asarray(marker['observer_xy'],float)-np.array([marker['x'],marker['y']],float)
    else:
        return None
    if not np.isfinite(normal).all() or np.linalg.norm(normal)<.5:return None
    normal/=np.linalg.norm(normal);a=np.asarray(grid);free=(a>=0)&(a<=25)
    rr,cc=world_to_cell(*robot_xy,origin,resolution)
    safe, seed = navigation_region(a, resolution, (rr, cc), radius)
    if seed is None:
        return None
    labels, _ = ndimage.label(safe)
    reachable = labels == labels[seed]
    camera_offset=np.asarray(marker.get('camera_offset_xy',[0.,0.]),float)
    yaw_offset=float(marker.get('camera_yaw_offset',0.))
    preferred=float(np.clip(marker.get('desired_camera_distance',.9),.58,1.05))
    tangent=np.array([-normal[1],normal[0]])
    height_delta=abs(float(marker.get('z',0.))-float(marker.get('camera_height_m',marker.get('z',0.))))
    distances=list(dict.fromkeys((preferred,min(1.25,preferred+.15),max(.58,preferred-.1),.8,.7,.6)))
    # 마커 옆에 다른 벽이 있으면 면에 수직인 직선으로 접근하기 어렵다.
    # 카메라의 실제 장착 위치를 고려해 정면 주변의 부채꼴 범위에서 접근점을 찾는다.
    def search(dist_list, max_horiz_deg, max_3d_deg):
        for distance in dist_list:
            for lateral in (0.,.1,-.1,.2,-.2,.3,-.3):
                if math.atan2(abs(lateral),distance)>math.radians(max_horiz_deg):continue
                if math.atan2(math.hypot(lateral,height_delta),distance)>math.radians(max_3d_deg):continue
                camera=np.array([marker['x'],marker['y']])+normal*distance+tangent*lateral
                heading=math.atan2(marker['y']-camera[1],marker['x']-camera[0])-yaw_offset
                R=np.array([[math.cos(heading),-math.sin(heading)],[math.sin(heading),math.cos(heading)]])
                x,y=camera-R@camera_offset
                r,c=world_to_cell(x,y,origin,resolution)
                if 0<=r<a.shape[0] and 0<=c<a.shape[1] and reachable[r,c]:
                    x,y=cell_to_world(r,c,origin,resolution)
                    return {'x':x,'y':y,'yaw':heading,'distance':math.hypot(x-robot_xy[0],y-robot_xy[1]),
                            'camera_standoff_m':distance,'camera_lateral_m':lateral}
        return None
    goal=search(distances,14.,14.)
    if goal is not None:
        return goal
    # 카메라 높이보다 높거나 낮은 마커(예: 책상 위·상단 벽면)는 거리를 조금 늘려 수평 정면각을 확보한다.
    if height_delta>.20:
        elevated_dist=min(1.85,max(1.25,height_delta/math.tan(math.radians(22.))))
        far_distances=list(dict.fromkeys((elevated_dist,1.5,1.35,1.25,1.05,.9,.8)))
        return search(far_distances,14.,32.)
    return None


def marker_approach_goal(grid,resolution,origin,robot_xy,marker,radius=.32):
    """마커 정면이 아직 미탐사(-1)이거나 먼 경우, 마커 앞면 쪽 도달 가능한 자유공간을 고른다."""
    if not ('x' in marker and 'y' in marker):
        return None
    target=np.array([float(marker['x']),float(marker['y'])],float)
    robot=np.array([float(robot_xy[0]),float(robot_xy[1])],float)
    if not np.isfinite(target).all() or not np.isfinite(robot).all():
        return None
    to_robot=robot-target
    robot_dist=float(np.linalg.norm(to_robot))
    n_unit=None
    if all(k in marker for k in ('normal_x','normal_y')):
        n=np.array([float(marker['normal_x']),float(marker['normal_y'])],float)
        if np.isfinite(n).all() and np.linalg.norm(n)>=.5:
            n_unit=n/np.linalg.norm(n)
    obs_unit=None
    if 'observer_xy' in marker:
        to_obs=np.asarray(marker['observer_xy'],float)-target
        if np.isfinite(to_obs).all() and np.linalg.norm(to_obs)>=.5:
            obs_unit=to_obs/np.linalg.norm(to_obs)
    front_rays=[]
    if n_unit is not None:
        front_rays.append(n_unit)
    if obs_unit is not None and (n_unit is None or float(np.dot(obs_unit,n_unit))>.1):
        front_rays.append(obs_unit)
    front_ref=n_unit if n_unit is not None else obs_unit
    robot_unit=(to_robot/robot_dist) if robot_dist>=.5 else None
    robot_front_cos=float(np.dot(robot_unit,front_ref)) if (front_ref is not None and robot_unit is not None) else 1.
    on_front=(front_ref is None) or (robot_front_cos>=.70)
    if robot_dist<1.1 and on_front:
        return None
    rays=list(front_rays)
    if robot_unit is not None and (front_ref is None or robot_front_cos>.25):
        rays.append(robot_unit)
    if not rays:
        return None
    a=np.asarray(grid)
    rr,cc=world_to_cell(*robot_xy,origin,resolution)
    safe,seed=navigation_region(a,resolution,(rr,cc),radius)
    if seed is None:
        return None
    labels,_=ndimage.label(safe)
    reachable=labels==labels[seed]
    yaw_offset=float(marker.get('camera_yaw_offset',0.))

    def candidate_at(cand,lateral):
        r,c=world_to_cell(float(cand[0]),float(cand[1]),origin,resolution)
        if not (0<=r<a.shape[0] and 0<=c<a.shape[1] and reachable[r,c]):
            return None
        x,y=cell_to_world(r,c,origin,resolution)
        new_dist=math.hypot(x-target[0],y-target[1])
        step_dist=math.hypot(x-robot[0],y-robot[1])
        if new_dist<.45:
            return None
        cand_cos=float(np.dot(np.array([x-target[0],y-target[1]])/new_dist,front_ref)) if front_ref is not None else 1.
        heading=math.atan2(target[1]-y,target[0]-x)-yaw_offset
        return {'x':x,'y':y,'yaw':heading,'distance':step_dist,
                'camera_standoff_m':new_dist,'camera_lateral_m':lateral,
                'intermediate_approach':True},new_dist,step_dist,cand_cos

    if robot_dist>=1.65:
        max_d=min(robot_dist-.45,8.)
        for d in np.arange(1.2,max_d+.01,.25):
            for ray in rays:
                tangent=np.array([-ray[1],ray[0]])
                for lateral in (0.,.2,-.2,.4,-.4,.6,-.6):
                    res=candidate_at(target+ray*float(d)+tangent*lateral,lateral)
                    if res is None:
                        continue
                    goal,new_dist,step_dist,cand_cos=res
                    if new_dist<=robot_dist-.45 and step_dist>=.40 and cand_cos>.25:
                        return goal
    if (robot_dist<=2.4 or not on_front) and front_rays:
        for d in (1.05,1.25,1.45,1.65,1.85,.85):
            for ray in front_rays:
                tangent=np.array([-ray[1],ray[0]])
                for lateral in (0.,.2,-.2,.4,-.4):
                    res=candidate_at(target+ray*float(d)+tangent*lateral,lateral)
                    if res is None:
                        continue
                    goal,new_dist,step_dist,cand_cos=res
                    if step_dist>=.35 and cand_cos>.35 and (cand_cos>=robot_front_cos+.15 or new_dist<=robot_dist-.30):
                        return goal
    return None


def capture_quality(corners,width,height,point,normal,speed,angular_speed,stationary_seconds):
    poly=np.asarray(corners,float).reshape(4,2);point=np.asarray(point,float);normal=np.asarray(normal,float)
    center=poly.mean(axis=0);distance=float(np.linalg.norm(point))
    angle=math.degrees(math.acos(float(np.clip(-np.dot(normal,point)/max(distance,1e-6),-1,1))))
    p_xz=np.array([point[0],point[2]],float);n_xz=np.array([normal[0],normal[2]],float)
    horiz_denom=float(np.linalg.norm(p_xz)*np.linalg.norm(n_xz))
    angle_xz=math.degrees(math.acos(float(np.clip(-np.dot(n_xz,p_xz)/max(horiz_denom,1e-6),-1,1)))) if horiz_denom>1e-6 else angle
    elevated=abs(float(point[1]))>.22
    angle_ok=(angle<=15.) or (elevated and angle_xz<=15. and angle<=32.)
    max_dist=2.0 if elevated else 1.6
    centered=abs(center[0]/width-.5)<=.10
    visible=np.all(poly>4) and np.all(poly[:,0]<width-4) and np.all(poly[:,1]<height-4)
    okay=bool(centered and visible and .55<distance<max_dist and angle_ok and speed<.015 and abs(angular_speed)<.03 and stationary_seconds>=.75)
    return okay,{'distance_m':distance,'frontal_angle_deg':angle,'horizontal_angle_deg':angle_xz,'center_fraction':(center/[width,height]).tolist(),
                 'linear_speed_mps':float(speed),'angular_speed_radps':float(angular_speed),'stationary_seconds':float(stationary_seconds)}


def save_capture(directory,mid,image,metadata):
    directory=Path(directory)/'captures';directory.mkdir(parents=True,exist_ok=True)
    image_path=directory/f'marker_{mid}_rgb.png';info_path=directory/f'marker_{mid}.json'
    okay,encoded=cv2.imencode('.png',image)
    if not okay:raise OSError('RGB PNG encoding failed')
    temp=image_path.with_suffix('.png.tmp');temp.write_bytes(encoded.tobytes());temp.replace(image_path)
    atomic_json(info_path,metadata)
    return {'id':int(mid),'image':str(image_path),'metadata':str(info_path),'stamp':metadata['image_stamp']}
