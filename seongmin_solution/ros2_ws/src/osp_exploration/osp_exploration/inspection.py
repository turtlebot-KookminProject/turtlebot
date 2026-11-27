"""마커 면의 위치와 방향을 이용해 접근 지점을 고르고 정지 상태의 RGB 촬영 품질을 검사한다."""
import math
from pathlib import Path
import cv2
import numpy as np
from scipy import ndimage
from .core import world_to_cell,cell_to_world,atomic_json,navigation_region


def surface_normal(depth,corners,K):
    poly=np.asarray(corners,float).reshape(4,2);center=poly.mean(axis=0)
    poly=np.round((poly-center)*.5+center).astype(np.int32)
    mask=np.zeros(depth.shape,np.uint8);cv2.fillConvexPoly(mask,poly,1)
    rows,cols=np.nonzero((mask>0)&np.isfinite(depth)&(depth>.15)&(depth<8.))
    if len(rows)<16:return None
    stride=max(1,len(rows)//250);rows=rows[::stride];cols=cols[::stride];z=depth[rows,cols]
    points=np.column_stack(((cols-K[0,2])*z/K[0,0],(rows-K[1,2])*z/K[1,1],z))
    _,singular,v=np.linalg.svd(points-points.mean(axis=0),full_matrices=False)
    if singular[1]<.005 or singular[2]/singular[1]>.15:return None
    normal=v[-1]
    if normal@points.mean(axis=0)>0:normal=-normal
    return normal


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
    for distance in distances:
        for lateral in (0.,.1,-.1,.2,-.2,.3,-.3):
            if math.atan2(math.hypot(lateral,height_delta),distance)>math.radians(14.):continue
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


def capture_quality(corners,width,height,point,normal,speed,angular_speed,stationary_seconds):
    poly=np.asarray(corners,float).reshape(4,2);point=np.asarray(point,float)
    center=poly.mean(axis=0);distance=float(np.linalg.norm(point))
    angle=math.degrees(math.acos(float(np.clip(-np.dot(normal,point)/max(distance,1e-6),-1,1))))
    centered=abs(center[0]/width-.5)<=.10
    visible=np.all(poly>4) and np.all(poly[:,0]<width-4) and np.all(poly[:,1]<height-4)
    okay=bool(centered and visible and .55<distance<1.6 and angle<=15 and speed<.015 and abs(angular_speed)<.03 and stationary_seconds>=.75)
    return okay,{'distance_m':distance,'frontal_angle_deg':angle,'center_fraction':(center/[width,height]).tolist(),
                 'linear_speed_mps':float(speed),'angular_speed_radps':float(angular_speed),'stationary_seconds':float(stationary_seconds)}


def save_capture(directory,mid,image,metadata):
    directory=Path(directory)/'captures';directory.mkdir(parents=True,exist_ok=True)
    image_path=directory/f'marker_{mid}_rgb.png';info_path=directory/f'marker_{mid}.json'
    okay,encoded=cv2.imencode('.png',image)
    if not okay:raise OSError('RGB PNG encoding failed')
    temp=image_path.with_suffix('.png.tmp');temp.write_bytes(encoded.tobytes());temp.replace(image_path)
    atomic_json(info_path,metadata)
    return {'id':int(mid),'image':str(image_path),'metadata':str(info_path),'stamp':metadata['image_stamp']}
