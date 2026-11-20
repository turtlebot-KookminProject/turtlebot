#!/usr/bin/env python3
"""Reconstruct straight walls and semantic furniture from a 2-D measured map."""
import argparse,copy,hashlib,json,math,sys,zipfile
from io import BytesIO
from pathlib import Path
import xml.etree.ElementTree as E
import numpy as np
from PIL import Image
import yaml
from scipy import ndimage
ROOT=Path(__file__).resolve().parents[1];PROJECT=ROOT.parent
sys.path.insert(0,str(PROJECT/'ros2_ws/src/osp_exploration'))
from osp_exploration.sim_performance import write_mesh


def tag(parent,element,text=None,**attributes):
    element=E.SubElement(parent,element,{k:str(v) for k,v in attributes.items()})
    if text is not None:element.text=str(text)
    return element


def vector(values):return ' '.join(f'{float(x):.10g}' for x in values)


def rectangles(mask):
    """Exact union of occupied cells as vertically merged horizontal runs."""
    active={};result=[]
    for row in range(mask.shape[0]+1):
        runs=[]
        if row<mask.shape[0]:
            edges=np.diff(np.r_[False,mask[row],False].astype(np.int8))
            runs=list(zip(np.flatnonzero(edges==1).tolist(),np.flatnonzero(edges==-1).tolist()))
        current=set(runs)
        for key,start in list(active.items()):
            if key not in current:result.append((start,row,*key));del active[key]
        for key in runs:active.setdefault(key,row)
    return result


def box_visual(name,size,pose):
    v=E.Element('visual',name=name);tag(v,'pose',vector(pose));tag(tag(tag(v,'geometry'),'box'),'size',vector(size));return v


def add_box(link,name,size,pose,color,collision=True):
    for kind in ('visual','collision') if collision else ('visual',):
        node=tag(link,kind,name=name+'_'+kind);tag(node,'pose',vector(pose));tag(tag(tag(node,'geometry'),'box'),'size',vector(size))
        if kind=='visual':
            material=tag(node,'material');tag(material,'ambient',color);tag(material,'diffuse',color)


def static_link(world,name,pose=None):
    model=tag(world,'model',name=name);tag(model,'static','true')
    if pose is not None:tag(model,'pose',vector(pose))
    return tag(model,'link',name='body')


def pixel_world(rows,cols,shape,res,origin):
    x=(cols+.5)*res;y=(shape[0]-rows-.5)*res;ox,oy,angle=origin;c,s=math.cos(angle),math.sin(angle)
    return np.column_stack((ox+c*x-s*y,oy+s*x+c*y))


def build(config_path):
    config=json.loads(Path(config_path).read_text());archive=PROJECT/config['source_zip']
    if not archive.exists():archive=PROJECT.parent/config['source_zip']
    if not archive.exists():archive=PROJECT.parent/'team_solution'/config['source_zip']
    with zipfile.ZipFile(archive) as z:
        cfg=yaml.safe_load(z.read(config['map_entry']));image_path=str(Path(config['map_entry']).parent/cfg['image'])
        image_bytes=z.read(image_path);image=np.array(Image.open(BytesIO(image_bytes)))
        registration=json.loads(z.read(config['registration_entry']));reference=yaml.safe_load(z.read(config['reference_entry']))
        ref_image=np.array(Image.open(BytesIO(z.read(str(Path(config['reference_entry']).parent/reference['image'])))))
    probability=1-image.astype(np.float32)/255
    occupied=probability>=cfg['occupied_thresh'];free=probability<=cfg['free_thresh'];res=float(cfg['resolution'])
    # Rotate the supplied comparison frame by +90deg to make the main studio
    # horizontal. Translate only; the reference image footprint starts at (0,0).
    ref_to_world=[reference['origin'][1]+ref_image.shape[0]*reference['resolution'],-reference['origin'][0],math.pi/2]
    rx,ry,deg=registration['transform_xy_yaw_deg'];theta=math.radians(deg)+math.pi/2
    tx=ref_to_world[0]-ry;ty=ref_to_world[1]+rx
    ox,oy,old_yaw=cfg['origin'];origin=(tx+math.cos(theta)*ox-math.sin(theta)*oy,ty+math.sin(theta)*ox+math.cos(theta)*oy,theta+old_yaw)
    width=ref_image.shape[0]*reference['resolution'];height=ref_image.shape[1]*reference['resolution']
    rows,cols=np.indices(image.shape);xy=pixel_world(rows.ravel(),cols.ravel(),image.shape,res,origin).reshape(*image.shape,2)
    x=xy[:,:,0];y=xy[:,:,1];band=config['boundary_band_m']
    near_vertical=(np.abs(x)<band)|(np.abs(x-width)<band)
    near_horizontal=(np.abs(y)<band)|(np.abs(y-height)<band)
    wall=occupied&((near_vertical&(y>-band)&(y<height+band))|(near_horizontal&(x>-band)&(x<width+band)))
    furniture=occupied&~wall
    models=ROOT/'models/measured_studio_20261106';models.mkdir(parents=True,exist_ok=True)
    (models/'studio_final.pgm').write_bytes(image_bytes);(models/'studio_final.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False))
    tree=E.parse(ROOT/'worlds/kookmin_track.sdf');world=tree.getroot().find('world');world.set('name','measured_studio_20261106')
    for node in list(world):
        if node.tag in ('model','frame'):world.remove(node)
    physics=world.find('physics');physics.set('name','measured_10ms');physics.find('max_step_size').text='0.01'
    camera=world.find('gui/plugin/camera_pose')
    if camera is not None:camera.text=vector([width/2,height/2,config['camera_height_m'],0,math.pi/2,math.pi/2])
    all_known=xy[occupied|free];lo=all_known.min(axis=0)-2;hi=all_known.max(axis=0)+2
    floor=static_link(world,'measured_floor');add_box(floor,'floor',[*(hi-lo),.2],[*((lo+hi)/2),-.1,0,0,0],'.46 .47 .48 1')
    # Robust wall locations exclude the mapped corridor outside the studio.
    bounds=[float(np.median(x[occupied&(abs(x)<.65)&(y>2)&(y<10)])),
            float(np.median(x[occupied&(x>19)&(x<20.5)&(y>2)&(y<10)])),
            float(np.median(y[occupied&(y>-.2)&(y<.9)&(x>2)&(x<18)])),
            float(np.median(y[occupied&(y>11)&(y<12.2)&(x>2)&(x<18)]))]
    left,right,_,north=bounds; thickness=.16; h=config['wall_height_m']
    # Preserve the sustained southern recess in the measured SLAM, while
    # straightening each supported segment independently (not the whole side).
    def median_region(x0,x1,y0,y1,axis):
        a=xy[occupied&(x>x0)&(x<x1)&(y>y0)&(y<y1)]
        if len(a)<10:raise ValueError('Insufficient measured support for south boundary')
        return float(np.median(a[:,axis]))
    sx1=median_region(7.8,8.5,.15,.5,0)
    sx2=median_region(15.,15.9,.15,.5,0)
    south=median_region(9.,14.5,-.2,.3,1)
    shoulder=median_region(1.5,5.,.4,1.,1)
    bounds=[left,right,south,north]
    south_profile={'recess_start_x':sx1,'recess_end_x':sx2,'recess_y':south,'shoulder_y':shoulder,
        'evidence':'Median occupied cells from original registered studio_final.pgm; sampling windows recorded in generator. Piecewise axis-aligned approximation, not architectural ground truth.'}
    boundary_polygon=[[left,shoulder],[sx1,shoulder],[sx1,south],[sx2,south],[sx2,shoulder],[right,shoulder],[right,north],[left,north]]
    link=static_link(world,'straight_studio_walls')
    for name,size,pose in [
        ('west',[thickness,north-south+2*thickness,h],[left-thickness/2,(south+north)/2,h/2,0,0,0]),
        ('east',[thickness,north-south+2*thickness,h],[right+thickness/2,(south+north)/2,h/2,0,0,0]),
        ('south_left',[sx1-left,thickness,h],[(left+sx1)/2,shoulder-thickness/2,h/2,0,0,0]),
        ('south_recess',[sx2-sx1,thickness,h],[(sx1+sx2)/2,south-thickness/2,h/2,0,0,0]),
        ('south_right',[right-sx2,thickness,h],[(sx2+right)/2,shoulder-thickness/2,h/2,0,0,0]),
        ('south_step_left',[thickness,shoulder-south,h],[sx1-thickness/2,(shoulder+south)/2,h/2,0,0,0]),
        ('south_step_right',[thickness,shoulder-south,h],[sx2+thickness/2,(shoulder+south)/2,h/2,0,0,0]),
        ('north',[right-left,thickness,h],[(left+right)/2,north+thickness/2,h/2,0,0,0])]:
        add_box(link,name,size,pose,'.83 .82 .77 1')
    # Manhattan-aligned structural piers visible on the measured north wall.
    for i,px in enumerate([.55,8.25,16.05]):
        add_box(link,f'north_pier_{i}',[.5,.48,h],[px,north-.24,h/2,0,0,0],'.72 .73 .70 1')
    from scipy.cluster.vq import kmeans2
    points=xy[occupied&(x>2.5)&(x<16)&(y>1.6)&(y<10)]
    layout=config['furniture']; centers=[]
    for axis,seeds in [(0,layout['column_seeds_m']),(1,layout['row_seeds_m'])]:
        values,_=kmeans2(points[:,axis],np.array(seeds,dtype=float),minit='matrix',iter=40)
        centers.append(sorted(values.tolist()))
    geometry=[]
    for row,cy0 in enumerate(centers[1]):
        for col,cx0 in enumerate(centers[0]):
            name=f'table_{row}_{col}'; table=static_link(world,name,[cx0,cy0,0,0,0,0])
            length,depth=layout['table_size_m']; top=layout['table_height_m']; leg=.045
            add_box(table,'oak_top',[length,depth,.05],[0,0,top,0,0,0],'.58 .36 .17 1')
            for i,lx in enumerate([-length/2+.12,length/2-.12]):
                for j,ly in enumerate([-depth/2+.1,depth/2-.1]):
                    add_box(table,f'leg_{i}_{j}',[leg,leg,top-.025],[lx,ly,(top-.025)/2,0,0,0],'.22 .24 .25 1')
            geometry.append({'model':name,'center_xy':[cx0,cy0],'size_xy':[length,depth]})
            for side in [-1,1]:
                for index,dx in enumerate([-length*.26,length*.26]):
                    chair=static_link(world,f'chair_{row}_{col}_{side}_{index}',[cx0+dx,cy0+side*.73,0,0,0,0])
                    add_box(chair,'seat',[.43,.42,.045],[0,0,.44,0,0,0],'.12 .26 .32 1')
                    add_box(chair,'back',[.43,.04,.4],[0,side*.19,.66,0,0,0],'.12 .26 .32 1')
                    for i,lx in enumerate([-.17,.17]):
                        for j,ly in enumerate([-.16,.16]):
                            add_box(chair,f'leg_{i}_{j}',[.025,.025,.42],[lx,ly,.21,0,0,0],'.25 .27 .28 1')
    # Only legacy floor paint is retained for orientation; never old wall/table/
    # cabinet collision boxes. Paint is explicitly not measured by 2-D LiDAR.
    if config['legacy_floor_paint_visual_only']:
        old=E.parse(ROOT/'worlds/kookmin_track.sdf').getroot().find('world')
        for name in ('central_wood_floor','painted_track'):
            model=copy.deepcopy(old.find(f"model[@name='{name}']"));model.set('name','illustrative_'+name)
            for link in model.findall('link'):
                for collision in list(link.findall('collision')):link.remove(collision)
            world.append(model)
    cabinet=config['cabinet'];a,b,c,d=cabinet['reference_region_xyxy_m']
    ymin=ref_to_world[1]+a;ymax=ref_to_world[1]+c
    sample=xy[occupied&(x>width-1.5)&(y>ymin)&(y<ymax)]
    back=right-cabinet['back_wall_gap_m']
    cx=back-cabinet['depth_m']/2;cy=(ymin+ymax)/2;length=ymax-ymin
    link=static_link(world,'suspended_cabinet')
    bottom=cabinet['clearance_m'];body_h=cabinet['body_height_m']
    add_box(link,'wall_mounted_body',[cabinet['depth_m'],length,body_h],[cx,cy,bottom+body_h/2,0,0,0],'.15 .17 .19 1')
    for i in range(1,10):add_box(link,f'door_seam_{i}',[.006,.012,body_h*.9],[cx-cabinet['depth_m']/2-.004,ymin+length*i/10,bottom+body_h/2,0,0,0],'.65 .67 .69 1',False)
    # Choose a launch pose from measured free space, keeping robot+margin clear.
    clearance=ndimage.distance_transform_edt(np.pad(free,1))[1:-1,1:-1]*res
    safe=free&(clearance>=config['robot_radius_m']+config['spawn_margin_m'])
    preferred=np.array(config['spawn_world_xy_yaw'][:2]);valid=np.argwhere(safe&(x>.5)&(x<width-.5)&(y>.3)&(y<height-.3))
    distances=np.linalg.norm(xy[valid[:,0],valid[:,1]]-preferred,axis=1);r,c=valid[np.argmin(distances)];spawn=[*xy[r,c].tolist(),config['spawn_world_xy_yaw'][2]]
    frame=tag(world,'frame',name='suggested_robot_spawn',attached_to='world');tag(frame,'pose',vector([spawn[0],spawn[1],.02,0,0,spawn[2]]))
    # Reuse training markers as test fixtures, not as measured physical truth.
    sys.path.insert(0,str(ROOT/'scripts'));from generate_mission import add_target
    base_target=ROOT/'worlds/studio_measured_20261106.sdf'
    E.indent(tree);tree.write(base_target,encoding='utf-8',xml_declaration=True)
    fixtures=[]
    for mid,px,py,yaw,size in [(848,13.,.15,math.pi/2,.35),(621,width-.35,9.,math.pi,.21),(748,2.1,height-.35,-math.pi/2,.28)]:
        if mid==848:
            py=south+.04
        elif mid==621:
            px=right-.04
        else:
            py=north-.04
        fixtures.append(add_target(world,mid,px,py,yaw,size))
    E.indent(tree);target=ROOT/'worlds/studio_measured_mission.sdf';tree.write(target,encoding='utf-8',xml_declaration=True)
    metadata={'source_archive_sha256':hashlib.sha256(archive.read_bytes()).hexdigest(),'source_map_sha256':hashlib.sha256(image_bytes).hexdigest(),
      'resolution_m':res,'original_map_origin':cfg['origin'],'native_grid_shape':list(image.shape),'native_occupied_cells':int(occupied.sum()),'source_occupied_cells_preserved_in_reference':int(occupied.sum()),'straight_wall_inner_bounds':bounds,'boundary_polygon':boundary_polygon,'south_profile':south_profile,'furniture_layout_centers':centers,
      'native_map_to_world_origin_xy_yaw':list(origin),'reference_to_world_xy_yaw':ref_to_world,'reference_footprint_size_m':[width,height],
      'source_map_pose_to_world_xy_yaw':[tx,ty,theta],'geometry':geometry,'spawn_world_xy_yaw':spawn,'spawn_map_clearance_m':float(clearance[r,c]),
      'cabinet':{'center_xy':[cx,cy],'length_m':length,'depth_m':cabinet['depth_m'],'bottom_m':bottom,'top_m':bottom+body_h,'measured_clearance':False,'user_confirms_robot_can_fit':True},
      'known_unknown_policy':'Source grid preserved as reference only. Studio walls straightened; interior leg clusters interpreted as tables/chairs. Outside corridor excluded. Furniture count and dimensions are semantic estimates, not a measured 3-D inventory.',
      'height_limit':'Wall/furniture/cabinet heights are explicit adjustable assumptions. Source is a 2D LiDAR map, not a 3D scan.',
      'training_markers':fixtures,'floor_paint':'Illustrative legacy drawing visuals only; not reconstructed from measured occupancy.'}
    (models/'metadata.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2))
    np.savez_compressed(models/'measured_masks.npz',occupied=occupied,wall=wall,furniture=furniture,free=free,world_xy=xy)
    (ROOT/'docs/measured_mission_ground_truth.json').write_text(json.dumps({'training_only':True,'world':world.get('name'),'spawn':dict(zip(['x','y','yaw'],spawn)),'targets':fixtures},indent=2))
    print(json.dumps({'world':str(target),'occupied_cells':int(occupied.sum()),'geometry':geometry,'spawn':spawn,'cabinet_bottom_m':bottom},ensure_ascii=False,indent=2))
    return target,metadata


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--config',type=Path,default=ROOT/'config/measured_studio.json');args=parser.parse_args();build(args.config)
