#!/usr/bin/env python3
"""Seeded random obstacles and surface-mounted ArUco, preserving studio walls.

Geometry and reachability checks generate valid physical scenes, never a robot
route or preloaded SLAM map. The manifest is evaluation-only ground truth.
"""
import argparse,hashlib,json,math,random,sys
from pathlib import Path
import xml.etree.ElementTree as E
import cv2
import numpy as np
from scipy import ndimage
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from generate_measured_world import add_box,static_link,tag,vector


def corners(obstacle,margin=0.):
    w,d=obstacle['size_xy'];a=obstacle['yaw'];c,s=math.cos(a),math.sin(a)
    p=np.array([[-w/2-margin,-d/2-margin],[w/2+margin,-d/2-margin],
                [w/2+margin,d/2+margin],[-w/2-margin,d/2+margin]])
    return (p@np.array([[c,s],[-s,c]])+obstacle['center_xy']).astype(np.float32)


def overlaps(a,b,margin):
    return cv2.intersectConvexConvex(corners(a,margin),corners(b,margin))[0]>1e-6


def inside(x,y,o,margin=0.):
    a=o['yaw'];dx=x-o['center_xy'][0];dy=y-o['center_xy'][1]
    return (np.abs(math.cos(a)*dx+math.sin(a)*dy)<=o['size_xy'][0]/2+margin)&(np.abs(-math.sin(a)*dx+math.cos(a)*dy)<=o['size_xy'][1]/2+margin)


def validation_grid(world,obstacles,bounds,config,spawn):
    left,right,south,north=bounds;res=config['validation_resolution_m'];origin=[left-.3,south-.3]
    h=math.ceil((north-south+.6)/res);w=math.ceil((right-left+.6)/res)
    yy,xx=np.indices((h,w));x=origin[0]+(xx+.5)*res;y=origin[1]+(yy+.5)*res
    free=(x>left)&(x<right)&(y>south)&(y<north)
    for side in ('left','right'):
        b=world.find(f"model[@name='straight_studio_walls']//collision[@name='south_{side}_collision']")
        # Clip below the physical shoulder to exclude outside-room strips.
        if b is not None:
            pose=list(map(float,b.findtext('pose').split()));size=list(map(float,b.findtext('geometry/box/size').split()))
            free&=~((x>=pose[0]-size[0]/2)&(x<=pose[0]+size[0]/2)&(y<pose[1]+size[1]/2))
    for collision in world.findall("model[@name='straight_studio_walls']//collision"):
        p=list(map(float,collision.findtext('pose').split()));size=list(map(float,collision.findtext('geometry/box/size').split()))
        free&=~inside(x,y,{'center_xy':p[:2],'size_xy':size[:2],'yaw':p[5]})
    for o in obstacles:free&=~inside(x,y,o)
    clearance=ndimage.distance_transform_edt(np.pad(free,1))[1:-1,1:-1]*res
    safe=free&(clearance>=config['robot_radius_m']+config['navigation_margin_m'])
    labels,_=ndimage.label(safe)
    def cell(px,py):return math.floor((py-origin[1])/res),math.floor((px-origin[0])/res)
    rr,cc=cell(*spawn[:2]);assert safe[rr,cc],'Spawn must have full robot clearance'
    reachable=safe&(labels==labels[rr,cc]);ratio=float(reachable.sum()/max(1,safe.sum()))
    assert ratio>.995,'Random scene has disconnected robot-size free regions'
    return {'free':free,'reachable':reachable,'clearance':clearance,'resolution':res,'origin':origin,'cell':cell,'reachable_fraction':ratio}


def approach_points(point,normal,grid):
    result=[];x,y=point;nx,ny=normal
    for stand in [.9,1.1,1.3,.75]:
        px=x+nx*stand;py=y+ny*stand;r,c=grid['cell'](px,py)
        if not (0<=r<grid['free'].shape[0] and 0<=c<grid['free'].shape[1] and grid['reachable'][r,c]):continue
        # Require an unobstructed sight line all the way to the mounted face.
        points=np.linspace([px,py],[x+nx*.06,y+ny*.06],max(2,math.ceil(stand/grid['resolution'])))
        cells=[grid['cell'](*p) for p in points]
        if not all(0<=r0<grid['free'].shape[0] and 0<=c0<grid['free'].shape[1] and grid['free'][r0,c0] for r0,c0 in cells):continue
        result.append({'x':px,'y':py,'standoff_m':stand,'clearance_m':float(grid['clearance'][r,c])})
    return result


def attach_marker(world,mid,point,height,yaw,size,assets):
    """Visual-only printed paper, flush on a real collision-bearing host face."""
    link=static_link(world,f'random_target_{mid}',[point[0],point[1],height,0,0,yaw])
    paper=size*9/7
    add_box(link,'paper',[.004,paper,paper],[0,0,0,0,0,0],'1 1 1 1',False)
    dictionary=cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_ARUCO_ORIGINAL)
    im=cv2.aruco.generateImageMarker(dictionary,mid,700) if hasattr(cv2.aruco,'generateImageMarker') else cv2.aruco.drawMarker(dictionary,mid,700)
    cv2.imwrite(str(assets/f'id_{mid}.png'),cv2.copyMakeBorder(im,100,100,100,100,cv2.BORDER_CONSTANT,value=255))
    cells=cv2.resize(im,(7,7),interpolation=cv2.INTER_NEAREST)
    for row,col in np.argwhere(cells<128):
        add_box(link,f'cell_{row}_{col}',[.001,size/7+.00001,size/7+.00001],
                [.0025,(int(col)-3)*size/7,(3-int(row))*size/7,0,0,0],'0 0 0 1',False)


def build(seed,output_dir=None,config_path=None,scale_range=None,marker_seed=None,spawn_seed=None,marker_size_m=None):
    config=json.loads(Path(config_path or ROOT/'config/random_studio.json').read_text())
    base=ROOT/'worlds/studio_measured_20261106.sdf';tree=E.parse(base);world=tree.getroot().find('world')
    world.set('name',f'random_studio_seed_{seed}')
    for model in list(world.findall('model')):
        if model.get('name','').startswith(('table_','chair_','training_target_','random_')):world.remove(model)
    metadata=json.loads((ROOT/'models/measured_studio_20261106/metadata.json').read_text())
    bounds=metadata['straight_wall_inner_bounds'];spawn=metadata['spawn_world_xy_yaw'];left,right,south,north=bounds
    rng=random.Random(seed);obstacles=[];colors=['.30 .43 .53 1','.60 .42 .25 1','.43 .49 .36 1','.49 .43 .51 1']
    for index in range(config['obstacle_count']):
        for attempt in range(5000):
            o={'name':f'random_obstacle_{index:02d}','center_xy':[rng.uniform(left+1.5,right-1.5),rng.uniform(south+1.5,north-1.5)],
               'size_xy':[rng.uniform(*config['obstacle_size_xy_m']),rng.uniform(*config['obstacle_size_xy_m'])],
               'height':rng.uniform(*config['obstacle_height_m']),'yaw':rng.uniform(-math.pi,math.pi)}
            p=corners(o);corridor=config['wall_corridor_m']
            if not (p[:,0].min()>left+corridor and p[:,0].max()<right-corridor and p[:,1].min()>south+corridor and p[:,1].max()<north-corridor):continue
            if inside(spawn[0],spawn[1],o,config['spawn_clearance_m']):continue
            if any(overlaps(o,other,config['obstacle_gap_m']/2) for other in obstacles):continue
            break
        else:raise RuntimeError('Could not place obstacles with requested clearance; reduce count/size')
        obstacles.append(o);link=static_link(world,o['name'],[*o['center_xy'],0,0,0,o['yaw']])
        add_box(link,'solid_body',[*o['size_xy'],o['height']],[0,0,o['height']/2,0,0,0],colors[index%len(colors)])
    grid=validation_grid(world,obstacles,bounds,config,spawn)
    output=Path(output_dir or ROOT/'worlds');output.mkdir(parents=True,exist_ok=True)
    asset_name=f'random_assets_seed_{seed}';assets=output/asset_name;assets.mkdir(exist_ok=True)
    count=len(config['marker_size_bands_m']);assert count==3
    dictionary=cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_ARUCO_ORIGINAL)
    ids=rng.sample(range(len(dictionary.bytesList)),count);sizes=[rng.uniform(*band) for band in config['marker_size_bands_m']];rng.shuffle(sizes)
    bases=list(sizes);scales=[1.]*count
    if marker_size_m is not None:
        if not math.isfinite(marker_size_m) or marker_size_m<=0 or scale_range is not None:
            raise ValueError('Set a positive fixed marker size or a scale range, not both')
        sizes=[marker_size_m]*count
        scales=[marker_size_m/base for base in bases]
        config['fixed_marker_size_m']=marker_size_m
    if scale_range is not None:
        low,high=scale_range
        if not 0.<low<=high<=1.:raise ValueError('Marker linear scale must satisfy 0 < min <= max <= 1')
        srng=random.Random(seed^0x5CA1E);scales=[srng.uniform(low+(high-low)*i/count,low+(high-low)*(i+1)/count) for i in range(count)];srng.shuffle(scales);sizes=[b*k for b,k in zip(bases,scales)];config['marker_linear_scale_range']=list(scale_range)
    if marker_seed is not None:rng=random.Random(marker_seed)
    mounts=['wall','obstacle',rng.choice(['wall','obstacle'])];rng.shuffle(mounts);targets=[];used_hosts=set()
    for mid,size,kind,base_size,linear_scale in zip(ids,sizes,mounts,bases,scales):
        paper=size*9/7
        for attempt in range(3000):
            height=rng.uniform(*config['marker_center_height_m'])
            if kind=='wall':
                side=rng.choice(['west','east','south','north'])
                if side in ['west','east']:
                    y=rng.uniform(south+paper/2+.3,north-paper/2-.3);x=left if side=='west' else right;yaw=0. if side=='west' else math.pi
                else:
                    x=rng.uniform(left+paper/2+.3,right-paper/2-.3);y=south if side=='south' else north;yaw=math.pi/2 if side=='south' else -math.pi/2
                    if side=='north' and any(abs(x-px)<.25+paper/2+.15 for px in [.55,8.25,16.05]):continue
                if side=='south' and 'south_profile' in metadata:
                    sp=metadata['south_profile'];y=sp['recess_y'] if sp['recess_start_x']+paper/2+.1<x<sp['recess_end_x']-paper/2-.1 else sp['shoulder_y']
                    if min(abs(x-sp['recess_start_x']),abs(x-sp['recess_end_x']))<paper/2+.15:continue
                host=f'wall_{side}';surface=(x,y)
            else:
                o=rng.choice(obstacles);host=o['name']
                if host in used_hosts:continue
                axis=rng.randrange(2);sign=rng.choice([-1,1]);along=1-axis
                if o['size_xy'][along]<paper+.12 or height-paper/2<.05 or height+paper/2>o['height']-.05:continue
                local=[0.,0.];local[axis]=sign*o['size_xy'][axis]/2;local[along]=rng.uniform(-(o['size_xy'][along]-paper-.12)/2,(o['size_xy'][along]-paper-.12)/2)
                a=o['yaw'];surface=(o['center_xy'][0]+math.cos(a)*local[0]-math.sin(a)*local[1],o['center_xy'][1]+math.sin(a)*local[0]+math.cos(a)*local[1])
                yaw=a+(0 if axis==0 else math.pi/2)+(math.pi if sign<0 else 0)
            normal=(math.cos(yaw),math.sin(yaw));point=(surface[0]+normal[0]*.006,surface[1]+normal[1]*.006)
            if math.dist(point,spawn[:2])<config['marker_spawn_distance_m']:continue
            if any(math.dist(point,t['position_xyz'][:2])<config['marker_separation_m'] for t in targets):continue
            probes=approach_points(point,normal,grid)
            if not probes:continue
            break
        else:raise RuntimeError('Could not find reachable marker attachment')
        attach_marker(world,mid,point,height,yaw,size,assets);used_hosts.add(host)
        targets.append({'id':mid,'marker_size_m':size,'marker_base_size_m':base_size,'marker_linear_scale':linear_scale,'paper_size_m':paper,'position_xyz':[*point,height],
                        'yaw':yaw,'normal_xy':list(normal),'mount_kind':kind,'host':host,'surface_xy':list(surface),
                        'reachable_standoffs_evaluation_only':probes,'reference_image':f'{asset_name}/id_{mid}.png'})
    # Sample deployment only after obstacles/markers are finalized. A different
    # spawn seed must never silently change their geometry or positions.
    if spawn_seed is not None:
        rows,cols=np.nonzero(grid['reachable']&(grid['clearance']>=.70))
        poses=np.c_[grid['origin'][0]+(cols+.5)*grid['resolution'],grid['origin'][1]+(rows+.5)*grid['resolution']]
        keep=np.ones(len(poses),bool)
        for target in targets:keep&=np.linalg.norm(poses-np.asarray(target['position_xyz'][:2]),axis=1)>=config['marker_spawn_distance_m']
        poses=poses[keep]
        if not len(poses):raise RuntimeError('No safe random deployment pose')
        spawn_rng=random.Random(spawn_seed);point=poses[spawn_rng.randrange(len(poses))]
        spawn=[float(point[0]),float(point[1]),spawn_rng.uniform(-math.pi,math.pi)]
        frame=world.find("frame[@name='suggested_robot_spawn']/pose")
        if frame is not None:frame.text=vector([spawn[0],spawn[1],.02,0,0,spawn[2]])
    spawn_cell=grid['cell'](*spawn[:2])
    path=output/f'random_studio_seed_{seed}.sdf';manifest=path.with_suffix('.json')
    E.indent(tree);tree.write(path,encoding='utf-8',xml_declaration=True)
    report={'evaluation_only':True,'spawn_seed':spawn_seed,'marker_seed':marker_seed,'seed':seed,'world_name':world.get('name'),'world_file':path.name,
            'base_world_sha256':hashlib.sha256(base.read_bytes()).hexdigest(),'unchanged_wall_inner_bounds':bounds,
            'spawn_world_xy_yaw':spawn,'spawn_clearance_m':float(grid['clearance'][spawn_cell]),'spawn_sampling':'Uniform reachable cells >=0.70m clearance, >=1.5m from markers; independent uniform yaw. Deployment/evaluation only, no policy pose hint.' if spawn_seed is not None else 'Fixed legacy deployment','asset_directory':asset_name,'config':config,'obstacles':obstacles,'targets':targets,
            'validation':{'safe_space_reachable_fraction':grid['reachable_fraction'],'robot_radius_m':config['robot_radius_m'],
                          'navigation_margin_m':config['navigation_margin_m'],'mounted_targets_have_reachable_sightlines':True}}
    manifest.write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
    return path,manifest,report


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--seed',type=int,required=True);parser.add_argument('--output-dir',type=Path);parser.add_argument('--marker-seed',type=int);parser.add_argument('--spawn-seed',type=int);parser.add_argument('--marker-scale-min',type=float);parser.add_argument('--marker-scale-max',type=float,default=1.);parser.add_argument('--marker-size-m',type=float);args=parser.parse_args()
    path,manifest,report=build(args.seed,args.output_dir,scale_range=(args.marker_scale_min,args.marker_scale_max) if args.marker_scale_min is not None else None,marker_seed=args.marker_seed,spawn_seed=args.spawn_seed,marker_size_m=args.marker_size_m)
    print(json.dumps({'world':str(path),'manifest':str(manifest),'seed':args.seed,'obstacles':len(report['obstacles']),'targets':len(report['targets'])},ensure_ascii=False))
