#!/usr/bin/env python3
"""Temporary physics-only probes; never changes delivered world or ROS goals."""
import json,math,os,re,subprocess,time
from pathlib import Path
import numpy as np
from scipy import ndimage
ROOT=Path(__file__).resolve().parents[1];PROJECT=ROOT.parent;OUT=ROOT/'docs/validation/measured';OUT.mkdir(parents=True,exist_ok=True)
session=json.loads((PROJECT/'results/.gazebo_session.json').read_text());env=dict(os.environ,GZ_PARTITION=session['partition'],GZ_IP=session['ip'])
m=json.loads((ROOT/'models/measured_studio_20261106/metadata.json').read_text());data=np.load(ROOT/'models/measured_studio_20261106/measured_masks.npz');xy=data['world_xy'];c=m['cabinet'];cx,cy=c['center_xy']
clear=ndimage.distance_transform_edt(np.pad(data['free'],1))[1:-1,1:-1]*.05
valid=data['free']&(clear>=.27)&(abs(xy[:,:,0]-cx)<c['depth_m']/2-.25)&(abs(xy[:,:,1]-cy)<c['length_m']/2-.25)
points=xy[valid];x,y=points[np.argmin(np.linalg.norm(points-[cx,cy],axis=1))]
def service(name,request_type,request):
    r=subprocess.run(['gz','service','-s','/world/measured_studio_20261106/'+name,'--reqtype',request_type,'--reptype','gz.msgs.Boolean','--timeout','4000','--req',request],env=env,text=True,capture_output=True,timeout=6)
    if 'data: true' not in r.stdout:raise RuntimeError(r.stdout+r.stderr)
    return r.stdout
names=['validation_under_cabinet_robot_envelope','validation_on_cabinet_sphere']
created=[]
try:
    radius=.25;height=.56;mass=2.;ix=mass*(3*radius**2+height**2)/12;iz=mass*radius**2/2
    model=f'''<sdf version="1.10"><model name="{names[0]}"><pose>{x} {y} 0.31 0 0 0</pose><link name="body"><inertial><mass>{mass}</mass><inertia><ixx>{ix}</ixx><iyy>{ix}</iyy><izz>{iz}</izz></inertia></inertial><collision name="robot_envelope"><geometry><cylinder><radius>{radius}</radius><length>{height}</length></cylinder></geometry></collision><visual name="probe"><geometry><cylinder><radius>{radius}</radius><length>{height}</length></cylinder></geometry><material><ambient>0.1 0.5 0.9 1</ambient><diffuse>0.1 0.5 0.9 1</diffuse></material></visual></link></model></sdf>'''
    service('create','gz.msgs.EntityFactory','sdf: '+json.dumps(model));created.append(names[0])
    model=f'''<sdf version="1.10"><model name="{names[1]}"><pose>{x} {y} {c['top_m']+.35} 0 0 0</pose><link name="body"><inertial><mass>0.1</mass><inertia><ixx>0.000256</ixx><iyy>0.000256</iyy><izz>0.000256</izz></inertia></inertial><collision name="sphere"><geometry><sphere><radius>0.08</radius></sphere></geometry></collision><visual name="sphere"><geometry><sphere><radius>0.08</radius></sphere></geometry></visual></link></model></sdf>'''
    service('create','gz.msgs.EntityFactory','sdf: '+json.dumps(model));created.append(names[1])
    # A short settling wait; no robot controls or navigation state are modified.
    time.sleep(5)
    r=subprocess.run(['gz','topic','-e','-n','1','-t','/world/measured_studio_20261106/dynamic_pose/info'],env=env,text=True,capture_output=True,timeout=7)
    (OUT/'physics_pose.txt').write_text(r.stdout)
    z={name:float(re.search(r'name: "'+name+r'".*?position \{.*?z: ([\d.eE+-]+)',r.stdout,re.S)[1]) for name in names}
    result={'under_probe_center_xy_m':[float(x),float(y)],'robot_envelope_radius_m':radius,'robot_envelope_height_m':height,'cabinet_bottom_m':c['bottom_m'],'cabinet_top_m':c['top_m'],
            'settled_under_probe_z_m':z[names[0]],'settled_top_sphere_z_m':z[names[1]],'passed':abs(z[names[0]]-.28)<.015 and abs(z[names[1]]-(c['top_m']+.08))<.015}
    (OUT/'physics.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2));assert result['passed'],result
finally:
    for name in created:service('remove','gz.msgs.Entity',f'name: "{name}" type: MODEL')
