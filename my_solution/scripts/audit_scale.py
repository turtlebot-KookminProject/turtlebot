#!/usr/bin/env python3
"""Compare public dimensions to native robot geometry and the drawn world scale."""
import json,math,sys
from pathlib import Path
import xml.etree.ElementTree as E
import numpy as np
import yaml,xacro
from ament_index_python.packages import get_package_share_directory
from osp_exploration.robot_payload import attach_laptop
from robot_geometry import bounds,frames
ROOT=Path(__file__).resolve().parents[1]
track=json.loads((ROOT/'kookmin_gazebo/config/track.json').read_text())
cfg=yaml.safe_load((ROOT/'ros2_ws/src/osp_exploration/config/laptop.yaml').read_text())
robot=xacro.process_file(str(Path(get_package_share_directory('nav2_minimal_tb4_description'))/'urdf/standard/turtlebot4.urdf.xacro')).toxml()
loaded=attach_laptop(robot,cfg);bare=bounds(robot);combined=bounds(loaded);payload=bounds(loaded,kind='collision',only={'laptop_base','laptop_display'})
tf=frames(E.fromstring(loaded));lidar=tf['rplidar_link'][:3,3];camera=tf['oakd_rgb_camera_optical_frame']
radius=max(math.hypot(x,y) for x in [payload['min'][0],payload['max'][0]] for y in [payload['min'][1],payload['max'][1]])
# Screen and base must stay above the horizontal scan plane.
assert payload['min'][2]>lidar[2]+.05
assert cfg['nav_robot_radius']>=radius+.005
assert max(abs(np.array(bare['size'])-np.array([.342,.339,.351])))<.01
# Verify this URDF addition neither removes nor scales any upstream robot element.
a=E.fromstring(robot);b=E.fromstring(loaded)
for item in a:assert E.tostring(item)==E.tostring(b.find(f"{item.tag}[@name='{item.get('name')}']")) if item.get('name') else True
report={'units':'m, kg, radians','sources':{
 'roas':'https://roas.co.kr/turtlebot4/','manufacturer':'https://turtlebot.github.io/turtlebot4-user-manual/overview/features.html',
 'track':'https://auto-contest.kookmin.ac.kr/트랙','laptop_reference':'https://www.apple.com/macbook-pro/specs/'},
 'published_robot_roas_lwh':[.341,.339,.351],'published_robot_manufacturer_lwh':[.342,.339,.351],
 'bare_robot_visual_aabb':bare,'robot_with_laptop_visual_aabb':combined,'laptop_collision_aabb':payload,
 'laptop_parameters':cfg,'laptop_mass':cfg['base_mass']+cfg['screen_mass'],'payload_swept_radius':radius,
 'lidar_origin_base':lidar.tolist(),'camera_optical_origin_base':camera[:3,3].tolist(),
 'lidar_vertical_clearance':payload['min'][2]-lidar[2],
 'room_main_reference_size':[track['room']['length'],track['room']['width']],
 'painted_track_width':track['track']['width'],'road_width_in_robot_widths':track['track']['width']/.339,
 'room_length_in_robot_lengths':track['room']['length']/.342,
 'leftover_painted_width_when_robot_centred':track['track']['width']-.339,
 'notes':['Existing robot geometry kept unscaled.','1 mm base_footprint helper excluded from geometric bounds.',
          'World reference rectangle uses two drawing dimension lines; architectural recesses remain approximations.',
          'Laptop dimensions, mass split, opening angle and fixed attachment are estimates, not user-device measurements.',
          'Mass/inertia included; attachment straps, laptop electronics and Ethernet cable are not simulated.']}
def mass_centre(xml):
 root=E.fromstring(xml);t=frames(root);mass=0.;moment=np.zeros(3)
 from robot_geometry import origin
 for link in root.findall('link'):
  inertial=link.find('inertial')
  if inertial is not None:
   m=float(inertial.find('mass').get('value'));moment+=m*(t[link.get('name')]@origin(inertial.find('origin')))[:3,3];mass+=m
 return {'mass_kg':mass,'centre_base_m':(moment/mass).tolist()}
report['bare_model_inertial_properties']=mass_centre(robot)
report['loaded_model_inertial_properties']=mass_centre(loaded)
out=ROOT/'kookmin_gazebo/docs/validation/scale';out.mkdir(parents=True,exist_ok=True)
(out/'scale_audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
(ROOT/'kookmin_gazebo/docs/validation/scale/robot_with_laptop.urdf').write_text(loaded)
print(json.dumps({k:report[k] for k in ['published_robot_roas_lwh','room_main_reference_size','road_width_in_robot_widths','payload_swept_radius','lidar_vertical_clearance']},indent=2))
print('Bare visual L/W/H',bare['size']);print('With laptop L/W/H',combined['size'])
# Export a same-scale dimensional comparison; not a screenshot.
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle,Circle,Polygon
fig,axs=plt.subplots(1,3,figsize=(16,5),gridspec_kw={'width_ratios':[1.6,1,1]})
ax=axs[0];ax.add_patch(Rectangle((0,0),20.15,11.35,fill=False,color='gray'));ax.add_patch(Rectangle((8-.171,.522-.17),.342,.34,color='tab:blue'));ax.set(xlim=(-.5,20.65),ylim=(-.5,11.85),xlabel='X [m]',ylabel='Y [m]',title='Studio reference size: 20.15 x 11.35 m');ax.set_aspect('equal');ax.annotate('TurtleBot4 + laptop',(8,.522),xytext=(7,4),arrowprops={'arrowstyle':'->'})
ax=axs[1];ax.axhspan(-.845/2,.845/2,color='.86');ax.axhline(0,color='white',linestyle='--');ax.add_patch(Circle((0,0),.1705,color='tab:blue',alpha=.65));ax.add_patch(Rectangle((cfg['mount_offset_xyz'][0]-.11,-.16),.22,.32,fill=False,color='orange',linewidth=2));ax.add_patch(Rectangle((payload['min'][0],-.155),cfg['mount_offset_xyz'][0]-.11-payload['min'][0],.31,color='orange',alpha=.6));ax.add_patch(Circle((0,0),cfg['nav_robot_radius'],fill=False,color='red',linestyle='--'));ax.set(xlim=(-.48,.48),ylim=(-.48,.48),xlabel='Forward X [m]',ylabel='Y [m]',title='Top view: road 0.845 m, robot ~0.34 m');ax.set_aspect('equal')
ax=axs[2];ax.add_patch(Rectangle((bare['min'][0],bare['min'][2]),bare['size'][0],bare['size'][2],color='tab:blue',alpha=.4));
for link in ['laptop_base','laptop_display']:
 frame=tf[link];node=E.fromstring(loaded).find(f"link[@name='{link}']/collision");sx,sy,sz=np.fromstring(node.find('geometry/box').get('size'),sep=' ');from robot_geometry import origin,transform
 pts=transform(np.array([[x,0,z] for x,z in [(-sx/2,-sz/2),(sx/2,-sz/2),(sx/2,sz/2),(-sx/2,sz/2)]]),frame@origin(node.find('origin')));ax.add_patch(Polygon(pts[:,[0,2]],color='orange'))
ax.axhline(lidar[2],color='green',linestyle='--',label='LiDAR scan height');ax.set(xlim=(-.4,.4),ylim=(0,.65),xlabel='Forward X [m]',ylabel='Z in base_link [m]',title='Side view: 110-degree open laptop');ax.set_aspect('equal');ax.legend(fontsize=8)
fig.tight_layout();fig.savefig(out/'scale_comparison.png',dpi=170)
