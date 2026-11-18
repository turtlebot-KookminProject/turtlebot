"""Read native URDF and Collada visual bounds in metres (zero joint angles)."""
from functools import lru_cache
from pathlib import Path
import math
import xml.etree.ElementTree as E
import numpy as np
from ament_index_python.packages import get_package_share_directory


def rpy(values):
 r,p,y=values;cr,sr=math.cos(r),math.sin(r);cp,sp=math.cos(p),math.sin(p);cy,sy=math.cos(y),math.sin(y)
 return np.array([[cy*cp,cy*sp*sr-sy*cr,cy*sp*cr+sy*sr],[sy*cp,sy*sp*sr+cy*cr,sy*sp*cr-cy*sr],[-sp,cp*sr,cp*cr]])


def origin(element):
 t=np.eye(4)
 if element is not None:
  t[:3,:3]=rpy(list(map(float,element.get('rpy','0 0 0').split())));t[:3,3]=list(map(float,element.get('xyz','0 0 0').split()))
 return t


def transform(points,t):return np.asarray(points)@t[:3,:3].T+t[:3,3]


def frames(root):
 transforms={'base_link':np.eye(4)};remaining=list(root.findall('joint'))
 while remaining:
  progress=False
  for joint in remaining[:]:
   parent=joint.find('parent').get('link');child=joint.find('child').get('link')
   if parent in transforms:transforms[child]=transforms[parent]@origin(joint.find('origin'));remaining.remove(joint);progress=True
  if not progress:raise ValueError('Disconnected robot tree')
 return transforms


@lru_cache(maxsize=32)
def collada(path):
 root=E.parse(path).getroot();ns={'c':'http://www.collada.org/2005/11/COLLADASchema'}
 assert root.findtext('c:asset/c:up_axis',namespaces=ns)=='Z_UP','Unsupported Collada up axis'
 unit=float(root.find('c:asset/c:unit',ns).get('meter','1'))
 geometries={}
 for geo in root.findall('c:library_geometries/c:geometry',ns):
  mesh=geo.find('c:mesh',ns)
  if mesh is None:continue
  vertices=mesh.find('c:vertices/c:input[@semantic="POSITION"]',ns)
  if vertices is None:continue
  source=mesh.find('c:source[@id="'+vertices.get('source')[1:]+'"]',ns)
  array=np.fromstring(source.findtext('c:float_array',namespaces=ns),sep=' ')
  accessor=source.find('c:technique_common/c:accessor',ns);stride=int(accessor.get('stride','3'))
  geometries[geo.get('id')]=array.reshape(-1,stride)[:,:3]
 out=[]
 def visit(node,parent):
  local=np.eye(4)
  for child in node:
   name=child.tag.split('}')[-1];v=np.fromstring(child.text or '',sep=' ')
   if name=='matrix':local=local@v.reshape(4,4)
   elif name=='translate':t=np.eye(4);t[:3,3]=v;local=local@t
   elif name=='scale':local=local@np.diag([*v,1])
   elif name=='rotate':
    axis=v[:3]/np.linalg.norm(v[:3]);a=math.radians(v[3]);K=np.array([[0,-axis[2],axis[1]],[axis[2],0,-axis[0]],[-axis[1],axis[0],0]])
    t=np.eye(4);t[:3,:3]=np.eye(3)+math.sin(a)*K+(1-math.cos(a))*K@K;local=local@t
  world=parent@local
  for inst in node.findall('c:instance_geometry',ns):out.append(transform(geometries[inst.get('url')[1:]],world))
  if node.findall('c:instance_node',ns):raise ValueError('Unsupported Collada instance_node')
  for child in node.findall('c:node',ns):visit(child,world)
 for node in root.findall('c:library_visual_scenes/c:visual_scene/c:node',ns):visit(node,np.eye(4))
 if not out:raise ValueError('No Collada vertices')
 return np.concatenate(out)*unit


def geometry(element):
 if element.find('box') is not None:
  size=np.fromstring(element.find('box').get('size'),sep=' ')/2
  return np.array([[x,y,z] for x in [-size[0],size[0]] for y in [-size[1],size[1]] for z in [-size[2],size[2]]])
 if element.find('cylinder') is not None:
  e=element.find('cylinder');r=float(e.get('radius'));h=float(e.get('length'))/2
  return np.array([[r*math.cos(a),r*math.sin(a),z] for a in np.linspace(0,2*math.pi,128) for z in [-h,h]])
 if element.find('sphere') is not None:
  r=float(element.find('sphere').get('radius'));return np.array([[x,y,z] for x in [-r,r] for y in [-r,r] for z in [-r,r]])
 if element.find('mesh') is not None:
  m=element.find('mesh');uri=m.get('filename')
  if uri.startswith('package://'):
   package,relative=uri[10:].split('/',1);path=Path(get_package_share_directory(package))/relative
  elif uri.startswith('file://'):path=Path(uri[7:])
  else:path=Path(uri)
  return collada(str(path))*np.fromstring(m.get('scale','1 1 1'),sep=' ')
 raise ValueError('Unsupported geometry')


def bounds(urdf,kind='visual',only=None):
 root=E.fromstring(urdf);tf=frames(root);points=[];individual={}
 for link in root.findall('link'):
  name=link.get('name')
  if name=='base_footprint':continue  # 1 mm dummy visual is a TF helper, not robot geometry.
  if only and name not in only:continue
  own=[]
  for obj in link.findall(kind):own.append(transform(geometry(obj.find('geometry')),tf[name]@origin(obj.find('origin'))))
  if own:
   own=np.concatenate(own);points.append(own);individual[name]={'min':own.min(axis=0).tolist(),'max':own.max(axis=0).tolist()}
 points=np.concatenate(points)
 return {'min':points.min(axis=0).tolist(),'max':points.max(axis=0).tolist(),'size':np.ptp(points,axis=0).tolist(),'links':individual}
