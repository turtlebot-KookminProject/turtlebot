"""Batch static box visuals into meshes; preserve physical and sensor geometry.

The studio's painted track contains thousands of separate box visuals. They have
no collisions but each incurs scene graph / draw overhead in both sensor and GUI
renderers. Mesh batching keeps every face, pose, material and all collisions.
"""
import hashlib
import math
from pathlib import Path
import xml.etree.ElementTree as E
import numpy as np

# Outward counter-clockwise faces, viewed from outside each box.
FACES=(((-1,0,0),((0,0,0),(0,0,1),(0,1,1),(0,1,0))),
       ((1,0,0),((1,0,0),(1,1,0),(1,1,1),(1,0,1))),
       ((0,-1,0),((0,0,0),(1,0,0),(1,0,1),(0,0,1))),
       ((0,1,0),((0,1,0),(0,1,1),(1,1,1),(1,1,0))),
       ((0,0,-1),((0,0,0),(0,1,0),(1,1,0),(1,0,0))),
       ((0,0,1),((0,0,1),(1,0,1),(1,1,1),(0,1,1))))


def box_mesh(visual):
    size=np.array([float(v) for v in visual.findtext('geometry/box/size').split()])
    pose=[float(v) for v in visual.findtext('pose','0 0 0 0 0 0').split()]
    x,y,z,roll,pitch,yaw=pose
    cr,sr,cp,sp,cy,sy=math.cos(roll),math.sin(roll),math.cos(pitch),math.sin(pitch),math.cos(yaw),math.sin(yaw)
    rot=np.array([[cy*cp,cy*sp*sr-sy*cr,cy*sp*cr+sy*sr],
                  [sy*cp,sy*sp*sr+cy*cr,sy*sp*cr-cy*sr],[-sp,cp*sr,cp*cr]])
    vertices=[];normals=[];indices=[]
    for normal,corners in FACES:
        base=len(vertices);n=rot@normal
        for corner in corners:
            vertices.append(rot@((np.array(corner)-.5)*size)+[x,y,z]);normals.append(n)
        indices.extend(base+i for i in (0,1,2,0,2,3))
    return vertices,normals,indices


def write_mesh(path,visuals):
    vertices=[];normals=[];indices=[]
    for visual in visuals:
        v,n,i=box_mesh(visual);offset=len(vertices)
        vertices.extend(v);normals.extend(n);indices.extend(offset+j for j in i)
    ns='http://www.collada.org/2005/11/COLLADASchema'
    E.register_namespace('',ns)
    def add(parent,tag,text=None,**attrs):
        node=E.SubElement(parent,'{'+ns+'}'+tag,{k:str(v) for k,v in attrs.items()})
        if text is not None:node.text=str(text)
        return node
    root=E.Element('{'+ns+'}COLLADA',version='1.4.1')
    asset=add(root,'asset');add(asset,'unit',name='meter',meter=1);add(asset,'up_axis','Z_UP')
    geom=add(add(root,'library_geometries'),'geometry',id='boxes',name='boxes');mesh=add(geom,'mesh')
    for name,values in [('positions',vertices),('normals',normals)]:
        source=add(mesh,'source',id=name)
        add(source,'float_array',' '.join(f'{float(v):.10g}' for xyz in values for v in xyz),id=name+'-array',count=len(values)*3)
        acc=add(add(source,'technique_common'),'accessor',source='#'+name+'-array',count=len(values),stride=3)
        for axis in 'XYZ':add(acc,'param',name=axis,type='float')
    vertex=add(mesh,'vertices',id='vertices');add(vertex,'input',semantic='POSITION',source='#positions')
    tri=add(mesh,'triangles',count=len(indices)//3)
    add(tri,'input',semantic='VERTEX',source='#vertices',offset=0);add(tri,'input',semantic='NORMAL',source='#normals',offset=1)
    add(tri,'p',' '.join(f'{i} {i}' for i in indices))
    scene=add(add(root,'library_visual_scenes'),'visual_scene',id='Scene')
    node=add(scene,'node',id='batch');add(node,'instance_geometry',url='#boxes')
    add(add(root,'scene'),'instance_visual_scene',url='#Scene')
    E.ElementTree(root).write(path,encoding='utf-8',xml_declaration=True)


def optimize_world(source,cache_root,physics_step=.01):
    """Return a cached derived SDF. Never change the original world file."""
    if not .001<=physics_step<=.01:raise ValueError('physics_step must be between 0.001 and 0.01 seconds')
    source=Path(source).resolve()
    digest=hashlib.sha256(source.read_bytes()+Path(__file__).read_bytes()+repr(physics_step).encode()+str(Path(cache_root).resolve()).encode()).hexdigest()[:16]
    out=Path(cache_root)/digest;target=out/'world.sdf'
    if target.exists():return target
    out.mkdir(parents=True,exist_ok=True)
    tree=E.parse(source)
    physics=tree.find('./world/physics')
    if physics is not None:
        step=physics.find('max_step_size')
        if step is not None:step.text=str(physics_step)
    batch=0
    for model in tree.findall('.//model'):
        if model.findtext('static','false')!='true':continue
        for link in model.findall('link'):
            groups={}
            for visual in link.findall('visual'):
                # Only generated simple boxes. Preserve uncommon visual options.
                pose=visual.find('pose')
                if visual.find('geometry/box') is None or (pose is not None and pose.attrib):continue
                if any(child.tag not in ('pose','geometry','material','cast_shadows') for child in visual):continue
                material=visual.find('material')
                key=(E.tostring(material) if material is not None else b'',visual.findtext('cast_shadows','true'))
                groups.setdefault(key,[]).append(visual)
            for (_,shadows),visuals in groups.items():
                if len(visuals)<16:continue
                mesh_path=out/f'batch_{batch}.dae';write_mesh(mesh_path,visuals)
                merged=E.SubElement(link,'visual',name=f'batched_boxes_{batch}')
                E.SubElement(merged,'cast_shadows').text=shadows
                mesh=E.SubElement(E.SubElement(merged,'geometry'),'mesh')
                E.SubElement(mesh,'uri').text=str(mesh_path.resolve())
                material=visuals[0].find('material')
                if material is not None:merged.append(E.fromstring(E.tostring(material)))
                for visual in visuals:link.remove(visual)
                batch+=1
    temporary=out/'world.sdf.tmp'
    tree.write(temporary,encoding='utf-8',xml_declaration=True)
    temporary.replace(target)
    return target
