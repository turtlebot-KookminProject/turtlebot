"""Attach an estimated laptop to the existing Standard URDF without scaling it."""
import math
import xml.etree.ElementTree as E


def element(parent,tag,text=None,**attrs):
    e=E.SubElement(parent,tag,{k:str(v) for k,v in attrs.items()})
    if text is not None:e.text=str(text)
    return e


def vector(values):return ' '.join(str(float(v)) for v in values)


def add_box(link,name,size,xyz,color,collision=True):
    visual=element(link,'visual',name=name)
    element(visual,'origin',xyz=vector(xyz),rpy='0 0 0')
    element(element(visual,'geometry'),'box',size=vector(size))
    mat=element(visual,'material',name=name+'_material');element(mat,'color',rgba=color)
    if collision:
        co=element(link,'collision',name=name+'_collision');element(co,'origin',xyz=vector(xyz),rpy='0 0 0')
        element(element(co,'geometry'),'box',size=vector(size))


def add_inertia(link,mass,size,xyz=(0,0,0)):
    a,b,c=size;inertial=element(link,'inertial');element(inertial,'mass',value=mass)
    element(inertial,'origin',xyz=vector(xyz),rpy='0 0 0')
    element(inertial,'inertia',ixx=mass*(b*b+c*c)/12,iyy=mass*(a*a+c*c)/12,
            izz=mass*(a*a+b*b)/12,ixy=0,ixz=0,iyz=0)


def attach_laptop(urdf,config):
    root=E.fromstring(urdf);parent=config['parent_link']
    if root.find(f"link[@name='{parent}']") is None:raise ValueError(f'Laptop mounting link not found: {parent}')
    if root.find("link[@name='laptop_base']") is not None:raise ValueError('Laptop already attached')
    for key in ['base_depth','base_width','base_thickness','base_mass','screen_width','screen_height','screen_thickness','screen_mass']:
        if not math.isfinite(config[key]) or config[key]<=0:raise ValueError(f'Invalid laptop {key}')
    angle=config['opening_angle_deg']
    if not 90<=angle<=135:raise ValueError('Supported laptop opening angle: 90..135 degrees')
    dx,dy,dz=config['mount_offset_xyz'];th=config['base_thickness'];depth=config['base_depth'];width=config['base_width']
    base=element(root,'link',name='laptop_base')
    add_box(base,'laptop_chassis',(depth,width,th),(0,0,0),'.48 .50 .53 1')
    add_inertia(base,config['base_mass'],(depth,width,th))
    # Thin decorative parts have no independent collisions or inertia.
    add_box(base,'keyboard',(depth*.57,width*.9,.001),(-depth*.08,0,th/2+.0008),'.045 .05 .06 1',False)
    add_box(base,'touchpad',(depth*.18,width*.29,.001),(depth*.33,0,th/2+.0008),'.25 .27 .30 1',False)
    for row in range(4):add_box(base,f'key_row_{row}',(.0015,width*.87,.0005),(-depth*.29+row*.025,0,th/2+.0016),'.30 .32 .35 1',False)
    joint=element(root,'joint',name='laptop_mount_joint',type='fixed');element(joint,'parent',link=parent);element(joint,'child',link='laptop_base')
    element(joint,'origin',xyz=vector((dx,dy,dz+th/2)),rpy='0 0 0')
    display=element(root,'link',name='laptop_display');sw=config['screen_width'];sh=config['screen_height'];st=config['screen_thickness']
    add_box(display,'screen_housing',(st,sw,sh),(0,0,sh/2),'.065 .07 .08 1')
    add_box(display,'screen_panel',(.001,sw*.97,sh*.94),(st/2+.0007,0,sh*.52),'.06 .26 .43 1',False)
    # Inertial origin is at the screen centre; fixed-joint reduction shifts it correctly.
    add_inertia(display,config['screen_mass'],(st,sw,sh),(0,0,sh/2))
    hinge=element(root,'joint',name='laptop_hinge_joint',type='fixed');element(hinge,'parent',link='laptop_base');element(hinge,'child',link='laptop_display')
    element(hinge,'origin',xyz=vector((-depth/2,0,th/2)),rpy=vector((0,-math.radians(angle-90),0)))
    # Prevent Gazebo material conversion from inheriting the robot's dark material.
    for name in ['laptop_base','laptop_display']:
        gz=element(root,'gazebo',reference=name);element(gz,'selfCollide','false')
    return E.tostring(root,encoding='unicode')
