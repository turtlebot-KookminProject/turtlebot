import math
from pathlib import Path
import xml.etree.ElementTree as E
import numpy as np
import pytest,yaml,xacro
from ament_index_python.packages import get_package_share_directory
from osp_exploration.robot_payload import attach_laptop


def fixture():
    source=Path(get_package_share_directory('nav2_minimal_tb4_description'))/'urdf/standard/turtlebot4.urdf.xacro'
    bare=xacro.process_file(str(source)).toxml()
    cfg=yaml.safe_load((Path(__file__).resolve().parents[1]/'config/laptop.yaml').read_text())
    return bare,cfg


def test_payload_does_not_scale_or_replace_robot_and_has_physical_mass():
    bare,cfg=fixture();a=E.fromstring(bare);b=E.fromstring(attach_laptop(bare,cfg))
    original={e.get('name'):E.tostring(e) for e in a if e.tag in ['link','joint']}
    for name,xml in original.items():assert xml==E.tostring(next(e for e in b if e.get('name')==name))
    added=[b.find("link[@name='laptop_base']"),b.find("link[@name='laptop_display']")]
    assert sum(float(l.find('inertial/mass').get('value')) for l in added)==pytest.approx(1.5)
    for link in added:
        assert link.find('collision/geometry/box') is not None
        inertia=link.find('inertial/inertia');diag=[float(inertia.get(k)) for k in ['ixx','iyy','izz']]
        assert min(diag)>0 and max(diag)<sum(diag)-max(diag)


def test_laptop_mount_and_opening_geometry():
    bare,cfg=fixture();r=E.fromstring(attach_laptop(bare,cfg))
    mount=r.find("joint[@name='laptop_mount_joint']");assert mount.get('type')=='fixed'
    assert mount.find('parent').get('link')=='tower_sensor_plate'
    hinge=r.find("joint[@name='laptop_hinge_joint']/origin")
    assert list(map(float,hinge.get('rpy').split()))[1]==pytest.approx(-math.radians(20))
    assert cfg['base_width']<.339


def test_reject_unsafe_or_incompatible_payload_configuration():
    bare,cfg=fixture();bad=dict(cfg);bad['base_mass']=-1
    with pytest.raises(ValueError):attach_laptop(bare,bad)
    with pytest.raises(ValueError):attach_laptop(attach_laptop(bare,cfg),cfg)
