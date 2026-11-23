"""Reserve a slow RPP heading alignment on native structure-inspection legs."""
import math

RATE = .16
MAX_EXTRA = 55.
MIN_REMAINING = 60.


class OpticalAlignment:
    def __init__(self):
        self.reserved = 0.
        self.legs = 0

    def quote(self, kind, pose, xy, normal_rate, remaining):
        if (kind != 'structure_view' or self.legs >= 6 or normal_rate <= RATE
                or remaining < MIN_REMAINING or not all(map(math.isfinite,(*pose,*xy,normal_rate,remaining)))):
            return None
        dx,dy = xy[0]-pose[0],xy[1]-pose[1]
        delta = abs(math.remainder(math.atan2(dy,dx)-pose[2], 2*math.pi))
        if math.hypot(dx,dy) < .55 or delta < .60:
            return None
        extra = 2.*delta*(1./RATE-1./normal_rate)+2.
        if self.reserved+extra > MAX_EXTRA:
            return None
        return extra

    def charge(self, extra):
        self.reserved += extra
        self.legs += 1


def prepare_controller(directory, base_yaml, base_tree):
    """Produce an independent BT whose sole changed action input is the RPP name."""
    import copy
    from pathlib import Path
    import xml.etree.ElementTree as ET
    import yaml

    destination = Path(directory)
    config = yaml.safe_load(Path(base_yaml).read_text())
    params = config['controller_server']['ros__parameters']
    normal = params['FollowPath']
    name = 'OpticalAlignment'
    if name in params or name in params['controller_plugins']:
        raise ValueError('duplicate optical controller')
    if not normal['use_rotate_to_heading'] or not normal['plugin'].endswith('RegulatedPurePursuitController'):
        raise ValueError('optical alignment requires heading rotation with RPP')
    params[name] = copy.deepcopy(normal)
    params[name]['rotate_to_heading_angular_vel'] = min(float(normal['rotate_to_heading_angular_vel']),RATE)
    params['controller_plugins'] = [*params['controller_plugins'],name]
    bt = ET.parse(base_tree)
    actions = bt.findall('.//FollowPath')
    if len(actions)!=1 or actions[0].get('controller_id')!='FollowPath':
        raise ValueError('unexpected default FollowPath action')
    actions[0].set('controller_id',name)
    target_tree = destination/'optical_structure.xml'
    target_yaml = destination/'nav2_optical.yaml'
    for target,content in [(target_tree,ET.tostring(bt.getroot(),encoding='unicode')),
                           (target_yaml,yaml.safe_dump(config,sort_keys=False))]:
        tmp=target.with_suffix(target.suffix+'.tmp')
        tmp.write_text(content)
        tmp.replace(target)
    return str(target_yaml)
