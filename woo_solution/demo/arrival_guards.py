"""Read-only checks for a stationary Nav2 turn. All times are acquisition times."""
import math
import time

import cv2
import numpy as np
from rclpy.time import Time
from tf2_ros import TransformException

from mac_view_goal import turn_space


class Veto(ValueError):
    pass


def require(condition, reason):
    if not condition:
        raise Veto(reason)


def age(header, now, maximum, label, receipt):
    require(header is not None and header.frame_id, label + '_missing')
    stamp = header.stamp.sec + header.stamp.nanosec * 1e-9
    receipt[label + '_age_s'] = now - stamp
    require(stamp > 0 and 0 <= now - stamp <= maximum, label + '_stale')


def planar(transform):
    t, q = transform.translation, transform.rotation
    require(all(map(math.isfinite, (t.x, t.y, t.z, q.x, q.y, q.z, q.w)))
            and abs(sum(v*v for v in (q.x,q.y,q.z,q.w)) - 1.) < .002, 'invalid_tf')
    # A laser can be mounted upside down. Transform both scan-plane axes.
    axes = np.array([[1-2*(q.y*q.y+q.z*q.z), 2*(q.x*q.y+q.w*q.z)],
                     [2*(q.x*q.y-q.w*q.z), 1-2*(q.x*q.x+q.z*q.z)]])
    require(abs(np.linalg.det(axes)) > .998, 'tilted_sensor_or_grid')
    return np.array([t.x,t.y]), axes


def in_base(node, header, points):
    if header.frame_id == 'base_link':
        return np.asarray(points)
    tr = node.tf.lookup_transform('base_link', header.frame_id, Time.from_msg(header.stamp))
    origin, axes = planar(tr.transform)
    return np.asarray(points) @ axes + origin


def map_pose(node, receipt):
    now = node.now()
    msg = node.map_msg
    age(msg.header if msg else None, now, 1.5, 'map', receipt)
    require(msg.header.frame_id == 'map', 'map_frame')
    t = node.tf.lookup_transform('map', 'base_link', Time())
    age(t.header, now, .25, 'pose', receipt)
    xy, axes = planar(t.transform)
    require(np.linalg.det(axes) > .998, 'inverted_base')
    return [*xy.tolist(), math.atan2(axes[0,1],axes[0,0])]


def guard(node, observer, pose, receipt):
    now = node.now()
    cost, scan, poly, pair = node.local_costmap, observer.scan, observer.footprint, observer.pair
    for msg, limit, key in ((cost,1.,'costmap'),(scan,.45,'laser'),(poly,.6,'footprint')):
        age(msg.header if msg else None, now, limit, key, receipt)
    age(pair, now, .45, 'rgbd_pair', receipt)
    require(node.camera_k is not None, 'uncalibrated')
    require(node.spin.server_is_ready(), 'spin_unavailable')
    require(not node._robot_offline() and 0 <= time.monotonic()-node._guard_at <= 1.5
            and math.isfinite(node.guard_radial), 'guard_or_odom_stale')
    receipt['native_radial_m'] = node.guard_radial
    require(not node.perimeter_guard_hold and not node._robot_spot_blocked()
            and not node._blocked_scan_at_current_pose(), 'native_block')
    configured = float(node.reposition_turn_radius)
    require(0 < configured <= 1., 'native_radius_missing')
    vertices = in_base(node, poly.header, [[p.x,p.y] for p in poly.polygon.points])
    require(len(vertices) >= 3 and np.isfinite(vertices).all()
            and cv2.pointPolygonTest(vertices.astype('float32'), (0.,0.), False) > 0, 'invalid_footprint')
    radius = max(configured, float(np.max(np.linalg.norm(vertices, axis=1))))
    receipt['footprint_radius_m'] = radius
    require(radius <= 1., 'invalid_footprint')
    # Use W22B's native full disk, inflation threshold and arrival tolerance.
    require(next(turn_space(cost,[pose[:2]],radius,node.tf)) is None, 'local_turn_clearance')
    ranges = np.asarray(scan.ranges, dtype=float)
    inc = abs(scan.angle_increment)
    require(len(ranges) >= 180 and 0 < inc <= math.radians(2.1)
            and inc*len(ranges) >= math.tau-math.radians(2.)
            and abs(scan.angle_min+(len(ranges)-1)*scan.angle_increment-scan.angle_max) < inc
            and 0 <= scan.range_min < radius and scan.range_max > radius+.1, 'laser_coverage')
    require((np.isposinf(ranges) | ((ranges >= scan.range_min) & (ranges <= scan.range_max))).all(),
            'laser_unknown')
    angles = scan.angle_min+np.arange(len(ranges))*scan.angle_increment
    observed = np.minimum(ranges, scan.range_max)
    hits = in_base(node, scan.header, np.column_stack((observed*np.cos(angles),observed*np.sin(angles))))
    clearance = float(np.min(np.linalg.norm(hits,axis=1)))
    receipt['laser_min_base_m'] = clearance
    require(clearance > radius+.035, 'laser_clearance')


DATA_ERRORS = (Veto, TransformException, ValueError, TypeError, AttributeError, IndexError, OverflowError, cv2.error)
