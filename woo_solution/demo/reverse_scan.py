"""Raw planar LiDAR evidence for the short, slow Create 3 reverse recovery."""
import math


# 0.175 m body radius plus 35 mm for range noise, beam spacing and the small
# lateral displacement of a slow curved reverse. Bounds are for this recovery,
# not for a larger payload or a holonomic platform.
PADDED_RADIUS = 0.210
MAX_REVERSE = 0.08
MAX_TURN = 0.30
SCAN_TTL = 0.30
# 0.08 m/s * (scan age + watchdog + modeled 0.12 s transport delay +
# 0.5 s command timeout) plus braking at 0.5 m/s² is under 0.09 m.
REVERSE_DISTANCE = 0.09


def rear_scan_reason(scan, transform):
    """Empty string if each rear-sweep ray has a measured return past the envelope."""
    q, tr = transform.rotation, transform.translation
    step = scan.angle_increment
    if not all(math.isfinite(x) for x in (
            q.x, q.y, q.z, q.w, tr.x, tr.y, scan.angle_min, step, scan.range_min, scan.range_max)):
        return "geometry"
    # Accept horizontal scanners mounted upright or inverted. Other planes
    # cannot support a horizontal range test. Require a full, dense revolution.
    normal_z = 1 - 2 * (q.x*q.x + q.y*q.y)
    if (abs(sum(v*v for v in (q.x, q.y, q.z, q.w)) - 1) > 1e-4
            or abs(normal_z) < 0.9999 or math.hypot(tr.x, tr.y) >= PADDED_RADIUS
            or not 0 < scan.range_min < scan.range_max
            or not 0 < abs(step) <= math.radians(1.01)
            or not 2*math.pi - math.radians(1.01) <= (len(scan.ranges)-1)*abs(step) <= 2*math.pi + 1e-4):
        return "geometry"
    yaw = math.atan2(2*(q.w*q.z + q.x*q.y), 1 - 2*(q.y*q.y + q.z*q.z))
    sign = 1 if normal_z > 0 else -1
    start, delta = yaw + sign*scan.angle_min, sign*step
    # From the scanner, intersect each ray with the outside of the padded
    # rear semicircle at the endpoint and its two tangent sides up to x=0.
    cx, cy = -REVERSE_DISTANCE - tr.x, -tr.y
    unknown = False
    for i, measured in enumerate(scan.ranges):
        a = start + i*delta
        dx, dy = math.cos(a), math.sin(a)
        limit = 0.
        cross = cx*dy - cy*dx
        if abs(cross) <= PADDED_RADIUS:
            t = cx*dx + cy*dy + math.sqrt(max(0., PADDED_RADIUS**2 - cross**2))
            if tr.x + t*dx <= -REVERSE_DISTANCE:
                limit = t
        if abs(dy) > 1e-9:
            t = (math.copysign(PADDED_RADIUS, dy) - tr.y) / dy
            if -REVERSE_DISTANCE <= tr.x + t*dx <= 0:
                limit = max(t, limit)
        if limit <= 0:
            continue
        if not math.isfinite(measured) or not scan.range_min <= measured <= scan.range_max:
            unknown = True
        elif measured <= limit:
            return "return_in_sweep"
        elif scan.range_min >= limit:
            unknown = True
    return "unobserved_sweep" if unknown else ""
