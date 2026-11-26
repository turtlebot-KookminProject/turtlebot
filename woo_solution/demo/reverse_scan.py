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


def rear_scan_reason(scan, transform, *, max_gap_m=0.0, max_unknown_ratio=0.0):
    """Empty string if each rear-sweep ray has a measured return past the envelope.

    When both `max_gap_m` and `max_unknown_ratio` are positive, narrow isolated
    bad/missing returns inside the rear arc (never at the arc boundary, and only
    when both adjacent beams report clear space at least 5 cm beyond the sweep
    limit) are bridged up to `max_gap_m` provided total unknown rear rays stay
    within `max_unknown_ratio`.
    """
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
    rear_rays = []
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
        theta = math.atan2(-dy, -dx)  # continuous angular coordinate centered on base_link rear (-x)
        if not math.isfinite(measured) or not scan.range_min <= measured <= scan.range_max:
            rear_rays.append((theta, limit, False, None, False))
        elif measured <= limit:
            return "return_in_sweep"
        elif scan.range_min >= limit:
            rear_rays.append((theta, limit, False, None, True))
        else:
            rear_rays.append((theta, limit, True, float(measured), False))
    unknown_count = sum(1 for _, _, clear, _, _ in rear_rays if not clear)
    if not unknown_count:
        return ""
    if max_gap_m <= 0 or max_unknown_ratio <= 0 or not rear_rays:
        return "unobserved_sweep"
    if any(unbridgeable for _, _, clear, _, unbridgeable in rear_rays if not clear):
        return "unobserved_sweep"
    if unknown_count / len(rear_rays) > max_unknown_ratio:
        return "unobserved_sweep"
    rear_rays.sort(key=lambda item: item[0])
    adj_limit = 1.5 * abs(step)
    i = 0
    while i < len(rear_rays):
        if rear_rays[i][2]:
            i += 1
            continue
        j = i
        max_lim = rear_rays[i][1]
        while (j + 1 < len(rear_rays) and not rear_rays[j + 1][2]
               and (rear_rays[j + 1][0] - rear_rays[j][0]) <= adj_limit):
            j += 1
            max_lim = max(max_lim, rear_rays[j][1])
        # Do not bridge across the open boundary of the rear sweep or a non-adjacent jump.
        if i == 0 or j == len(rear_rays) - 1:
            return "unobserved_sweep"
        prev_ray, next_ray = rear_rays[i - 1], rear_rays[j + 1]
        if ((rear_rays[i][0] - prev_ray[0]) > adj_limit
                or (next_ray[0] - rear_rays[j][0]) > adj_limit):
            return "unobserved_sweep"
        if prev_ray[3] <= prev_ray[1] + 0.05 or next_ray[3] <= next_ray[1] + 0.05:
            return "unobserved_sweep"
        span = next_ray[0] - prev_ray[0]
        if max_lim * span > max_gap_m:
            return "unobserved_sweep"
        i = j + 1
    return ""
