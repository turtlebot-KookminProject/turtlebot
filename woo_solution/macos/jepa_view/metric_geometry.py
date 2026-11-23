"""Projection of a scored RGB tile and registered depth into a map observation pose."""

from functools import lru_cache
import math

import cv2
import numpy as np


def matrix(transform):
    q = transform.rotation
    p = transform.translation
    rotation = np.array([q.x, q.y, q.z, q.w])
    if not np.isfinite(rotation).all() or abs(np.linalg.norm(rotation) - 1) > 0.001:
        raise ValueError("invalid_transform")
    a = np.eye(4)
    x, y, z, w = rotation / np.linalg.norm(rotation)
    a[:3, :3] = [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]
    a[:3, 3] = [p.x, p.y, p.z]
    if not np.isfinite(a).all():
        raise ValueError("invalid_transform")
    return a


def depth_array(msg):
    if (msg.height, msg.width) not in ((360, 640), (720, 1280)) or msg.encoding not in ("16UC1", "32FC1"):
        raise ValueError("unmatched_depth_geometry")
    integer = msg.encoding == "16UC1"
    dtype = np.dtype((">" if msg.is_bigendian else "<") + ("u2" if integer else "f4"))
    if len(msg.data) != msg.height * msg.step or msg.step < msg.width * dtype.itemsize:
        raise ValueError("depth_stride")
    view = np.ndarray(
        (msg.height, msg.width), dtype=dtype, buffer=bytes(msg.data), strides=(msg.step, dtype.itemsize)
    )
    return view.astype(np.float32) * (0.001 if integer else 1.0)


@lru_cache(maxsize=4)
def rectification(k_values, d_values, width, height):
    k = np.reshape(k_values, (3, 3)).copy()
    k[:2] *= width / 1280.0
    return cv2.initUndistortRectifyMap(k, np.array(d_values), np.eye(3), k, (width, height), cv2.CV_32FC1)


def rectify_inputs(gray, z, box, uv, k, info):
    d = np.asarray(info.d, dtype=float)
    if not np.isfinite(d).all():
        raise ValueError("invalid_distortion")
    if d.size and np.any(abs(d) > 1.0e-7):
        if info.distortion_model not in ("plumb_bob", "rational_polynomial") or len(d) not in (4, 5, 8):
            raise ValueError("unsupported_distortion_model")
        left, top, right, bottom = box
        corners = np.array([[left, top], [right, top], [left, bottom], [right, bottom], uv], np.float64)
        rect = cv2.undistortPoints(corners[:, None, :], k, d, P=k).reshape(-1, 2)
        if not np.isfinite(rect).all() or np.any(rect[-1] < 0) or np.any(rect[-1] >= [1280, 720]):
            raise ValueError("outside_rectified_camera")
        # Check the inverse at the measured rays before accepting a rational camera model.
        rays = np.column_stack(
            ((rect[:, 0] - k[0, 2]) / k[0, 0], (rect[:, 1] - k[1, 2]) / k[1, 1], np.ones(5))
        )
        raw, _ = cv2.projectPoints(rays, np.zeros(3), np.zeros(3), k, d)
        if not np.isfinite(raw).all() or np.max(np.linalg.norm(raw[:, 0] - corners, axis=1)) > 1.0:
            raise ValueError("unstable_distortion_inverse")
        uv = rect[-1].tolist()
        box = [*rect[:4].min(axis=0), *rect[:4].max(axis=0)]
        args = tuple(k.ravel()), tuple(d)
        gray = cv2.remap(gray, *rectification(*args, 1280, 720), cv2.INTER_LINEAR)
        z = cv2.remap(
            z,
            *rectification(*args, z.shape[1], z.shape[0]),
            cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=float("nan"),
        )
    if z.shape == (720, 1280):
        z = z[::2, ::2]
    return gray, z, box, uv


def paper_quads(gray):
    # Use light card boundaries even when the central print has insufficient contrast.
    _, mask = cv2.threshold(gray, 211, 255, cv2.THRESH_BINARY)
    contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    scored = []
    for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:256]:
        x, y, w, h = cv2.boundingRect(contour)
        if min(w, h) < 8 or max(w, h) > 200 or min(x, y, gray.shape[1] - x - w, gray.shape[0] - y - h) < 2:
            continue
        q = cv2.approxPolyDP(contour, 0.035 * cv2.arcLength(contour, True), True)
        if len(q) != 4 or not cv2.isContourConvex(q):
            continue
        q = q.reshape(4, 2).astype(np.float32)
        edges = np.linalg.norm(q - np.roll(q, 1, axis=0), axis=1)
        if edges.min() < 7 or edges.max() > 2.8 * edges.min() or cv2.contourArea(q) < 0.72 * w * h:
            continue
        target = np.float32([[6, 6], [33, 6], [33, 33], [6, 33]])
        patch = cv2.warpPerspective(
            gray, cv2.getPerspectiveTransform(q, target), (40, 40), borderMode=cv2.BORDER_REPLICATE
        )
        margins = []
        for _ in range(4):
            margins.append(float(np.median(patch[8:11, 13:27])) - float(np.median(patch[1:4, 13:27])))
            patch = np.rot90(patch)
        if sorted(margins)[1] >= 32:
            scored.append((0.55 + 0.16 * min(1.0, np.median(margins) / 110), q))
    return scored


class DepthRejection(ValueError):
    """Structured depth evidence for the stamped ROS rejection message."""

    def __init__(self, reason, details):
        super().__init__(reason)
        self.details = details


def local_depth(gray, depth, box, uv, raw_box, raw_maps=None, raw_step=2):
    """Find a measured ray on one supported surface near the RGB evidence."""
    x0, y0, x1, y1 = box
    anchor = uv
    width, height = x1 - x0, y1 - y0
    source, quad = "tile", None
    for _, card in sorted(paper_quads(gray), key=lambda item: -item[0]):
        u, v = card.mean(axis=0)
        if x0 <= u < x1 and y0 <= v < y1:
            anchor, quad, source = [float(u), float(v)], card, "quad"
            width = min(width, float(np.ptp(card[:, 0])))
            height = min(height, float(np.ptp(card[:, 1])))
            break

    # Depth lives on every second RGB pixel. Search the central half of the
    # evidence, at most 20 RGB pixels from the anchor along either axis.
    u, v = anchor
    rx, ry = min(width / 4, 20), min(height / 4, 20)
    left = max(0, math.ceil((u - rx) / 2) - 2)
    right = min(depth.shape[1], math.floor((u + rx) / 2) + 3)
    top = max(0, math.ceil((v - ry) / 2) - 2)
    bottom = min(depth.shape[0], math.floor((v + ry) / 2) + 3)
    yy, xx = np.mgrid[top:bottom, left:right]
    pixels_x, pixels_y = 2 * xx, 2 * yy
    if raw_maps is None:
        raw_x, raw_y = pixels_x, pixels_y
    else:
        # Nearest-neighbour remapping can reuse an original depth sample.
        raw_x, raw_y = (raw_step * np.rint(m[pixels_y, pixels_x] / raw_step) for m in raw_maps)
    left_raw, top_raw, right_raw, bottom_raw = raw_box
    inside = (raw_x >= left_raw) & (raw_x < right_raw) & (raw_y >= top_raw) & (raw_y < bottom_raw)
    if quad is not None:
        # Both support and aim must be on the visible card and in the scored tile.
        signs = [
            (q[0] - p[0]) * (pixels_y - p[1]) - (q[1] - p[1]) * (pixels_x - p[0])
            for p, q in zip(quad, np.roll(quad, -1, axis=0))
        ]
        inside &= (np.min(signs, axis=0) >= 0) | (np.max(signs, axis=0) <= 0)

    z = depth[top:bottom, left:right]
    valid = inside & np.isfinite(z) & (z > 0.18) & (z < 5.5)
    search = valid & (abs(pixels_x - u) <= rx) & (abs(pixels_y - v) <= ry)
    rows, cols = np.nonzero(search)
    distance_sq = (pixels_x[rows, cols] - u) ** 2 + (pixels_y[rows, cols] - v) ** 2
    order = np.argsort(distance_sq, kind="stable")
    original_xy = (raw_x, raw_y) if raw_maps is not None else None
    details = dict(
        aim_source=source,
        anchor_xy=[float(u), float(v)],
        valid_aim_px=int(len(rows)),
        max_patch_valid_px=0,
        max_connected_px=0,
    )
    row, col, median, count = _select_surface(z, valid, rows[order], cols[order], original_xy, details)
    return dict(
        aim=[int(pixels_x[row, col]), int(pixels_y[row, col])],
        aim_source=source,
        depth_m=median,
        depth_support_px=count,
    )


def _select_surface(z, valid, rows, cols, original_xy, details):
    """Choose the closest supported ray, checking the other rays for ambiguity."""
    best = None
    min_depth, max_depth = math.inf, -math.inf
    dense = stable = False
    for y, x in zip(rows, cols):
        ys, xs = slice(max(0, y - 2), y + 3), slice(max(0, x - 2), x + 3)
        patch = z[ys, xs]
        measured = valid[ys, xs]
        values = patch[measured]
        details["max_patch_valid_px"] = max(details["max_patch_valid_px"], values.size)
        if values.size < 15:  # Original 60% of a full 5x5 window, including at tile edges.
            continue
        if best is not None and values.min() >= min_depth and values.max() <= max_depth:
            continue
        dense = True
        low, median, high = np.quantile(values, [0.1, 0.5, 0.9])
        if high - low > 0.20 or abs(z[y, x] - median) > 0.10:
            continue
        stable = True
        inliers = measured & (abs(patch - median) <= 0.10)
        _, labels, stats, _ = cv2.connectedComponentsWithStats(inliers.astype(np.uint8), connectivity=4)
        cy, cx = y - ys.start, x - xs.start
        label = labels[cy, cx]
        px, py, w, h, count = stats[label]
        if not label:
            continue
        if original_xy is not None:
            component = labels == label
            original = np.column_stack([m[ys, xs][component] for m in original_xy])
            count = len(np.unique(original, axis=0))
        details["max_connected_px"] = max(details["max_connected_px"], int(count))
        if count < 15 or min(w, h) < 4 or not (px < cx < px + w - 1 and py < cy < py + h - 1):
            continue
        min_depth, max_depth = min(min_depth, median), max(max_depth, median)
        if max_depth - min_depth > 0.20:
            details["surface_range_m"] = [float(min_depth), float(max_depth)]
            raise DepthRejection("depth_ambiguous_surfaces", details)
        if best is None:
            best = (y, x, float(median), int(count))
    if best is None:
        if stable:
            raise DepthRejection("depth_disconnected_support", details)
        if dense:
            raise DepthRejection("depth_unstable_patch", details)
        raise DepthRejection("depth_insufficient_" + details["aim_source"] + "_support", details)
    return best


def project(region, rgb, depth, info, mount, base_to_map):
    if region["image_wh"] != [1280, 720] or (info.width, info.height) != (1280, 720):
        raise ValueError("unmatched_rgb_geometry")
    k = np.array(info.k, dtype=float).reshape(3, 3)
    if (
        not np.isfinite(k).all()
        or min(k[0, 0], k[1, 1]) <= 0
        or not (0 < k[0, 2] < 1280 and 0 < k[1, 2] < 720)
    ):
        raise ValueError("invalid_calibration")
    image = cv2.imdecode(np.frombuffer(bytes(rgb.data), np.uint8), cv2.IMREAD_COLOR)
    if image is None or image.shape != (720, 1280, 3):
        raise ValueError("invalid_rgb")
    u, v = region["point_xy"]
    x0, y0, x1, y1 = raw_box = region["tile_bbox_xyxy"]
    if not (0 <= x0 <= u < x1 <= 1280 and 0 <= y0 <= v < y1 <= 720):
        raise ValueError("invalid_region")
    gray, z, box, uv = rectify_inputs(
        cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), depth_array(depth), raw_box, [u, v], k, info
    )
    maps = None
    if np.any(np.abs(info.d) > 1.0e-7):
        maps = rectification(tuple(k.ravel()), tuple(info.d), 1280, 720)
    measurement = local_depth(gray, z, box, uv, raw_box, maps, 1280 // depth.width)
    u, v = measurement["aim"]
    distance_z = measurement["depth_m"]
    optical = np.array(
        [(u - k[0, 2]) * distance_z / k[0, 0], (v - k[1, 2]) * distance_z / k[1, 1], distance_z, 1.0]
    )
    point = mount @ optical
    angle = math.atan2(point[1], point[0])
    advance = max(0.0, math.hypot(*point[:2]) - 1.05)
    if advance > 4:
        raise ValueError("travel_limit")

    # Keep the original corridor sampling, minimum observations, footprint,
    # obstacle height band and braking margin for the selected bearing.
    yy, xx = np.mgrid[: z.shape[0] : 4, : z.shape[1] : 4]
    zz = z[yy, xx]
    valid = np.isfinite(zz) & (zz > 0.18) & (zz < 5.5)
    zz, xx, yy = zz[valid], xx[valid], yy[valid]
    cloud = np.stack(
        [(2 * xx - k[0, 2]) * zz / k[0, 0], (2 * yy - k[1, 2]) * zz / k[1, 1], zz, np.ones_like(zz)]
    )
    bx, by, bz, _ = mount @ cloud
    cos_a, sin_a = math.cos(angle), math.sin(angle)
    ahead = cos_a * bx + sin_a * by
    observed = (ahead > 0.05) & (abs(-sin_a * bx + cos_a * by) < 0.275)
    if np.count_nonzero(observed) < 6:
        raise ValueError("corridor_unobserved")
    hazards = ahead[observed & (bz > 0.035) & (bz < 0.36)]
    allowed = min(advance, max(0.0, float(hazards.min()) - 0.30)) if hazards.size else advance

    heading = base_to_map[:3, :3] @ [cos_a, sin_a, 0.0]
    if np.linalg.norm(heading[:2]) < 0.5:
        raise ValueError("invalid_base_orientation")
    endpoint = base_to_map[:3, 3] + allowed * heading
    target = base_to_map @ point
    return dict(
        x=float(endpoint[0]),
        y=float(endpoint[1]),
        yaw=math.atan2(heading[1], heading[0]),
        frame_id="map",
        advance_m=float(allowed),
        corridor_limited=bool(allowed < advance),
        target_xy=[float(target[0]), float(target[1])],
        **measurement,
    )
