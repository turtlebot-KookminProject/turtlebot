"""Geometry for registered depth and planar laser data in the robot frame."""

from dataclasses import dataclass
from functools import lru_cache
import cv2
import numpy as np
from scipy.spatial.transform import Rotation


def stamp_key(stamp, frame):
    return stamp.sec * 10**9 + stamp.nanosec, frame


def matrix(transform):
    q = transform.rotation
    p = transform.translation
    rotation = np.array([q.x, q.y, q.z, q.w])
    if not np.isfinite(rotation).all() or abs(np.linalg.norm(rotation) - 1) > 0.001:
        raise ValueError("invalid_transform")
    a = np.eye(4)
    a[:3, :3] = Rotation.from_quat(rotation).as_matrix()
    a[:3, 3] = [p.x, p.y, p.z]
    if not np.isfinite(a).all():
        raise ValueError("invalid_transform")
    return a


def depth_array(msg):
    if (msg.height, msg.width) not in ((360, 640), (720, 1280)) or msg.encoding not in (
        "16UC1",
        "32FC1",
    ):
        raise ValueError("unmatched_depth_geometry")
    integer = msg.encoding == "16UC1"
    dtype = np.dtype((">" if msg.is_bigendian else "<") + ("u2" if integer else "f4"))
    if len(msg.data) != msg.height * msg.step or msg.step < msg.width * dtype.itemsize:
        raise ValueError("depth_stride")
    view = np.ndarray(
        (msg.height, msg.width),
        dtype=dtype,
        buffer=bytes(msg.data),
        strides=(msg.step, dtype.itemsize),
    )
    return view.astype(np.float32) * (0.001 if integer else 1.0)


@lru_cache(maxsize=4)
def rectification(k_values, d_values, width, height):
    k = np.reshape(k_values, (3, 3)).copy()
    k[:2] *= width / 1280.0
    return cv2.initUndistortRectifyMap(
        k, np.array(d_values), np.eye(3), k, (width, height), cv2.CV_32FC1
    )


def rot(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s], [s, c]])


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


@dataclass
class Scan:
    xy: np.ndarray
    ranges: np.ndarray
    origin: np.ndarray
    first: float
    inc: float


def read_scan(ranges, amin, inc, near, far, origin, yaw):
    z = np.asarray(ranges, float)
    if (
        z.ndim != 1
        or len(z) < 40
        or not np.isfinite([amin, inc, near, far, *origin, yaw]).all()
        or inc == 0
        or not 0 < near < far
    ):
        return None
    if inc < 0:
        amin += (len(z) - 1) * inc
        inc = -inc
        z = z[::-1]
    span = (len(z) - 1) * inc
    if not 2 * np.pi - 4 * inc <= span <= 2 * np.pi + inc:
        return None
    # Physical RPLIDAR includes 720 measured rays across 359 degrees.
    # Preserve the seam as unknown; never synthesize returns across the gap.
    if span < 2 * np.pi - 1.5 * inc:
        missing = max(1, round((2 * np.pi - span) / inc) - 1)
        z = np.pad(z, (0, missing), constant_values=np.nan)
    a = amin + yaw + np.arange(len(z)) * inc
    z = np.where(np.isfinite(z) & (z >= near) & (z <= far), z, np.nan)
    return Scan(
        origin + z[:, None] * np.column_stack((np.cos(a), np.sin(a))),
        z,
        np.asarray(origin),
        amin + yaw,
        inc,
    )


def depth_points(depth, k, mount):
    h, w = depth.shape
    ys, xs = np.mgrid[2:h:4, 2:w:4]
    # k is the registered depth grid calibration.
    z = depth[ys, xs]
    ok = np.isfinite(z) & (z > 0.2) & (z < 6.0)
    p = np.stack(
        (
            (xs[ok] - k[0, 2]) / k[0, 0] * z[ok],
            (ys[ok] - k[1, 2]) / k[1, 1] * z[ok],
            z[ok],
        ),
        axis=1,
    )
    return p @ mount[:3, :3].T + mount[:3, 3]
