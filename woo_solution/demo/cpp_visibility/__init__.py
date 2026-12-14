"""Opt-in C++17 ray casting for VisibilityPlanner.surfaces (TB4_CPP_VIS=1, build.sh on Linux).

One call casts one pose. The kernel reads the caller's grid and the planner's own
ray table at the moment the Python method would, keeps nothing between calls and
writes only its private result buffer. There is no earlier result to revalidate and
nothing to undo, and the callers run exactly as they do without it.

Whatever the kernel cannot reproduce byte for byte is left to the Python method.
A result outside the contract ends the kernel's use for the rest of the process.
"""
import ctypes
import logging
import threading
from functools import lru_cache
from pathlib import Path

import numpy as np
from osp_tb4.core import VisibilityPlanner

ABI = 2
_LIBRARY = Path(__file__).with_name("libvisibility.so")
_LOG = logging.getLogger(__name__)
# Importing this package under a second name must not wrap the wrapper.
_python = getattr(VisibilityPlanner.surfaces, "__wrapped__", VisibilityPlanner.surfaces)
_kernels = {}  # grid dtype -> kernel. Emptied when a result is rejected.
_tables = {}   # id(ray table) -> addresses of that live table
_lock = threading.Lock()
# Cells. A pose and a ray sample each stay below it, so every sampled index is below
# 2**31 and the Python method's int32 floor is exact. Past that it is platform specific.
_FAR = float(2 ** 30)
_UNWRITTEN = 0xFFFFFFFF


class _Rejected(Exception):
    """The kernel broke its contract."""


def _table(cache):
    """Addresses for one ray table built by the Python method, None if it is not as expected."""
    try:
        _, offsets, _, _, dcol, drow = cache
        rays, samples = dcol.shape
        usable = (0 < rays * samples < _UNWRITTEN and offsets.shape == (rays, samples, 2)
                  and all(type(a) is np.ndarray and a.dtype == np.float64 and a.flags.c_contiguous
                          and a.flags.aligned for a in (offsets, dcol, drow))
                  and drow.shape == dcol.shape
                  and bool(np.abs(dcol).max() < _FAR) and bool(np.abs(drow).max() < _FAR))  # False for NaN
    except (TypeError, ValueError, AttributeError):
        usable = False
    if len(_tables) >= 8:
        _tables.clear()
    # The entry keeps the tuple alive, so its id cannot be reused while it is here.
    table = _tables[id(cache)] = (
        cache, dcol.ctypes.data, drow.ctypes.data, rays, samples, offsets.reshape(-1, 2),
        ctypes.c_uint32 * rays, b"\xff" * (4 * rays)) if usable else (cache, None)
    return table


def _native(kernel, self, grid, resolution, origin, robot):
    """VisibilityPlanner.surfaces from `kernel`. None where only the Python method will do."""
    # Every read and conversion below is the Python method's, in its order, so a bad
    # argument raises what it raises there.
    angles = self._angles
    if type(angles) is not np.ndarray or angles.ndim != 1 or not len(angles) or grid.ndim != 2:
        return None
    res_f = float(resolution)
    yaw_f = float(origin[2])
    key = (res_f, yaw_f, float(self.max_range), len(angles), float(angles[0]), float(angles[-1]))
    cache = self._ray_cache  # read once: a rebuild cannot swap the table mid-call
    if cache is None or cache[0] != key:
        return None  # the Python method builds the table for these inputs
    table = _tables.get(id(cache))
    if table is None or table[0] is not cache:
        table = _table(cache)
    if table[1] is None or table[3] != len(angles):
        return None
    _, dcol, drow, rays, samples, offsets, buffer, unwritten = table
    cs, sn = cache[2], cache[3]
    robot_xy = np.asarray(robot, dtype=np.float64)[:2]
    dx = float(robot_xy[0] - origin[0])
    dy = float(robot_xy[1] - origin[1])
    c0 = (cs * dx + sn * dy) / res_f
    r0 = (-sn * dx + cs * dy) / res_f
    if not (-_FAR < c0 < _FAR and -_FAR < r0 < _FAR):
        return None
    shape, strides = grid.shape, grid.strides
    hits = buffer.from_buffer_copy(unwritten)
    count = kernel(grid.ctypes.data, strides[0], strides[1], shape[0], shape[1],
                   dcol, drow, rays, samples, c0, r0, hits)
    try:
        if count > rays:
            raise IndexError(f"{count} hits for {rays} rays")
        hits = np.frombuffer(hits, np.uint32, count)
        # take() checks every index. An unwritten slot is out of range as well.
        return angles.take(hits // samples), robot_xy + offsets.take(hits, 0)
    except IndexError as exc:
        raise _Rejected(str(exc)) from None


def surfaces(self, grid, resolution, origin, robot):
    kernel = _kernels.get(grid.dtype) if type(grid) is np.ndarray else None
    if kernel is not None:
        try:
            result = _native(kernel, self, grid, resolution, origin, robot)
        except _Rejected as exc:
            _reject(exc)
        else:
            if result is not None:
                return result
    return _python(self, grid, resolution, origin, robot)


surfaces.__wrapped__ = _python
surfaces.__doc__ = _python.__doc__


def _given_up():
    """Why this process stopped using the kernels, None while it has not. The note is on the
    Python method, the one object every import of this package wraps, so no later install()
    starts over. demo_autopilot.py started as a script runs a second one when the first
    arrival imports it by name, and a reloaded or second copy of this package finds it too."""
    return getattr(_python, "tb4_cpp_vis_rejected", None)


def _reject(exc):
    """The kernels are not used again in this process."""
    with _lock:
        first = _given_up() is None
        if first:
            _python.tb4_cpp_vis_rejected = str(exc)
        _kernels.clear()
        _load.cache_clear()  # the loader lets go of its entry points as well
    if first:
        _LOG.warning("TB4_CPP_VIS rejected a kernel result, using Python surfaces: %s", exc)


def _conform(kernels):
    """Refuse a library that differs from this interpreter's Python method on fixed inputs."""
    cells = np.array([0, 0, 0, 64, 0, -1, 0, 65, 0, 0, 100, 0, 0], np.int16)
    grid = cells[(np.arange(14)[:, None] * 5 + np.arange(18) * 3) % len(cells)]
    planner = VisibilityPlanner(max_range=.9)
    for dtype, kernel in kernels.items():
        scene = grid.astype(dtype)
        for origin in ((0., 0., 0.), (-.2, .1, .3)):
            for robot in ((.42, .31), (.05, .65), (.88, .02), (-.3, .2), (.5, 5.)):
                expected = _python(planner, scene, .05, origin, robot)
                try:
                    actual = _native(kernel, planner, scene, .05, origin, robot)
                except _Rejected as exc:
                    raise ValueError(f"self-test: {exc}") from None
                if actual is None or any(
                        a.dtype != e.dtype or a.shape != e.shape or a.tobytes() != e.tobytes()
                        for a, e in zip(actual, expected, strict=True)):
                    raise ValueError("self-test differs from the Python surfaces")


@lru_cache(maxsize=1)
def _load():
    """Kernels by grid dtype, or None after one warning. Nothing is loaded once a result was rejected."""
    if _given_up() is not None:
        return None
    size, offset, pointer = ctypes.c_size_t, ctypes.c_ssize_t, ctypes.c_void_p
    try:
        # The interpreter lock stays held. A pose takes microseconds, the grid cannot
        # change under the kernel and no other thread is handed the lock in between.
        library = ctypes.PyDLL(str(_LIBRARY))
        version = library.tb4_visibility_abi_version
        version.argtypes, version.restype = [], ctypes.c_uint32
        if version() != ABI:
            raise ValueError(f"visibility ABI {version()}, expected {ABI}")
        kernels = {}
        for dtype in (np.int8, np.int16):
            kernel = getattr(library, f"tb4_first_hits_i{8 * np.dtype(dtype).itemsize}_v{ABI}")
            kernel.argtypes = [pointer, offset, offset, size, size, pointer, pointer, size, size,
                               ctypes.c_double, ctypes.c_double, pointer]
            kernel.restype = ctypes.c_uint32
            kernels[np.dtype(dtype)] = kernel
        _conform(kernels)
    except (OSError, AttributeError, ValueError) as exc:
        _LOG.warning("TB4_CPP_VIS unavailable, using Python surfaces: %s", exc)
        return None
    return kernels


def install():
    """Cast VisibilityPlanner.surfaces in the kernel. Without a usable library the class is untouched.
    May be called again: after a rejected result it changes nothing."""
    kernels = _load()
    with _lock:  # _reject() holds it too: its note is seen here, or it clears what this registers
        if kernels is None or _given_up() is not None:
            return False
        _kernels.update(kernels)
        VisibilityPlanner.surfaces = surfaces
    return True


def uninstall():
    """Back to the Python method, also for wrappers that already hold the accelerated one.
    A rejection is not forgotten."""
    _kernels.clear()
    VisibilityPlanner.surfaces = _python


def active():
    return bool(_kernels) and VisibilityPlanner.surfaces is surfaces
