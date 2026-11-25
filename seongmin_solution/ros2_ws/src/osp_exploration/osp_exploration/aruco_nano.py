"""Adapter for the optional native ArUco Nano experiment."""
import ctypes
import os
from pathlib import Path

import numpy as np


class ArucoNanoDetector:
    def __init__(self):
        data_home = Path(os.environ.get('XDG_DATA_HOME') or Path.home() / '.local/share')
        library = data_home / 'seongmin/aruco_nano/libseongmin_aruco_nano.so'
        try:
            self._library = ctypes.CDLL(str(library))
            self._detect = self._library.seongmin_aruco_nano_detect
        except (OSError, AttributeError) as exc:
            raise RuntimeError(f'Cannot load ArUco Nano ({exc}). Run bash scripts/build_aruco_nano.sh.') from exc
        self._detect.argtypes = (
            np.ctypeslib.ndpointer(dtype=np.uint8, ndim=2, flags='C_CONTIGUOUS'),
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags='C_CONTIGUOUS'),
            np.ctypeslib.ndpointer(dtype=np.float32, ndim=3, flags='C_CONTIGUOUS'),
        )
        self._detect.restype = ctypes.c_int

    def detectMarkers(self, gray):
        gray = np.ascontiguousarray(gray, dtype=np.uint8)
        height, width = gray.shape
        capacity = 32
        while True:
            ids = np.empty(capacity, dtype=np.int32)
            corners = np.empty((capacity, 4, 2), dtype=np.float32)
            count = self._detect(gray, width, height, capacity, ids, corners)
            if count < 0:
                raise RuntimeError('Native ArUco Nano detection failed.')
            if count <= capacity:
                return tuple(corners[:count, None]), ids[:count, None] if count else None, ()
            capacity = count
