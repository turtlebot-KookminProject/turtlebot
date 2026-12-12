"""Use Mac Nano (or local in-process Nano) corners in the field detector's RGB-D pipeline."""
from threading import Condition, Thread
from pathlib import Path
import json
import os
import tempfile
import time

import cv2
import numpy as np
import rclpy
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
from osp_tb4.aruco_depth import ArucoDepth
from wire import packet, receive

try:
    from eagle_eye_nano import (
        DEFAULT_BUDGET_MS,
        DEFAULT_MAX_AUX_EDGE_PX,
        augment_eagle_eye,
    )
except ImportError:
    from .eagle_eye_nano import (
        DEFAULT_BUDGET_MS,
        DEFAULT_MAX_AUX_EDGE_PX,
        augment_eagle_eye,
    )

DIRECTORY = Path('/media/psf/woo_aruco_frames')


def _eagle_eye_flag_from_env() -> bool:
    """Check explicit opt-in via TB4_EAGLE_EYE_NANO=1 or TB4_AUTOPILOT_PARAMS['eagle_eye']."""
    env = os.environ.get('TB4_EAGLE_EYE_NANO', '').strip().lower()
    if env in ('1', 'true', 'yes', 'on'):
        return True
    if env in ('0', 'false', 'no', 'off'):
        return False
    raw = os.environ.get('TB4_AUTOPILOT_PARAMS', '').strip()
    if raw:
        try:
            params = json.loads(raw)
            if isinstance(params, dict) and params.get('eagle_eye') is True:
                return True
        except Exception:
            pass
    return False


def _try_load_local_nano():
    """Load the in-process Nano library when available on this host, else None."""
    try:
        try:
            from backend import Nano
        except ImportError:
            from .backend import Nano
        return Nano()
    except Exception:
        return None


def _decode_markers(raw_markers, shape):
    """Validate Nano `[id, corners]` results and convert quads to OpenCV shape."""
    if len(raw_markers) > 256:
        raise ValueError('mismatched frame')
    bounds = np.array(shape[::-1])
    corners, ids = [], []
    for mid, points in raw_markers:
        quad = np.asarray(points, np.float32).reshape(1, 4, 2)
        if (type(mid) is not int or not 0 <= mid < 1024 or not np.isfinite(quad).all()
                or np.any(quad < 0) or np.any(quad >= bounds)):
            raise ValueError('invalid Nano result')
        corners.append(quad)
        ids.append(mid)
    return corners, np.array(ids, np.int32).reshape(-1, 1) if ids else None, []


def capture_key(header):
    return (header.stamp.sec, header.stamp.nanosec, header.frame_id)


def exchange(meta, gray, deadline):
    descriptor, filename = tempfile.mkstemp(prefix='frame-', suffix='.tmp', dir=DIRECTORY)
    path = Path(filename)
    request, reply = path.with_suffix('.req'), path.with_suffix('.reply')
    try:
        with os.fdopen(descriptor, 'wb') as file:
            file.write(packet(meta, gray.tobytes()))
        path.replace(request)
        while time.monotonic() < deadline:
            try:
                with reply.open('rb') as file:
                    response, image = receive(file)
                if image or time.monotonic() >= deadline:
                    raise TimeoutError('invalid or late reply')
                return response
            except (FileNotFoundError, EOFError):
                time.sleep(.002)
        raise TimeoutError('Mac marker detection timed out')
    finally:
        for temporary in (path, request, reply):
            temporary.unlink(missing_ok=True)


class MacNano:
    def __init__(
        self,
        node,
        fallback,
        local_nano=None,
        *,
        eagle_eye=False,
        eagle_eye_alternate=False,
        eagle_eye_max_aux_edge_px=DEFAULT_MAX_AUX_EDGE_PX,
        eagle_eye_budget_ms=DEFAULT_BUDGET_MS,
    ):
        self.node = node
        self.fallback = fallback
        self.local_nano = local_nano
        self.eagle_eye = bool(eagle_eye)
        self.eagle_eye_alternate = bool(eagle_eye_alternate)
        self.eagle_eye_max_aux_edge_px = float(eagle_eye_max_aux_edge_px)
        self.eagle_eye_budget_ms = float(eagle_eye_budget_ms)
        self._ee_frame_idx = 0
        self.retry_at = 0.
        self.failures = 0
        self.header = None
        self.attempt = 0

    def begin(self, header):
        self.header, self.attempt = header, 0

    def _update_metrics(self, apply):
        metrics = self.node.metrics
        lock = getattr(self.node, '_metrics_lock', None)
        if lock is not None:
            with lock:
                apply(metrics)
        else:
            apply(metrics)

    def _record_success(self, elapsed_ms, host_ms, ee_info=None):
        roundtrip = round(elapsed_ms, 2)
        host = round(float(host_ms), 2)

        def apply(metrics):
            ok_count = metrics.get('nano_requests_ok', 0) + 1
            rt_sum = metrics.get('nano_roundtrip_ms_sum', 0.) + float(elapsed_ms)
            metrics['nano_requests_ok'] = ok_count
            metrics['nano_roundtrip_ms_last'] = roundtrip
            metrics['nano_roundtrip_ms_max'] = max(metrics.get('nano_roundtrip_ms_max', 0.), roundtrip)
            metrics['nano_roundtrip_ms_sum'] = round(rt_sum, 2)
            metrics['nano_roundtrip_ms_mean'] = round(rt_sum / ok_count, 2)
            metrics['nano_host_ms_last'] = host
            if ee_info is not None:
                if ee_info.get('skipped_budget'):
                    metrics['eagle_eye_skipped_budget'] = metrics.get('eagle_eye_skipped_budget', 0) + 1
                if ee_info.get('ran'):
                    calls = metrics.get('eagle_eye_calls', 0) + 1
                    aux_ms = float(ee_info.get('aux_ms', 0.))
                    ee_sum = metrics.get('eagle_eye_ms_sum', 0.) + aux_ms
                    metrics['eagle_eye_calls'] = calls
                    metrics['eagle_eye_aux_raw'] = metrics.get('eagle_eye_aux_raw', 0) + int(ee_info.get('aux_raw', 0))
                    metrics['eagle_eye_ms_last'] = round(aux_ms, 2)
                    metrics['eagle_eye_ms_max'] = max(metrics.get('eagle_eye_ms_max', 0.), round(aux_ms, 2))
                    metrics['eagle_eye_ms_sum'] = round(ee_sum, 2)
                    metrics['eagle_eye_ms_mean'] = round(ee_sum / calls, 2)

        self._update_metrics(apply)

    def _record_error(self, exc):
        def apply(metrics):
            metrics['nano_request_errors'] = metrics.get('nano_request_errors', 0) + 1
            metrics['nano_last_error'] = type(exc).__name__
            metrics['nano_last_error_detail'] = str(exc)

        self._update_metrics(apply)

    def _detect_local(self, gray, started):
        if not isinstance(gray, np.ndarray) or gray.ndim != 2 or gray.dtype != np.uint8:
            raise ValueError('expected 2D uint8 grayscale frame')
        h, w = gray.shape
        pixels = gray.tobytes()
        host_started = time.monotonic()
        raw_markers = self.local_nano.markers(pixels, w, h)
        pass1_ms = (time.monotonic() - host_started) * 1000.
        ee_info = None
        if self.eagle_eye and self.attempt == 1:
            raw_markers, ee_info = augment_eagle_eye(
                self.local_nano.markers,
                gray,
                raw_markers,
                frame_idx=self._ee_frame_idx,
                pass1_ms=pass1_ms,
                alternate=self.eagle_eye_alternate,
                max_aux_edge_px=self.eagle_eye_max_aux_edge_px,
                budget_ms=self.eagle_eye_budget_ms,
            )
            self._ee_frame_idx += 1
        host_ms = (time.monotonic() - host_started) * 1000.
        result = _decode_markers(raw_markers, gray.shape)
        self._record_success((time.monotonic() - started) * 1000., host_ms, ee_info=ee_info)
        return result

    def _detect_remote(self, gray, started):
        key = list(capture_key(self.header))
        variant = 'original' if self.attempt == 1 else 'restored'
        shape = list(gray.shape)
        reply = exchange(dict(key=key, variant=variant, shape=shape), gray, started + .25)
        if reply['key'] != key or reply['variant'] != variant or reply['shape'] != shape:
            raise ValueError('mismatched frame')
        result = _decode_markers(reply['markers'], gray.shape)
        self.failures = 0
        self._record_success((time.monotonic() - started) * 1000., reply['ms'])
        return result

    def detectMarkers(self, gray):
        self.attempt += 1
        started = time.monotonic()
        if self.local_nano is not None:
            try:
                return self._detect_local(gray, started)
            except Exception as exc:
                self._record_error(exc)
        elif started >= self.retry_at:
            try:
                return self._detect_remote(gray, started)
            except (OSError, EOFError, ValueError, TypeError, KeyError) as exc:
                self.failures = min(self.failures + 1, 5)
                if isinstance(exc, FileNotFoundError) and not DIRECTORY.is_dir():
                    delay = 60.0
                elif isinstance(exc, TimeoutError) and self.failures == 1:
                    delay = 0.0
                else:
                    delay = .08 * 2**(self.failures - 1)
                self.retry_at = time.monotonic() + delay
                self._record_error(exc)
        self._update_metrics(lambda m: m.__setitem__('opencv_fallback_calls', m.get('opencv_fallback_calls', 0) + 1))
        if self.fallback is not None:
            return self.fallback.detectMarkers(gray)
        return cv2.aruco.detectMarkers(gray, self.node.dictionary, parameters=self.node.params)


class MacArucoDepth(ArucoDepth):
    def create_subscription(self, msg_type, topic, callback, qos_profile, **kwargs):
        if os.environ.get("TB4_WIRED") == "1" and topic in (
                "/oakd/stereo/image_raw", "/oakd/rgb/camera_info",
                "/oakd/rgb/preview/image_raw", "/oakd/rgb/preview/image_raw/compressed"):
            qos_profile = QoSProfile(depth=5, reliability=ReliabilityPolicy.RELIABLE,
                                     durability=DurabilityPolicy.VOLATILE)
        return super().create_subscription(msg_type, topic, callback, qos_profile, **kwargs)

    def __init__(self):
        super().__init__()
        eagle_eye = _eagle_eye_flag_from_env()
        eagle_eye_alternate = os.environ.get('TB4_EAGLE_EYE_ALTERNATE', '0').strip().lower() in ('1', 'true', 'yes', 'on')
        eagle_eye_max_edge = float(os.environ.get('TB4_EAGLE_EYE_MAX_EDGE_PX', str(DEFAULT_MAX_AUX_EDGE_PX)))
        eagle_eye_budget_ms = float(os.environ.get('TB4_EAGLE_EYE_BUDGET_MS', str(DEFAULT_BUDGET_MS)))
        if callable(getattr(self, 'declare_parameter', None)):
            try:
                eagle_eye = bool(self.declare_parameter('eagle_eye', eagle_eye).value)
                eagle_eye_alternate = bool(self.declare_parameter('eagle_eye_alternate', eagle_eye_alternate).value)
                eagle_eye_max_edge = float(self.declare_parameter('eagle_eye_max_aux_edge_px', eagle_eye_max_edge).value)
                eagle_eye_budget_ms = float(self.declare_parameter('eagle_eye_budget_ms', eagle_eye_budget_ms).value)
            except Exception:
                pass
        local_nano = None if DIRECTORY.is_dir() else _try_load_local_nano()
        self.detector = MacNano(
            self,
            self.detector,
            local_nano=local_nano,
            eagle_eye=eagle_eye,
            eagle_eye_alternate=eagle_eye_alternate,
            eagle_eye_max_aux_edge_px=eagle_eye_max_edge,
            eagle_eye_budget_ms=eagle_eye_budget_ms,
        )
        detector_name = 'local_aruco_nano' if local_nano is not None else 'mac_aruco_nano'
        with self._metrics_lock:
            self.metrics.update(detector=detector_name, dictionary='DICT_ARUCO_ORIGINAL',
                                eagle_eye_enabled=bool(eagle_eye and local_nano is not None),
                                eagle_eye_calls=0, eagle_eye_aux_raw=0, eagle_eye_skipped_budget=0,
                                eagle_eye_ms_last=0., eagle_eye_ms_max=0., eagle_eye_ms_sum=0., eagle_eye_ms_mean=0.,
                                nano_requests_ok=0, nano_request_errors=0, opencv_fallback_calls=0,
                                nano_roundtrip_ms_max=0., nano_roundtrip_ms_last=0.,
                                nano_roundtrip_ms_sum=0., nano_roundtrip_ms_mean=0., nano_host_ms_last=0.,
                                nano_last_error=None, nano_last_error_detail=None,
                                superseded_pairs=0, pairs_processed=0, stale_pairs=0, pair_errors=0)
        self.pending_pair = None
        self.condition = Condition()
        self.closing = False
        self.worker = Thread(target=self._run_detector, name='mac-aruco-pair')
        self.worker.start()

    def process_pair(self, rgb, dep):
        clock_fn = getattr(self, '_clock_now_seconds', None)
        arrival_now_s = clock_fn() if callable(clock_fn) else None
        if os.environ.get("TB4_WIRED") == "1":
            stamp = rgb[0].stamp.sec + rgb[0].stamp.nanosec * 1e-9
            now_s = arrival_now_s if arrival_now_s is not None else self.get_clock().now().nanoseconds * 1e-9
            if now_s - stamp > 0.5:
                self._metric_inc('stale_pairs')
                return
        with self.condition:
            if self.pending_pair is not None:
                self._metric_inc('superseded_pairs')
            self.pending_pair = (rgb, dep, arrival_now_s)
            self.condition.notify()

    def _run_detector(self):
        while True:
            with self.condition:
                self.condition.wait_for(lambda: self.closing or self.pending_pair is not None)
                if self.closing:
                    return
                rgb, dep, arrival_now_s = self.pending_pair
                self.pending_pair = None
            self.detector.begin(rgb[0])
            try:
                super().process_pair(rgb, dep, arrival_now_s=arrival_now_s)
                self._metric_inc('pairs_processed')
            except Exception as exc:
                self._metric_inc('pair_errors')
                self.get_logger().error(f'RGB-D processing failed: {exc}')

    def destroy_node(self):
        with self.condition:
            self.closing = True
            self.condition.notify()
        self.worker.join()
        self.save_metrics()
        return super().destroy_node()


if __name__ == '__main__':
    from rclpy.executors import ExternalShutdownException

    rclpy.init()
    node = MacArucoDepth()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.save_metrics()
        node.destroy_node()
        rclpy.try_shutdown()
