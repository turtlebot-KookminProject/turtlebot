"""Use Mac Nano corners in the field detector's existing acquisition-stamped RGB-D pipeline."""
from threading import Condition, Thread
from pathlib import Path
import os
import tempfile
import time

import cv2
import numpy as np
import rclpy
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
from osp_tb4.aruco_depth import ArucoDepth
from wire import packet, receive

DIRECTORY = Path('/media/psf/woo_aruco_frames')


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
    def __init__(self, node, fallback):
        self.node = node
        self.fallback = fallback
        self.retry_at = 0.
        self.failures = 0
        self.header = None
        self.attempt = 0

    def begin(self, header):
        self.header, self.attempt = header, 0

    def detectMarkers(self, gray):
        metrics = self.node.metrics
        lock = getattr(self.node, '_metrics_lock', None)
        self.attempt += 1
        started = time.monotonic()
        if started >= self.retry_at:
            key = list(capture_key(self.header))
            variant = 'original' if self.attempt == 1 else 'restored'
            shape = list(gray.shape)
            try:
                reply = exchange(dict(key=key, variant=variant, shape=shape), gray, started + .25)
                if (reply['key'] != key or reply['variant'] != variant or reply['shape'] != shape
                        or len(reply['markers']) > 256):
                    raise ValueError('mismatched frame')
                corners, ids = [], []
                for mid, points in reply['markers']:
                    quad = np.asarray(points, np.float32).reshape(1,4,2)
                    if (type(mid) is not int or not 0 <= mid < 1024 or not np.isfinite(quad).all()
                            or np.any(quad < 0) or np.any(quad >= np.array(shape[::-1]))):
                        raise ValueError('invalid Nano result')
                    corners.append(quad)
                    ids.append(mid)
                elapsed = (time.monotonic()-started)*1000.
                self.failures = 0
                if lock is not None:
                    with lock:
                        metrics['nano_requests_ok'] += 1
                        metrics['nano_roundtrip_ms_last'] = round(elapsed,2)
                        metrics['nano_roundtrip_ms_max'] = max(metrics['nano_roundtrip_ms_max'], round(elapsed,2))
                        metrics['nano_host_ms_last'] = round(float(reply['ms']),2)
                else:
                    metrics['nano_requests_ok'] += 1
                    metrics['nano_roundtrip_ms_last'] = round(elapsed,2)
                    metrics['nano_roundtrip_ms_max'] = max(metrics['nano_roundtrip_ms_max'], round(elapsed,2))
                    metrics['nano_host_ms_last'] = round(float(reply['ms']),2)
                return corners, np.array(ids,np.int32).reshape(-1,1) if ids else None, []
            except (OSError, EOFError, ValueError, TypeError, KeyError) as exc:
                self.failures = min(self.failures+1, 5)
                if isinstance(exc, FileNotFoundError) and not DIRECTORY.is_dir():
                    delay = 60.0
                elif isinstance(exc, TimeoutError) and self.failures == 1:
                    delay = 0.0
                else:
                    delay = .08 * 2**(self.failures-1)
                self.retry_at = time.monotonic() + delay
                if lock is not None:
                    with lock:
                        metrics['nano_request_errors'] += 1
                        metrics['nano_last_error'] = type(exc).__name__
                else:
                    metrics['nano_request_errors'] += 1
                    metrics['nano_last_error'] = type(exc).__name__
        if lock is not None:
            with lock:
                metrics['opencv_fallback_calls'] += 1
        else:
            metrics['opencv_fallback_calls'] += 1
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
        self.detector = MacNano(self, self.detector)
        with self._metrics_lock:
            self.metrics.update(detector='mac_aruco_nano', dictionary='DICT_ARUCO_ORIGINAL',
                                nano_requests_ok=0, nano_request_errors=0, opencv_fallback_calls=0,
                                nano_roundtrip_ms_max=0., nano_roundtrip_ms_last=0., nano_host_ms_last=0.,
                                nano_last_error=None, superseded_pairs=0, pairs_processed=0,
                                stale_pairs=0, pair_errors=0)
        self.pending_pair = None
        self.condition = Condition()
        self.closing = False
        self.worker = Thread(target=self._run_detector, name='mac-aruco-pair')
        self.worker.start()

    def process_pair(self, rgb, dep):
        if os.environ.get("TB4_WIRED") == "1":
            stamp = rgb[0].stamp.sec + rgb[0].stamp.nanosec * 1e-9
            age = self.get_clock().now().nanoseconds * 1e-9 - stamp
            if age > 0.5:
                self._metric_inc('stale_pairs')
                return
        with self.condition:
            if self.pending_pair is not None:
                self._metric_inc('superseded_pairs')
            self.pending_pair = (rgb, dep)
            self.condition.notify()

    def _run_detector(self):
        while True:
            with self.condition:
                self.condition.wait_for(lambda: self.closing or self.pending_pair is not None)
                if self.closing:
                    return
                rgb, dep = self.pending_pair
                self.pending_pair = None
            self.detector.begin(rgb[0])
            try:
                super().process_pair(rgb, dep)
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
