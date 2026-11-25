#!/usr/bin/env python3
"""Render recorded 16UC1 compressedDepth PNG frames on the bag's time axis."""
import argparse
import subprocess
from pathlib import Path

import cv2
import numpy as np
from rclpy.serialization import deserialize_message
from rosbag2_py import ConverterOptions, SequentialReader, StorageOptions
from sensor_msgs.msg import CompressedImage

TOPIC = '/oakd/stereo/image_raw/compressedDepth'
FPS = 10


def frames(bag):
    reader = SequentialReader()
    reader.open(StorageOptions(uri=str(bag), storage_id='mcap'), ConverterOptions('cdr', 'cdr'))
    while reader.has_next():
        topic, payload, timestamp = reader.read_next()
        if topic != TOPIC:
            continue
        message = deserialize_message(payload, CompressedImage)
        data = memoryview(message.data)
        if not message.format.lower().startswith('16uc1; compresseddepth') or data[12:20] != b'\x89PNG\r\n\x1a\n':
            raise ValueError(f'Unsupported depth format: {message.format}')
        depth = cv2.imdecode(np.frombuffer(data[12:], np.uint8), cv2.IMREAD_UNCHANGED)
        if depth is None or depth.dtype != np.uint16 or depth.ndim != 2:
            raise ValueError('Invalid 16-bit depth PNG')
        distance = np.clip((depth.astype(np.float32) - 250) * (255 / 4750), 0, 255).astype(np.uint8)
        color = cv2.applyColorMap(distance, cv2.COLORMAP_TURBO)
        color[depth == 0] = 0
        yield timestamp, color


def render(bag, output):
    cv2.setNumThreads(1)
    samples = frames(bag)
    first = next(samples, None)
    if first is None:
        raise ValueError('Bag contains no compressed depth frames')
    start, image = first
    height, width = image.shape[:2]
    previous = image.tobytes()
    period_ns = 1_000_000_000 // FPS
    index = 0
    with subprocess.Popen([
        'gst-launch-1.0', '-q', 'fdsrc', 'fd=0', '!', 'rawvideoparse',
        'format=bgr', f'width={width}', f'height={height}', f'framerate={FPS}/1',
        '!', 'videoconvert', '!', 'vp8enc', 'deadline=1', 'cpu-used=8', 'threads=2',
        '!', 'webmmux', '!', 'filesink', f'location={output}',
    ], stdin=subprocess.PIPE) as encoder:
        for timestamp, image in samples:
            if image.shape[:2] != (height, width):
                raise ValueError('Depth resolution changed during the recording')
            while start + index * period_ns < timestamp:
                encoder.stdin.write(previous)
                index += 1
            previous = image.tobytes()
        encoder.stdin.write(previous)
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError('GStreamer could not encode the depth video')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bag', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    render(args.bag, args.output)
