"""One bounded metadata record and optional image payload on a binary stream."""
import json
import struct

PREFIX = struct.Struct('!II')
MAX_META = 96 * 1024
MAX_IMAGE = 4096 * 2160 * 2


def packet(meta, image=b''):
    data = json.dumps(meta, separators=(',', ':'), allow_nan=False).encode()
    if not 0 < len(data) <= MAX_META or len(image) > MAX_IMAGE:
        raise ValueError('oversize packet')
    return PREFIX.pack(len(data), len(image)) + data + image


def receive(stream):
    def exact(size):
        data = stream.read(size)
        if len(data) != size:
            raise EOFError('incomplete packet')
        return data
    meta_len, image_len = PREFIX.unpack(exact(PREFIX.size))
    if not 0 < meta_len <= MAX_META or image_len > MAX_IMAGE:
        raise ValueError('invalid packet length')
    return json.loads(exact(meta_len)), exact(image_len)
