"""Synthetic grayscale input frames for the screenshot; not field data or calibrated tags."""
import struct
import zlib


def chunk(kind, raw):
    return struct.pack(">I", len(raw)) + kind + raw + struct.pack(">I", zlib.crc32(kind + raw))


def png(width, height, sample):
    header = struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)
    scan = b"".join(b"\0" + bytes(sample(x, y) for x in range(width)) for y in range(height))
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(scan)) + chunk(b"IEND", b"")


def sample_tag(mid):
    pattern = {"817": 0x0A843E6, "27": 0x17854E9, "91": 0x117ACE3}[mid]

    def sample(x, y):
        u, v = x - 45, y - 10
        if not (0 <= u < 70 and 0 <= v < 70):
            return 238 if -7 <= u < 77 and -7 <= v < 77 else 46 + x // 5 + y // 4
        i, j = u // 10 - 1, v // 10 - 1
        return 238 if 0 <= i < 5 and 0 <= j < 5 and pattern & (1 << (5 * j + i)) else 14

    return png(160, 90, sample)


def sample_map():
    blocks = [(27, 21, 64, 34), (20, 65, 55, 80), (72, 88, 85, 128),
              (105, 24, 118, 61), (169, 75, 215, 84), (152, 110, 175, 136),
              (202, 96, 215, 146), (30, 126, 59, 144)]

    def sample(x, y):
        margin = min(x - 5, 217 - x, y - 6, 155 - y)
        if margin < 0:
            return 34
        distance = min(max(a - x, x - b, c - y, y - d) for a, c, b, d in blocks)
        return 185 if margin < 2 or -1 <= distance <= 0 else 36 if distance < 0 else 78

    return png(224, 162, sample)


def decorate(doc):
    doc.update(map={"width": 224, "height": 162, "origin": [-5.6, -4.05], "resolution": .05, "version": 1},
               robot=[.45, -.9, -.7], plan=[[.45, -.9], [.8, -1.25], [.82, -2.0], [1.14, -2.35]],
               trail=[[0, 0], [-2.1, .65], [-3.5, 1.6], [-1.2, 1.7], [.8, .45], [2.4, 1.85],
                      [3.5, 2.02], [1.3, .4], [.45, -.9]],
               sensors={s: {"rate": rate, "age_ms": ms} for s, rate, ms in (
                   ("LiDAR", 10, 3), ("RGB", 15, 35), ("Depth", 15, 32), ("Odom", 30, 12))})
    for marker, xy in zip(doc["mission"]["targets"], [(-3.2, 2.25), (3.1, 2.4), (1.9, -2.35)]):
        marker["x"], marker["y"] = xy
    doc["layers"]["scan"] = [[-1.25, -.45 - i * .07] for i in range(30)] + [
        [2.85 + i * .07, -.23] for i in range(30)]
    doc["recent_events"] = [{"event": "target_confirmed", "text": f"모의 표본 · 확정 {mid}", "t": t}
                            for mid, t in ((817, 58), (27, 164), (91, 298))]
