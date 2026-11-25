import ctypes as C
from pathlib import Path

class Nano:
    def __init__(self):
        self.dll = C.CDLL(str(Path(__file__).with_name("libnano.dylib")))
        self.detect = self.dll.detect_gray
        self.detect.argtypes = [C.c_char_p, C.c_int, C.c_int, C.POINTER(C.c_int),
                                C.POINTER(C.c_float), C.c_int]
        self.detect.restype = C.c_int

    def markers(self, pixels, width, height):
        if not 0 < width <= 4096 or not 0 < height <= 2160 or len(pixels) != width * height:
            raise ValueError("invalid grayscale frame")
        ids = (C.c_int * 256)()
        corners = (C.c_float * (256 * 8))()
        count = self.detect(pixels, width, height, ids, corners, 256)
        if count < 0:
            raise ValueError("Nano failed to decode frame")
        return [[ids[i], list(corners[8*i:8*i+8])] for i in range(count)]
