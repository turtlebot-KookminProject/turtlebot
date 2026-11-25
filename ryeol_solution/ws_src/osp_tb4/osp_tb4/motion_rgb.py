"""Opt-in, full-frame single-exposure horizontal blur fallback for 720p BGR8 images."""
import math
from functools import lru_cache

import cv2
import numpy as np

WIDTH, HEIGHT = 1280, 720
LENGTHS = np.arange(1, 32, 2)
X = np.arange(-22, 23, dtype=np.float32)
STEPS = np.clip(0.5 + X[None, :] / LENGTHS[:, None], 0, 1).astype(np.float32)


def _estimate(gray):
    # One independent edge vote per spatial tile. No marker detector, ROI or pose.
    votes = []
    for y in range(16, HEIGHT, 32):
        line = gray[y].astype(np.float32)
        for left in range(32, WIDTH - 114, 96):
            centers = np.arange(left + 12, left + 84)
            delta = line[centers + 16] - line[centers - 16]
            idx = np.argmax(np.abs(delta))
            if abs(delta[idx]) < 32:
                continue
            p = centers[idx]
            a, b = np.median(line[p-29:p-22]), np.median(line[p+23:p+30])
            if abs(b-a) < 32:
                continue
            profile = (line[p-20:p+21] - a) / (b-a)
            crossing = np.flatnonzero((profile[:-1] <= .5) & (profile[1:] > .5))
            if len(crossing) != 1:
                continue
            j = crossing[0]
            center = p - 20 + j + (.5-profile[j])/(profile[j+1]-profile[j])
            observed = (np.interp(center + X, np.arange(len(line)), line) - a) / (b-a)
            errors = np.mean(np.abs(STEPS - observed), axis=1)
            best = np.argmin(errors)
            if errors[best] <= .065:
                votes.append(int(LENGTHS[best]))
    if not votes:
        return 0, 0, 0.
    width = int(LENGTHS[np.argmin(abs(LENGTHS - np.median(votes)))])
    return width, len(votes), float(np.mean(abs(np.asarray(votes)-width) <= 2))


@lru_cache(maxsize=12)
def _inverse(width):
    pad = 32
    size = cv2.getOptimalDFTSize(WIDTH + 2*pad)
    f = np.fft.fftfreq(size)
    h = np.sinc(width*f) / np.sinc(f)
    reg = .0016
    return ((1+reg)*h/(h*h+reg)).astype(np.float32), size, pad


def restore_bgr(bgr, k, *, yaw_rate_z=None, exposure_s=.025):
    """Call once after an empty native RGB-D result. Return (BGR8 or None, receipt).

    Optional yaw_rate_z is acquisition-matched body angular.z in rad/s, positive CCW.
    Use None if unavailable. Exposure must be seconds. The input stays immutable.
    """
    if not isinstance(bgr,np.ndarray) or bgr.dtype!=np.uint8 or bgr.shape!=(HEIGHT,WIDTH,3):
        return None, {'status':'unsupported_image'}
    k=np.asarray(k)
    if k.size!=9 or not np.isfinite(k).all() or k.reshape(3,3)[0,0]<=0:
        return None, {'status':'invalid_calibration'}
    if not math.isfinite(exposure_s) or not 0<exposure_s<=.05:
        return None, {'status':'invalid_exposure'}
    predicted=None
    if yaw_rate_z is not None:
        predicted=abs(yaw_rate_z)*float(k.reshape(3,3)[0,0])*exposure_s
        if not math.isfinite(predicted) or not 4<=predicted<=32:
            return None, {'status':'gyro_gate'}
    gray=cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY)
    width,n,support=_estimate(gray)
    receipt=dict(width_px=width,edges=n,support=support,gyro_width_px=predicted)
    if n<8 or support<.60 or not 5<=width<=31:
        return None, dict(status='image_gate',**receipt)
    if predicted is not None and abs(predicted-width)>4:
        return None, dict(status='gyro_disagreement',**receipt)
    filt,size,pad=_inverse(width)
    rows=cv2.copyMakeBorder(gray,0,0,pad,size-WIDTH-pad,cv2.BORDER_REFLECT_101).astype(np.float32)
    spectrum=cv2.dft(rows,flags=cv2.DFT_ROWS|cv2.DFT_COMPLEX_OUTPUT)
    spectrum*=filt[None,:,None]
    restored=cv2.idft(spectrum,flags=cv2.DFT_ROWS|cv2.DFT_SCALE|cv2.DFT_REAL_OUTPUT)[:,pad:pad+WIDTH]
    delta=np.rint(restored-gray).clip(-255,255).astype(np.int16)
    image=np.clip(bgr.astype(np.int16)+delta[:,:,None],0,255).astype(np.uint8)
    return image, dict(status='retry',**receipt)
