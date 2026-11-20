"""Inspection distance that keeps a raised marker inside the real camera image.

v13 (osp_tb4.core.observation_standoff) frames the marker with a 30 deg upper half-FOV.
The robot's camera_info (640x360, fy 509.28, cy 193.78) gives 20.8 deg up / 18.1 deg down,
so for a marker centre above ~0.6 m v13 picks 1.3 m where the top of the marker is outside
the image (desk-mounted markers: centre 0.64 m needs >= 1.25 m, 0.76 m needs >= 1.58 m).
Wall markers at 0.35-0.5 m are unaffected (the 1.3 m preferred distance dominates).

Detection needs the four black corners >= 3 px inside the image; the white margin needs only
3 of 4 sides, so the top margin may be cut. `margin_px` 6 = 3 px border + 3 px corner error.
"""

import math

CAM_Z = 0.24353          # optical centre above the floor (TurtleBot4 URDF, level camera)
CAM_BACK = 0.0596        # optical centre behind the base centre
GOAL_MARGIN = 0.10       # goal xy tolerance 0.06-0.12 m plus turning drift (as v13)
MAX_STANDOFF = 1.75      # v13 cap; + goal tolerance stays inside the 1.9 m confirmation range


def framing_distance(height, size, k, img_h=None, margin_px=6.0):
    """Smallest base distance with the whole black square in frame (+ goal margin), or None."""
    if k is None or size <= 0 or not math.isfinite(height):
        return None
    fy, cy = float(k[1][1]), float(k[1][2])
    img_h = float(img_h) if img_h else 2.0 * cy
    tan_up = (cy - margin_px) / fy
    tan_down = (img_h - cy - margin_px) / fy
    top = height + 0.55 * size - CAM_Z
    bottom = CAM_Z - (height - 0.55 * size)
    need = max(top / tan_up if top > 0 else 0.0, bottom / tan_down if bottom > 0 else 0.0)
    return need - CAM_BACK + GOAL_MARGIN


def framed_standoff(v13_standoff, height, size, k, img_h=None):
    """(standoff, too_high): v13's distance raised to the real-camera framing distance, capped."""
    need = framing_distance(height, size, k, img_h)
    if need is None:
        return v13_standoff, False
    return min(max(v13_standoff, need), MAX_STANDOFF), need > MAX_STANDOFF

def decode_band(height, size_min, size_max, cosine=1., fx=None, fy=None,
                cy=None, image_height=None):
    """Optical distances: largest square must fit; smallest edge must span 22px."""
    if not (0 < size_min <= size_max and math.isfinite(size_max)):
        raise ValueError('marker sizes must be finite, positive and ordered')
    if fx is None or fy is None or cy is None or image_height is None:
        return math.inf, 0.  # no readable band before camera_info
    near = max(.35, (height + .5*size_max - CAM_Z)*fy/cy,
               (CAM_Z - height + .5*size_max)*fy/(image_height-cy))
    return near, fx*size_min*max(0., min(1., cosine))/22.

