import unittest
import numpy as np
from camera_framing import CAM_BACK, decode_band
from local_views import face_viewpoints

class FaceTest(unittest.TestCase):
    def test_phone(self):
        band=lambda c: decode_band(.64,.05,.065,c,509.276,509.276,193.784,360)
        poses=list(face_viewpoints((0.,0.),(1.,0.),(2.,0.),band,lambda x,f:True))
        self.assertEqual([p[2] for p in poses],[0]); d=np.linalg.norm(poses[0][0])+CAM_BACK
        self.assertLess(band(1)[0],d); self.assertLess(d,band(1)[1])
    def test_occlusion(self):
        poses=list(face_viewpoints((0.,0.),(1.,0.),(2.,0.),lambda c:decode_band(.64,.15,.25,c,509.276,509.276,193.784,360),lambda x,f:abs(x[1])>.1))
        self.assertEqual([p[2] for p in poses],[-25,25,-45,45])
if __name__=='__main__': unittest.main()
