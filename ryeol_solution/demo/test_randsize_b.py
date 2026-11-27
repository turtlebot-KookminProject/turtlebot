import unittest
import cv2
import numpy as np
from sil.render import Scene
from osp_tb4.core import phone_view, phone_bezel, quiet_zone_sides
from camera_framing import decode_band

class RandomSize(unittest.TestCase):
    def test_screen(self):
        for z in (1.,2.):
            for margin in (.05,.15):
                for size in (.05,.065):
                    world=dict(geometry=[dict(name='wall',center=[z+.1,0,.5],size=[.1,4,2])], targets=[dict(id=7,position=[z,0,.5],normal_yaw=np.pi,size=size,style='phone',screen_margin=margin)])
                    T=np.array([[0,0,1,0],[-1,0,0,0],[0,-1,0,.5],[0,0,0,1.]])
                    scene=Scene(world,'1280x720'); im,dp=scene.render(T); gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
                    cs,ids,_=cv2.aruco.detectMarkers(gray,cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_ARUCO_ORIGINAL)); self.assertIn(7,ids.ravel()); self.assertEqual(dp[388,640],int(z*1000)-2)
                    if z==1 and margin==.05: self.assertTrue(phone_bezel(cs[0],gray) or quiet_zone_sides(cs[0],gray)>=3)
    def test_viewpoints(self):
        h=[]; p=[0,0,.5]; self.assertFalse(any(phone_view(h,i,p,[1,0]) for i in range(7)))
        self.assertFalse(phone_view(h,6,p,[0,1])); self.assertTrue(phone_view(h,7,p,[0,1])); self.assertFalse(phone_view(h,8,[4,4,.5],[0,1]))
    def test_band(self):
        a=decode_band(.7,.05,.25,.5,1000,1000,380,720); b=decode_band(.7,.1,.15,1,1000,1000,380,720)
        self.assertGreater(a[0],b[0]); self.assertAlmostEqual(a[1]*4,b[1]); self.assertLess(a[1],a[0])
if __name__=='__main__': unittest.main()
