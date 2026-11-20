import unittest
import cv2
import numpy as np
from sil.render import Scene

class CameraTest(unittest.TestCase):
    def test_resolutions(self):
        world=dict(geometry=[dict(name='wall',center=[2.1,0,.5],size=[.1,4,2])],targets=[dict(id=7,position=[2.,0,.5],normal_yaw=np.pi,size=.19)])
        T=np.array([[0,0,1,0],[-1,0,0,0],[0,-1,0,.5],[0,0,0,1.]])
        for scene,scale in [(Scene(world),1),(Scene(world,'1280x720'),2),(Scene(world,'1920x1080'),3)]:
            scene.min_edge_px=22
            rgb,dep=scene.render(T)
            self.assertEqual(rgb.shape,(360*scale,640*scale,3));self.assertEqual(dep.shape,rgb.shape[:2])
            np.testing.assert_allclose(scene.k[:2],np.array([[509.276,0,319.799],[0,509.276,193.784]])*scale)
            corners,ids,_=cv2.aruco.detectMarkers(rgb,cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_ARUCO_ORIGINAL))
            self.assertEqual(ids.ravel().tolist(),[7]);x,y=corners[0][0].mean(0).round().astype(int)
            self.assertEqual(dep[y,x],1998)
            if scale == 3:
                for res in ('1280x720','640x360'):
                    im,d=Scene(world,'1920x1080',depth_res=res).render(T)
                    w,h=map(int,res.split('x'))
                    self.assertEqual(d.shape,(h,w))
                    self.assertEqual(im.shape,rgb.shape)
                    self.assertEqual(d[round(y*h/1080),round(x*w/1920)],1998)
                    from osp_tb4.core import depth_grid, project_depth, marker_geometry
                    s,dk=depth_grid(im.shape,d.shape,scene.k)
                    a=project_depth(corners[0]*s,d*.001,dk)
                    b=project_depth(corners[0],dep*.001,scene.k)
                    np.testing.assert_allclose(a,b,atol=1e-5)
                    self.assertAlmostEqual(marker_geometry(corners[0],d*.001,dk,s)['size_m'],.19,delta=.015)

if __name__=='__main__':unittest.main()
