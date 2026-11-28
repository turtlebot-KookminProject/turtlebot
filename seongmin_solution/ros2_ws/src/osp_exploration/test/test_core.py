import math
import cv2
import numpy as np
import yaml
from osp_exploration.core import frontier_goals,cell_to_world,world_to_cell,depth_point,save_grid,transform_point


def test_frontier_never_crosses_wall_or_unknown():
    grid=np.full((90,100),-1,dtype=np.int16);grid[5:85,5:95]=0;grid[5:85,50]=100
    # Reachable left chamber has an unknown top boundary. Right chamber is disconnected.
    grid[5:12,6:49]=-1
    goals=frontier_goals(grid,.1,(0,0,0),(2,4),radius=.28)
    assert goals and all(g['x']<5 for g in goals)
    for p in goals:
        r,c=world_to_cell(p['x'],p['y'],(0,0,0),.1);assert grid[r,c]==0


def test_rotated_map_origin_roundtrip():
    origin=(-3,2,math.pi/3)
    for row,col in [(0,0),(10,30),(59,2)]:assert world_to_cell(*cell_to_world(row,col,origin,.05),origin,.05)==(row,col)


def test_unknown_size_markers_project_using_depth():
    K=np.array([[100.,0,100],[0,100,100],[0,0,1]])
    for pixel_size in [14,30,60]:
        h=pixel_size/2;poly=np.array([[100-h,100-h],[100+h,100-h],[100+h,100+h],[100-h,100+h]])
        d=np.full((200,200),2.,np.float32);d[100,100]=np.nan
        assert np.allclose(depth_point(d,poly,K),[0,0,2])
    d[:]=np.nan;assert depth_point(d,poly,K) is None


def test_original_dictionary_random_ids():
    dictionary=cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_ARUCO_ORIGINAL)
    for mid in [7,311,621,848,1023]:
        draw=cv2.aruco.generateImageMarker if hasattr(cv2.aruco,'generateImageMarker') else cv2.aruco.drawMarker
        im=cv2.copyMakeBorder(draw(dictionary,mid,140),20,20,20,20,cv2.BORDER_CONSTANT,value=255)
        if hasattr(cv2.aruco,'ArucoDetector'):_,ids,_=cv2.aruco.ArucoDetector(dictionary).detectMarkers(im)
        else:_,ids,_=cv2.aruco.detectMarkers(im,dictionary)
        assert ids is not None and int(ids[0,0])==mid


def test_map_export_orientation_and_unknown(tmp_path):
    grid=np.array([[0,100],[-1,50]])
    save_grid(tmp_path,grid,.05,(-2,3,.4))
    assert (tmp_path/'map.pgm').read_bytes().split(b'\n',3)[3]==bytes([205,205,254,0])
    data=yaml.safe_load((tmp_path/'map.yaml').read_text());assert data['origin']==[-2.,3.,.4] and data['image']=='map.pgm'
    # PGM 205 must reload as unknown rather than accidentally becoming free.
    unknown_probability=(255-205)/255
    assert data['free_thresh']<unknown_probability<data['occupied_thresh']


def test_optical_frame_to_map_transform():
    assert np.allclose(transform_point([1,0,0],[3,4,0],[0,0,math.sin(math.pi/4),math.cos(math.pi/4)]),[3,5,0])


def test_fully_mapped_room_still_has_camera_inspection_goals():
    from osp_exploration.core import inspection_goals
    grid=np.zeros((60,60),dtype=np.int16);grid[[0,-1],:]=100;grid[:,[0,-1]]=100
    assert frontier_goals(grid,.1,(0,0,0),(3,3))==[]
    points=inspection_goals(grid,.1,(0,0,0),(3,3))
    assert points and all(.28<p['x']<5.72 and .28<p['y']<5.72 for p in points)


def test_landmark_preserves_near_views_and_accepts_closer_refinement():
    from osp_exploration.core import LandmarkTrack
    track=LandmarkTrack()
    for _ in range(5):assert track.observe([1.75,0.,.4],1.8)
    for _ in range(20):assert not track.observe([1.75,.45,.4],2.8)
    assert np.allclose(track.point,[1.75,0.,.4])
    # Moving closer can refine a noisy distant measurement.
    other=LandmarkTrack();assert other.observe([-.95,2.7,.4],3.)
    for _ in range(3):assert other.observe([-.76,2.8,.4],1.)
    assert len(other)==3 and np.allclose(other.point,[-.76,2.8,.4])
    assert not other.observe([4.,4.,.4],1.)


def test_single_far_landmark_resets_quickly_on_consistent_closer_cluster():
    from osp_exploration.core import LandmarkTrack
    track=LandmarkTrack()
    assert track.observe([6.2,0.7,0.2],5.86,3.0)
    assert not track.observe([15.66,7.72,0.68],2.87,134.5)
    assert track.observe([15.72,7.74,0.70],2.68,135.2)
    assert track.last_reset and track.generation==1 and len(track)==2
    assert np.allclose(track.point,[15.69,7.73,0.69],atol=.05)
