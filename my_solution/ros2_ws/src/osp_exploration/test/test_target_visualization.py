from builtin_interfaces.msg import Time
from visualization_msgs.msg import Marker
from osp_exploration.target_visualization import target_annotations


def test_seen_target_visible_before_confirmation_with_map_coordinates():
    a=target_annotations({748:{'x':-5.9,'y':10.5,'z':.4,'confirmed':False}},set(),Time())
    assert a.markers[0].action==Marker.DELETEALL
    nodes=a.markers[1:];assert len(nodes)==3
    assert all(m.header.frame_id=='map' and m.pose.position.x==-5.9 and m.pose.position.y==10.5 for m in nodes)
    text=next(m for m in nodes if m.type==Marker.TEXT_VIEW_FACING)
    assert 'ID 748' in text.text and 'SEEN' in text.text and 'x=-5.90' in text.text
    assert text.scale.z>=.35 and text.color.r==1.


def test_confirmed_and_captured_have_distinct_states_and_stable_ids():
    m={621:{'x':1.,'y':2.,'z':.4,'confirmed':True}}
    before=target_annotations(m,set(),Time()).markers[1:]
    after=target_annotations(m,{621},Time()).markers[1:]
    assert [(v.ns,v.id) for v in before]==[(v.ns,v.id) for v in after]
    assert 'CONFIRMED' in before[1].text and 'CAPTURED' in after[1].text
    assert before[0].color.b>before[0].color.r and after[0].color.g>after[0].color.b
    assert all(v.lifetime.sec==0 for v in after)


def test_invalid_coordinates_are_not_rendered():
    a=target_annotations({1:{'x':float('nan'),'y':0.,'z':.4}},set(),Time())
    assert len(a.markers)==1


def test_mission_publishes_unconfirmed_location_to_late_rviz_subscriber(tmp_path,monkeypatch):
    import json,time,rclpy
    from rclpy.qos import QoSProfile,DurabilityPolicy
    from std_msgs.msg import String
    from visualization_msgs.msg import MarkerArray
    from osp_exploration.mission import Mission
    monkeypatch.setenv('ROS_DOMAIN_ID','69');rclpy.init(args=['--ros-args','-p',f'output_dir:={tmp_path}'])
    mission=Mission();observer=rclpy.create_node('late_rviz_test');received=[]
    try:
        mission.state='RUNNING';mission.started=time.monotonic()
        mission.on_markers(String(data=json.dumps({'run_id':mission.run_id,'frame_id':'map','markers':[
            {'id':0,'x':1.,'y':2.,'z':.4,'observations':1,'confirmed':False}]})))
        assert not mission.seen_markers
        mission.on_markers(String(data=json.dumps({'run_id':mission.run_id,'frame_id':'map','markers':[
            {'id':748,'x':-5.9,'y':10.5,'z':.4,'observations':3,'confirmed':False}]})))
        assert 748 in mission.seen_markers and not mission.markers
        observer.create_subscription(MarkerArray,'target_markers',received.append,QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL))
        end=time.monotonic()+3
        while not received and time.monotonic()<end:rclpy.spin_once(observer,timeout_sec=.05)
        assert received and any('ID 748' in m.text and 'SEEN' in m.text for m in received[-1].markers)
        stale=dict(mission.seen_markers[748],observations=3,last_seen=mission.get_clock().now().nanoseconds/1e9-10.)
        mission.seen_markers[748]=stale
        mission.on_markers(String(data=json.dumps({'run_id':mission.run_id,'frame_id':'map','markers':[stale]})))
        assert 748 not in mission.seen_markers
        stale['confirmed']=True
        mission.on_markers(String(data=json.dumps({'run_id':mission.run_id,'frame_id':'map','markers':[stale]})))
        assert 748 in mission.seen_markers
    finally:
        mission.state='FINISHED';mission.destroy_node();observer.destroy_node();rclpy.shutdown()
