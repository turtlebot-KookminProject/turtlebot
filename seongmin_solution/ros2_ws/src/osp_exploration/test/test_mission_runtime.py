"""Real ROS services/pubsub: start gating, deadline, completion, persisted results."""
import json,time
from pathlib import Path
import pytest
import rclpy
from rclpy.node import Node
from rclpy.executors import SingleThreadedExecutor
from rclpy.qos import QoSProfile,DurabilityPolicy
from std_srvs.srv import Trigger
from std_msgs.msg import String
from nav_msgs.msg import OccupancyGrid
from geometry_msgs.msg import Twist,TransformStamped
from tf2_ros import StaticTransformBroadcaster
from osp_exploration.mission import Mission
from osp_exploration.velocity_gate import VelocityGate


@pytest.mark.parametrize('finish_mode',['timeout','all_targets_found','auto_start'])
def test_start_stop_and_results(tmp_path,monkeypatch,finish_mode):
    monkeypatch.setenv('ROS_DOMAIN_ID','67')
    rclpy.init(args=['--ros-args','-p','duration:=1.5','-p',f'output_dir:={tmp_path}',
                      '-p',f'auto_start:={str(finish_mode=="auto_start").lower()}'])
    mission=Mission();gate=VelocityGate();driver=Node('test_driver');executor=SingleThreadedExecutor()
    for node in [mission,gate,driver]:executor.add_node(node)
    qos=QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL)
    map_pub=driver.create_publisher(OccupancyGrid,'map',qos);cmd_pub=driver.create_publisher(Twist,'mission/cmd_vel_safe',10)
    markers_pub=driver.create_publisher(String,'detected_markers',qos);commands=[]
    phase_pub=driver.create_publisher(String,'mission/exploration_phase',qos)
    capture_pub=driver.create_publisher(String,'marker_captures',qos)
    driver.create_subscription(Twist,'cmd_vel',lambda m:commands.append(m.linear.x),10)
    nav_active=[False]
    def nav_status(_request,response):
        response.success=nav_active[0]
        return response
    driver.create_service(Trigger,'lifecycle_manager_navigation/is_active',nav_status)
    client=driver.create_client(Trigger,'mission/start')
    tf=StaticTransformBroadcaster(driver);t=TransformStamped();t.header.frame_id='map';t.child_frame_id='base_link';t.transform.rotation.w=1.;tf.sendTransform(t)
    def pump(seconds):
        end=time.monotonic()+seconds
        while time.monotonic()<end:executor.spin_once(timeout_sec=.01)
    def request():
        assert client.wait_for_service(timeout_sec=2)
        f=client.call_async(Trigger.Request());end=time.monotonic()+2
        while not f.done() and time.monotonic()<end:executor.spin_once(timeout_sec=.01)
        assert f.done();return f.result()
    try:
        pump(.2);assert not request().success  # No map yet.
        cmd=Twist();cmd.linear.x=.2;cmd_pub.publish(cmd);pump(.2)
        assert commands and not any(commands)  # Start signal is mandatory.
        m=OccupancyGrid();m.header.frame_id='map';m.info.width=10;m.info.height=10;m.info.resolution=.1;m.info.origin.orientation.w=1.;m.data=[0]*100;map_pub.publish(m);pump(.2)
        assert not request().success and mission.elapsed()==0.
        nav_active[0]=True
        pump(.6)
        if finish_mode=='auto_start':
            assert mission.state=='RUNNING'  # Map arrival starts without a service call.
        else:assert request().success
        # Confirmed targets before start were never supplied; only this run ID is accepted.
        cmd_pub.publish(cmd);pump(.15);assert any(x>.1 for x in commands)
        if finish_mode=='all_targets_found':
            markers_pub.publish(String(data=json.dumps({'run_id':mission.run_id,'frame_id':'map','markers':[{'id':mid,'x':x,'y':2.,'z':.4,'confirmed':True} for mid,x in [(7,1.),(1023,1.046),(400,2.),(999,3.)]]})))
        if finish_mode=='all_targets_found':
            pump(.1);assert mission.state=='RUNNING'  # Recognition alone must not finish.
            records=[]
            for mid in [7,1023,400,999]:
                import cv2,numpy as np
                image=tmp_path/f'{mid}.png';cv2.imwrite(str(image),np.zeros((20,20,3),np.uint8))
                metadata=tmp_path/f'{mid}.json';metadata.write_text('{}')
                records.append({'id':mid,'image':str(image),'metadata':str(metadata)})
            capture_pub.publish(String(data=json.dumps({'run_id':mission.run_id,'captures':records})))
            pump(.1);assert mission.state=='RUNNING' and mission.phase=='MAPPING'
            phase_pub.publish(String(data=json.dumps({'run_id':mission.run_id,'phase':'SEARCHING'})))
            pump(.1)
            assert (mission.output/'mapping/map.yaml').exists()
        pump(1.8)
        expected_reason='all_targets_captured' if finish_mode=='all_targets_found' else 'timeout'
        assert mission.state=='FINISHED' and mission.reason==expected_reason
        assert commands[-5:] and all(x==0 for x in commands[-5:])
        output=mission.output
        assert (output/'map.pgm').exists() and (output/'map.yaml').exists()
        data=json.loads((output/'mission.json').read_text());assert data['reason']==expected_reason
        assert data['found']==(3 if finish_mode=='all_targets_found' else 0)
        assert data['captured']==(3 if finish_mode=='all_targets_found' else 0)
        assert (output/'markers.csv').read_text().splitlines()[0]=='ID,x,y'
    finally:
        for node in [mission,gate,driver]:executor.remove_node(node);node.destroy_node()
        executor.shutdown();rclpy.shutdown()


def test_emergency_stop_drops_output_until_a_fresh_command_after_release(monkeypatch):
    from unittest.mock import Mock
    from std_srvs.srv import SetBool

    monkeypatch.setenv('ROS_DOMAIN_ID','67')
    rclpy.init()
    gate=VelocityGate()
    gate.pub=Mock()
    gate.on_state(String(data=json.dumps({'state':'RUNNING','run_id':'test'})))
    moving=Twist()
    moving.linear.x=.2
    try:
        gate.on_cmd(moving)
        gate.tick()
        assert gate.pub.publish.call_args.args[0].linear.x==.2

        stopped=gate.emergency_stop(SetBool.Request(data=True),SetBool.Response())
        assert stopped.success
        gate.on_cmd(moving)
        gate.tick()
        assert gate.pub.publish.call_args.args[0].linear.x==0.

        released=gate.emergency_stop(SetBool.Request(data=False),SetBool.Response())
        assert released.success
        assert gate.pub.publish.call_args.args[0].linear.x==0.
        gate.on_cmd(moving)
        gate.tick()
        assert gate.pub.publish.call_args.args[0].linear.x==.2
    finally:
        gate.destroy_node()
        rclpy.shutdown()
