"""Run the actual frozen launch setup and DemoAutopilot callbacks using only in-process doubles."""
import json
import os
from concurrent.futures import Future
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch
import numpy as np

import subprocess
import tempfile


class FieldQueueTests(unittest.TestCase):
    def test_entry_callbacks(self):
        # Keep mocked ROS modules out of the surrounding test runner.
        subprocess.run([sys.executable, '-B', __file__, '--callbacks'], check=True)


if __name__ == '__main__' and '--callbacks' in sys.argv:
    ROOT = Path(__file__).resolve().parent.parent
    source_ws = ROOT / 'ws_src'
    sys.path.insert(0, str(ROOT/'demo'))
    if source_ws.is_dir():
        sys.path[:0] = [str(source_ws/'autopilot_package'), str(source_ws/'osp_tb4')]
    flag = 'structure_pair_retire'
    names = ('ament_index_python.packages launch launch.actions launch.event_handlers launch.events '
             'launch.launch_description_sources launch.substitutions launch_ros.actions rclpy rclpy.action '
             'rclpy.clock rclpy.node rclpy.qos cv_bridge sensor_msgs.msg geometry_msgs.msg nav_msgs.msg '
             'nav2_msgs.action std_msgs.msg std_srvs.srv tf2_ros visualization_msgs.msg sensor_msgs_py '
             'lifecycle_msgs.msg lifecycle_msgs.srv').split()
    stubs = {name:Mock() for name in names}
    stubs['ament_index_python.packages'].get_package_share_directory.return_value='/share/slam_toolbox'
    stubs['launch.substitutions'].LaunchConfiguration.side_effect=lambda name:NS(perform=lambda ctx:ctx[name])
    defaults = {}
    stubs['launch.actions'].DeclareLaunchArgument.side_effect=lambda name,**kw: defaults.update({name:kw.get('default_value')})
    stubs['tf2_ros'].TransformException = RuntimeError

    class OfflineNode:
        create_timer=create_publisher=create_client=create_service=get_logger=get_clock=Mock()
        def __init__(self,name):
            self.params={}
            self.subscriptions=[]
        def create_subscription(self,cls,topic,callback,qos):
            self.subscriptions.append(topic)
            return Mock()
        def declare_parameter(self,name,default):
            self.params[name]=NS(value=parameters.get(name,default))
            return self.params[name]
        def get_parameter(self,name):
            return self.params[name]


    class Client:
        def __init__(self,*args):
            self.requests=[]
        def server_is_ready(self):
            return True
        def send_goal_async(self,goal):
            future=Future()
            self.requests.append(future)
            return future


    class Handle:
        def __init__(self,accepted=True):
            self.accepted=accepted
            self.reply=Future()
            self.cancel_goal_async=Mock()
        def get_result_async(self):
            return self.reply


    stubs['rclpy.node'].Node=OfflineNode
    stubs['rclpy.action'].ActionClient=Client
    sys.modules.update(stubs)
    launch=runpy.run_path(str(ROOT/'demo/demo.launch.py'))
    launch['generate_launch_description']()
    import demo_autopilot as demo
    import autopilot_package.autopilot as base
    assert Path(demo.__file__).resolve()==ROOT/'demo/demo_autopilot.py'
    if source_ws.is_dir():
        assert Path(base.__file__).resolve()==source_ws/'autopilot_package/autopilot_package/autopilot.py'
    parameters={}

    class EntryTests(unittest.TestCase):
        def make(self,enabled=True,*,weave=False,seed_args=True):
            scratch = tempfile.TemporaryDirectory()
            self.addCleanup(scratch.cleanup)
            run = Path(scratch.name)
            if seed_args:
                (run/'run_args.json').write_text(json.dumps({'sentinel':19,flag:'stale'}))
            (run/'params_meta.json').write_text('{"robot_radius":0.175}')
            options=dict(outline_inspection=True,raised_costmap=True,arrival_face_yaw=True,
                         tiered_seen=True,scan_policy='sector',weave=weave,seen_size_m=.05,hang_dump_after=0.)
            if enabled is not None:
                options[flag]=enabled
            nodes=stubs['launch_ros.actions'].Node
            nodes.reset_mock()
            with patch.dict(os.environ,TB4_AUTOPILOT_PARAMS=json.dumps(options)):
                launch['setup'](dict(defaults,run_dir=str(run),rgb_topic='/rgb',depth_topic='/depth',
                                     camera_info_topic='/info',prior_room='false',rviz='false'))
            ap={c.kwargs.get('name'):c.kwargs for c in nodes.call_args_list}
            assert Path(ap['autopilot']['arguments'][0])==ROOT/'demo/demo_autopilot.py'
            assert flag not in ap['aruco_depth']['parameters'][0]
            parameters.clear()
            parameters.update(ap['autopilot']['parameters'][0])
            with patch.object(demo.DemoAutopilot,'_publish_blocked'):
                n=demo.DemoAutopilot()
            self.run_args=json.loads((run/'run_args.json').read_text())
            self.assertIs(self.run_args[flag], bool(enabled))
            if seed_args: self.assertEqual(self.run_args['sentinel'],19)
            n.now=lambda: self.time
            self.time=20.
            n.started=5.
            n.last_status=20.
            n.report=Mock(return_value={'targets':[]})
            n._robot_offline=lambda:False
            n._nav_unavailable=lambda:False
            n._watch_dead_end=lambda:False
            n._pose=lambda:(0.,0.,0.)
            n.robot=lambda:np.zeros(2)
            n.tf_point=lambda p,*a:np.array(p)
            n._publish_plan=Mock()
            n.map_msg=True
            n.grid_info=lambda:(np.zeros((15,15),np.int8),.1,(0.,0.,0.))
            n._novel=lambda *args:np.array([])
            n._weave_safe=lambda *args:True
            n.target_count=100
            n.need_scan=n.force_scan=False
            n._allowed=lambda xy:(True,None)
            self.sizes={}
            self.n=n
            def plan(grid,res,origin,robot,target):
                mid=int(target[0])
                # Every batch deliberately returns identical coordinates at a given ordinal.
                vs=[(np.array([i+1.,0.]),np.array([i+1.,1.])) for i in range(self.sizes[mid])]
                return np.asarray([mid*2.,0.]),vs
            mock=patch.object(base,'structure_viewpoints',side_effect=plan)
            mock.start();self.addCleanup(mock.stop)
            return n

        def enqueue(self,mid,count):
            self.sizes[mid]=count
            self.n.tracks[mid]=dict(confirmed=True,points=[np.array([float(mid),0.,0.])],quality_points=[],stamps=[1])
            self.n.pending_structures.append(mid)

        def tick(self):
            self.time+=2.
            self.n.tick()

        def accept(self,request=None):
            h=Handle()
            (request or self.n.nav.requests[-1]).set_result(h)
            return h

        def finish_leg(self,status=4):
            h=self.accept()
            h.reply.set_result(NS(status=status))
            return h

        def retired(self):
            return [e['source_id'] for e in self.n.events if e['event']=='structure_sibling_retired']

        def test_default_off_dispatches_both_views(self):
            n=self.make(None)
            self.enqueue(10,2)
            for _ in range(2):
                self.tick()
                self.finish_leg()
            self.assertEqual(len(n.nav.requests),2)
            self.assertFalse(n.local_views)
            self.assertFalse(self.retired())
        def test_success_interleaved_equal_coordinates(self):
            n=self.make()
            self.enqueue(10,2);self.enqueue(20,2)
            self.tick()
            self.assertEqual(len(n.local_views),3)
            # Prepend another queued source's slot ahead of the correct sibling while the goal is active.
            n.local_views.rotate(1)
            prior=list(n.local_views)
            self.finish_leg()
            self.assertEqual(self.retired(),[20])
            self.assertEqual([id(v) for v in n.local_views],[id(prior[0]),id(prior[2])])
            # Source 10's first/sibling remain the original objects; same coordinates did not match.
            n.local_views.rotate(-1)
            self.tick();self.finish_leg()
            self.assertEqual(self.retired(),[20,10]);self.assertFalse(n.local_views)

        def test_single_and_triple(self):
            self.make()
            for mid,count in [(5,1),(11,3)]:
                self.enqueue(mid,count)
                for _ in range(count):
                    self.tick();self.finish_leg()
            self.assertEqual(len(self.n.nav.requests),4)
            self.assertFalse(self.retired())

        def test_rejection_and_second_success(self):
            n=self.make()
            self.enqueue(3,2);self.tick()
            n.nav.requests[-1].set_result(Handle(False))
            self.assertEqual(len(n.local_views),1)
            self.tick();self.finish_leg()
            self.assertFalse(self.retired())

        def test_cancel_abort_and_native_error(self):
            for outcome in ('cancel','abort','cancel_success','error','deadline'):
                with self.subTest(outcome=outcome):
                    n=self.make();self.enqueue(4,2);self.tick();h=self.accept()
                    if outcome in ('cancel','cancel_success'): n.cancel()
                    if outcome=='deadline': self.time=n.started+n.limit
                    if outcome=='error': h.reply.set_exception(RuntimeError('failed result'))
                    else: h.reply.set_result(NS(status={'cancel':5,'abort':6}.get(outcome,4)))
                    self.assertEqual(len(n.local_views),1);self.assertFalse(self.retired())

        def test_mission_abort_then_late_success(self):
            n=self.make();self.enqueue(4,2);self.tick();h=self.accept()
            n.abort_service(None,NS())
            self.assertTrue(n.finished)
            h.reply.set_result(NS(status=4))
            self.assertEqual(len(n.local_views),1);self.assertFalse(self.retired())

        def test_abandoned_request_then_new_source(self):
            n=self.make();self.enqueue(4,2);self.tick();old=n.nav.requests[-1]
            n._req_wall-=n.goal_response_timeout+1
            self.assertTrue(n._check_goal_request())
            self.enqueue(9,2);self.tick()
            late=self.accept(old);late.cancel_goal_async.assert_called_once()
            self.finish_leg()
            self.assertEqual(self.retired(),[9]);self.assertEqual(len(n.local_views),1)

        def test_goal_filter_veto(self):
            n=self.make();self.enqueue(4,2)
            n.blocked.blocks=lambda xy:xy[0]==1.
            self.tick();self.assertEqual(len(n.nav.requests),0)
            self.tick();self.finish_leg()
            self.assertFalse(self.retired())

        def test_weave_only_final_native_success(self):
            n=self.make(weave=True);self.enqueue(4,2)
            with patch.object(demo.sweep,'weave',return_value=[(.25,0.,0.),(.50,0.,0.)]):
                self.tick()
            for i in range(2):
                self.finish_leg();self.assertFalse(self.retired());self.assertEqual(len(n.local_views),1)
                self.tick()
            self.finish_leg();self.assertEqual(self.retired(),[4])
            self.assertFalse(n.local_views);self.assertEqual(len(n.nav.requests),3)

        def test_weave_rejection_and_replaced_continuation(self):
            for mode in ('reject','replacement','cancel','unsafe'):
                with self.subTest(mode=mode):
                    n=self.make(weave=True);self.enqueue(4,2)
                    with patch.object(demo.sweep,'weave',return_value=[(.25,0.,0.)]):
                        self.tick()
                    if mode=='reject':
                        n.nav.requests[-1].set_result(Handle(False))
                    else:
                        if mode=='replacement':
                            k,p=n.sweep_queue[0];n.sweep_queue[0]=(k,p)
                        self.finish_leg(5 if mode=='cancel' else 4)
                    self.assertEqual(len(n.local_views),1)
                    if n.sweep_queue:
                        if mode=='unsafe': n._weave_safe=lambda *args:False
                        self.tick()
                        if n.pending: self.finish_leg()
                    self.assertFalse(self.retired())

        def test_late_unrelated_result_and_missing_sibling(self):
            for mode in ('unrelated','missing'):
                with self.subTest(mode=mode):
                    n=self.make();self.enqueue(6,2);self.tick();h=self.accept()
                    xy,face=n.local_views[0]
                    if mode=='unrelated':
                        # A different completed future cannot authorize this dispatch's sibling.
                        foreign=Future();foreign.set_result(NS(status=4))
                        n.result(foreign)
                    else:
                        # Another source could have queued an equal-valued view.
                        n.local_views.clear()
                        n.local_views.append((xy.copy(),face.copy()))
                    h.reply.set_result(NS(status=4))
                    self.assertEqual(len(n.local_views),1);self.assertFalse(self.retired())

        def test_pending_cancel_and_pending_abort(self):
            for mode in ('cancel','abort'):
                with self.subTest(mode=mode):
                    n=self.make();self.enqueue(7,2);self.tick()
                    if mode=='cancel': n.cancel()
                    else: n.abort_service(None,NS())
                    h=self.accept()
                    h.cancel_goal_async.assert_called_once()
                    h.reply.set_result(NS(status=4))
                    self.assertEqual(len(n.local_views),1);self.assertFalse(self.retired())

        def test_substituted_coverage_cannot_retire(self):
            n=self.make();self.enqueue(8,2)
            n.face_views=True
            n.camera_k=np.eye(3)
            n._face_detour=lambda xy:(xy.copy(),.1,(1.,0.),0.)
            self.tick();self.assertEqual(n.action_kind,'coverage')
            self.finish_leg()
            self.assertEqual(len(n.local_views),1);self.assertFalse(self.retired())

        def test_actual_parameters(self):
            self.make(enabled=False)
            self.make(enabled=True,seed_args=False)
            with self.assertRaises((ValueError,TypeError)):self.make(enabled='false')
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(EntryTests)
    sys.exit(not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful())

if __name__ == '__main__':
    unittest.main()
