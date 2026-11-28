"""Navigation/perception stack shared by simulator and physical TurtleBot4."""
import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument,IncludeLaunchDescription,OpaqueFunction,GroupAction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node,SetRemap
from launch_ros.parameter_descriptions import ParameterValue
from nav2_common.launch import RewrittenYaml


def setup(context):
    share=get_package_share_directory('osp_exploration')
    value=lambda k:LaunchConfiguration(k).perform(context)
    sim=value('use_sim_time').lower()=='true';rviz=value('rviz').lower()=='true'
    if not all(value(k) for k in ['rgb_topic','depth_topic','camera_info_topic']):
        raise RuntimeError('Specify rectified RGB, RGB-registered depth, and matching CameraInfo topics. See README for physical robot setup.')
    marker_backend = value('marker_backend')
    if marker_backend not in ('opencv', 'nano'):
        raise RuntimeError('marker_backend must be opencv or nano.')
    if marker_backend == 'nano':
        from osp_exploration.aruco_nano import ArucoNanoDetector
        ArucoNanoDetector()
    robot_radius = float(value('robot_radius'))
    if not sim and robot_radius < .20:
        raise RuntimeError('Real TurtleBot4 radius must be at least 0.20 m.')
    inflation_radius = max(.35, robot_radius + .1) if sim else robot_radius + .06
    scan_cond_arg = value('scan_conditioning').lower()
    scan_conditioning = (not sim) if scan_cond_arg == 'auto' else (scan_cond_arg == 'true')
    active_scan_topic = '/scan_conditioned' if scan_conditioning else '/scan'
    nav_rewrites = {'use_sim_time':str(sim),'robot_base_frame':value('base_frame'),'base_frame_id':value('base_frame'),'robot_radius':value('robot_radius'),'inflation_radius':str(inflation_radius)}
    if scan_conditioning:
        nav_rewrites.update({
            'local_costmap.local_costmap.ros__parameters.voxel_layer.scan.topic': active_scan_topic,
            'global_costmap.global_costmap.ros__parameters.obstacle_layer.scan.topic': active_scan_topic,
            'collision_monitor.ros__parameters.scan.topic': active_scan_topic,
        })
    nav=RewrittenYaml(source_file=os.path.join(share,'config','nav2.yaml'),param_rewrites=nav_rewrites,convert_types=True)
    prior=value('wall_prior').lower()=='true'
    if sim:
        slam = RewrittenYaml(
            source_file=os.path.join(share, 'config', 'slam.yaml'),
            param_rewrites={
                'base_frame': value('base_frame'),
                'scan_topic': active_scan_topic,
                'scan_queue_size': '1',
                'transform_timeout': '0.5',
                'minimum_time_interval': '0.1',
                'minimum_travel_distance': '0.1',
                'minimum_travel_heading': '0.1',
            },
            convert_types=True,
        )
    else:
        slam = RewrittenYaml(
            source_file=os.path.join(share, 'config', 'slam_real.yaml'),
            param_rewrites={
                'base_frame': value('base_frame'),
                'scan_topic': active_scan_topic,
            },
            convert_types=True,
        )
    actions = [IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(
            get_package_share_directory('slam_toolbox'), 'launch', 'online_async_launch.py')),
        launch_arguments={'use_sim_time': str(sim), 'slam_params_file': slam}.items(),
    )]
    if prior:
        actions=[GroupAction([SetRemap(src='map',dst='slam/live_map'),*actions]),Node(package='osp_exploration',executable='prior_mapper',parameters=[{'use_sim_time':sim,'yaw_hint':ParameterValue(value('prior_yaw_hint'),value_type=str)}],output='screen')]
    if scan_conditioning:
        actions.insert(0, Node(
            package='osp_exploration',
            executable='scan_conditioner',
            parameters=[{
                'use_sim_time': sim,
                'base_frame': value('base_frame'),
                'scan_in': '/scan',
                'scan_out': active_scan_topic,
                'compensate_scan_midpoint': value('scan_compensate_midpoint').lower() == 'true',
                'stamp_offset_sec': float(value('scan_stamp_offset_sec')),
                'filter_rear_cable': value('filter_rear_cable').lower() == 'true',
            }],
            output='screen',
        ))
    names={'controller_server':'nav2_controller','planner_server':'nav2_planner','smoother_server':'nav2_smoother',
           'behavior_server':'nav2_behaviors','bt_navigator':'nav2_bt_navigator','velocity_smoother':'nav2_velocity_smoother','collision_monitor':'nav2_collision_monitor'}
    drive_by = value('drive_by_search').lower()
    drive_by_search = not sim if drive_by == 'auto' else drive_by == 'true'
    revisit_arg = value('revisit_weight').lower()
    revisit_weight = (0.0 if sim else 1.0) if revisit_arg == 'auto' else float(revisit_arg)
    speed_overrides = {}
    max_sim_speed = value('max_sim_speed').lower() == 'true'
    if max_sim_speed and not sim:
        raise RuntimeError('max_sim_speed requires simulated time')
    if not sim or max_sim_speed:
        if sim:
            linear, rotate_angular, behavior_angular, angular, min_linear = 0.46, 1.90, 1.90, 1.90, -0.1
        else:
            # 실기 전진/회전 속도는 회전 모션 블러를 줄이면서 민첩하고 안정적인 주행에 맞춘다.
            linear, rotate_angular, behavior_angular, angular, min_linear = 0.36, 0.72, 0.70, 1.05, -0.10
        speed_overrides = {
            'controller_server': {
                'FollowPath.desired_linear_vel': linear,
                'FollowPath.rotate_to_heading_angular_vel': rotate_angular,
            },
            'behavior_server': {'max_rotational_vel': behavior_angular},
            'velocity_smoother': {
                'max_velocity': [linear, 0., angular],
                'min_velocity': [min_linear, 0., -angular],
            },
        }
    if drive_by_search:
        # Transit ends at the position without a camera-facing arrival turn.
        speed_overrides.setdefault('controller_server', {})['transit_goal_checker.yaw_goal_tolerance'] = 3.15
    for name,package in names.items():
        remap=[('cmd_vel','cmd_vel_nav')] if name in ['controller_server','behavior_server','velocity_smoother'] else []
        parameters = [nav, {'use_sim_time': sim, **speed_overrides.get(name, {})}]
        actions.append(Node(package=package,executable=name,name=name,parameters=parameters,remappings=remap,output='screen'))
    actions.append(Node(package='nav2_lifecycle_manager',executable='lifecycle_manager',name='lifecycle_manager_navigation',
                        parameters=[{'use_sim_time':sim,'autostart':True,'node_names':list(names),'bond_timeout':15.0 if sim else 4.0}],output='screen'))
    common={'use_sim_time':sim}
    camera={
        'rgb_topic':value('rgb_topic'),
        'rgb_compressed':value('rgb_compressed').lower()=='true',
        'depth_topic':value('depth_topic'),
        'camera_info_topic':value('camera_info_topic'),
    }
    compressed_depth = value('compressed_depth_topic')
    if compressed_depth:
        camera['depth_topic'] = '/seongmin/camera/depth'
        actions.append(Node(
            package='image_transport', executable='republish', name='seongmin_depth_decoder',
            parameters=[{
                'in_transport': 'compressedDepth',
                'out_transport': 'raw',
                f'qos_overrides.{compressed_depth}.subscription.reliability': 'best_effort',
            }],
            remappings=[('in/compressedDepth', compressed_depth), ('out', camera['depth_topic'])],
            output='screen',
        ))
    scan_remap = [('scan', active_scan_topic), ('/scan', active_scan_topic)] if scan_conditioning else []
    actions.extend([
        Node(package='osp_exploration',executable='marker_detector',parameters=[common,{**camera,'marker_backend':marker_backend,'rectify_registered_rgbd':value('rectify_registered_rgbd').lower()=='true','enable_unread_hints':sim}],output='screen'),
        Node(package='osp_exploration',executable='mission',parameters=[common,{'marker_backend':marker_backend,'duration':float(value('duration')),'output_dir':value('output_dir'),'start_footprint_radius':0.0 if sim else robot_radius,'start_delay':0.0 if sim else 8.0,'auto_start':value('auto_start').lower()=='true'}],output='screen'),
        Node(package='osp_exploration',executable='explorer',parameters=[common,{'prior_enabled':prior,'forward_escape':not sim,'drive_by_search':drive_by_search,'minimum_search_marker_m':float(value('minimum_search_marker_m')),'revisit_weight':revisit_weight,'coverage_dispersion_weight':float(value('coverage_dispersion_weight')),'clearance_radius':max(.32,robot_radius+.07) if sim else robot_radius+.07}],remappings=scan_remap,output='screen'),
        Node(package='osp_exploration',executable='velocity_gate',parameters=[common,{'stamped_output':value('stamped_output').lower()=='true'}],output='screen')])
    if value('dashboard').lower()=='true':
        actions.append(Node(package='osp_exploration',executable='dashboard',parameters=[common,{'port':int(value('dashboard_port')),**camera,'speed_limit':0.0 if sim and not max_sim_speed else linear,'angular_limit':0.0 if sim and not max_sim_speed else angular,'rollout_dir':value('output_dir'),'recording_dir':os.path.join(value('output_dir'),'web_recordings')}],remappings=scan_remap,output='screen'))
    if rviz:actions.append(Node(package='rviz2',executable='rviz2',arguments=['-d',os.path.join(share,'rviz','mission.rviz')],parameters=[common],output='screen'))
    return actions


def generate_launch_description():
    defaults={'rectify_registered_rgbd':'false','drive_by_search':'auto','max_sim_speed':'false','revisit_weight':'auto','coverage_dispersion_weight':'0.18','minimum_search_marker_m':'0.0','wall_prior':'false','prior_yaw_hint':'','scan_conditioning':'auto','scan_compensate_midpoint':'true','scan_stamp_offset_sec':'-0.033','filter_rear_cable':'true','dashboard':'false','dashboard_port':'8771','base_frame':'base_link','robot_radius':'0.25','use_sim_time':'false','rviz':'true','auto_start':'false','duration':'600.0','output_dir':os.path.abspath('results'),
              'marker_backend':'nano','stamped_output':'true','rgb_compressed':'false','rgb_topic':'','depth_topic':'','compressed_depth_topic':'','camera_info_topic':''}
    return LaunchDescription([*[DeclareLaunchArgument(k,default_value=v) for k,v in defaults.items()],OpaqueFunction(function=setup)])
