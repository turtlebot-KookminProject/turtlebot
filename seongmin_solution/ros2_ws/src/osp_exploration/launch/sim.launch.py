"""Installed Nav2-maintained TurtleBot4 Standard, unmodified upstream robot model."""
import os
import math
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
import xacro
import yaml
from osp_exploration.robot_payload import attach_laptop
from osp_exploration.sim_performance import optimize_world
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument,OpaqueFunction,ExecuteProcess,IncludeLaunchDescription,AppendEnvironmentVariable,RegisterEventHandler
from launch.event_handlers import OnProcessExit,OnShutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def setup(context):
    value=lambda k:LaunchConfiguration(k).perform(context)
    world=Path(value('world')).expanduser().resolve()
    if not world.is_file():raise RuntimeError('Provide world:=/path/to/world.sdf (or use scripts/run_mission.sh).')
    if value('batch_visuals').lower()=='true':
        world=optimize_world(world,Path(value('output_dir'))/'.sim_cache',float(value('physics_step')))
    desc=get_package_share_directory('nav2_minimal_tb4_description');sim=get_package_share_directory('nav2_minimal_tb4_sim');share=get_package_share_directory('osp_exploration')
    robot=xacro.process_file(os.path.join(desc,'urdf','standard','turtlebot4.urdf.xacro')).toxml()
    laptop=value('laptop').lower()=='true'
    laptop_config=yaml.safe_load(Path(share,'config','laptop.yaml').read_text())
    robot_radius=laptop_config['nav_robot_radius'] if laptop else .23
    if laptop:
        robot=attach_laptop(robot,laptop_config)
    # More angular samples reduce sparse wall endpoints at studio distances.
    root=ET.fromstring(robot)
    for sensor in root.findall('.//sensor'):
        if sensor.get('type')=='rgbd_camera':
            sensor.find('camera/image/width').text=value('camera_width')
            sensor.find('camera/image/height').text=value('camera_height')
            sensor.find('update_rate').text=value('camera_rate')
        if sensor.get('type')=='imu':sensor.find('update_rate').text='50'
        if sensor.get('type')=='gpu_lidar':sensor.find('lidar/scan/horizontal/samples').text='720'
    robot=ET.tostring(root,encoding='unicode')
    headless=value('headless').lower()=='true'
    # Fetch the initial scene only after the robot exists; large worlds can otherwise
    # finish initial GUI scene loading after the one-shot model-create notification.
    spawn=Node(package='ros_gz_sim',executable='create',arguments=['-name','turtlebot4','-topic','robot_description','-x',value('x'),'-y',value('y'),'-z','.02','-Y',value('yaw')],output='screen')
    gui_file=None
    gui_actions=[]
    if not headless:
        template=Path(share,'config','gazebo_robot.config').read_text()
        x=float(value('x'));y=float(value('y'))
        pose=f'{x+.7} {y+2.0} 2.0 0 {math.atan2(1.8,math.hypot(.7,2.))} {math.atan2(-2.,-.7)}'
        if value('camera_view')=='top':
            entry=ET.parse(world).find('./world/gui/plugin/camera_pose')
            if entry is not None:pose=entry.text
        elif value('camera_view')!='robot':raise RuntimeError('camera_view must be top or robot')
        with tempfile.NamedTemporaryFile(mode='w',suffix='.config',prefix='osp_gui_',delete=False) as f:
            f.write(template.replace('@CAMERA_POSE@',pose));gui_file=f.name
        gui=ExecuteProcess(cmd=['gz','sim','-g','-v','3','--gui-config',gui_file],output='screen')
        gui_actions=[RegisterEventHandler(OnProcessExit(target_action=spawn,on_exit=[gui])),
                     RegisterEventHandler(OnShutdown(on_shutdown=[OpaqueFunction(function=lambda _:Path(gui_file).unlink(missing_ok=True))]))]
    return [
        *gui_actions,
        AppendEnvironmentVariable('GZ_SIM_RESOURCE_PATH',str(Path(desc).parent)),
        ExecuteProcess(cmd=['gz','sim','-r','-v','3','-s',*(['--headless-rendering'] if headless else []),str(world)],output='screen'),
        Node(package='robot_state_publisher',executable='robot_state_publisher',parameters=[{'robot_description':robot,'use_sim_time':True}],output='screen'),
        spawn,
        Node(package='ros_gz_bridge',executable='parameter_bridge',parameters=[{'config_file':os.path.join(sim,'configs','tb4_bridge.yaml'),'use_sim_time':True}],
             remappings=[('odom','wheel/odom_raw'),('tf','wheel/tf'),('imu','imu/raw'),('scan','scan/raw')],output='screen'),
        Node(package='osp_exploration',executable='sim_sensor_adapter',parameters=[{'use_sim_time':True}],output='screen'),
        Node(package='osp_exploration',executable='scan_projector',parameters=[{'use_sim_time':True}],output='screen'),
        Node(package='robot_localization',executable='ekf_node',name='ekf_filter_node',
             parameters=[os.path.join(share,'config','ekf.yaml'),{'use_sim_time':True}],remappings=[('odometry/filtered','odom')],output='screen'),
        Node(package='ros_gz_image',executable='image_bridge',arguments=['/rgbd_camera/image','/rgbd_camera/depth_image'],parameters=[{'use_sim_time':True}],additional_env={'FASTRTPS_DEFAULT_PROFILES_FILE':os.path.join(share,'config','fastdds_large_images.xml'),'FASTDDS_DEFAULT_PROFILES_FILE':os.path.join(share,'config','fastdds_large_images.xml')},output='screen'),
        IncludeLaunchDescription(PythonLaunchDescriptionSource(os.path.join(share,'launch','stack.launch.py')),
            launch_arguments={'base_frame':'base_footprint','use_sim_time':'true','rviz':value('rviz'),'auto_start':value('auto_start'),'duration':value('duration'),
               'drive_by_search':value('drive_by_search'),'max_sim_speed':value('max_sim_speed'),'minimum_search_marker_m':value('minimum_search_marker_m'),'revisit_weight':value('revisit_weight'),'coverage_dispersion_weight':value('coverage_dispersion_weight'),'wall_prior':value('wall_prior'),'prior_yaw_hint':value('prior_yaw_hint'),'dashboard':value('dashboard'),'dashboard_port':value('dashboard_port'),'output_dir':value('output_dir'),'stamped_output':'false','rgb_topic':'/rgbd_camera/image',
               'depth_topic':'/rgbd_camera/depth_image','camera_info_topic':'/rgbd_camera/camera_info','robot_radius':str(robot_radius)}.items())]


def generate_launch_description():
    defaults={'drive_by_search':'false','max_sim_speed':'false','revisit_weight':'0.0','coverage_dispersion_weight':'0.18','minimum_search_marker_m':'0.0','camera_rate':'6','camera_width':'640','camera_height':'480','wall_prior':'false','prior_yaw_hint':'','dashboard':'false','dashboard_port':'8771','camera_view':'top','physics_step':'0.01','batch_visuals':'true','laptop':'true','world':'','x':'8.0','y':'0.522','yaw':'0.0','headless':'false','rviz':'true','auto_start':'true','duration':'600.0','output_dir':os.path.abspath('results')}
    return LaunchDescription([*[DeclareLaunchArgument(k,default_value=v) for k,v in defaults.items()],OpaqueFunction(function=setup)])
