"""Regression tests for real-robot SLAM tuning (r2_a_wide_buf) and LaserScan conditioning."""
import math
from pathlib import Path
import numpy as np
import yaml
from osp_exploration.scan_conditioner import adjust_stamp, filter_rear_cable


def _make_scan(default_r=3.0, n=720):
    angle_min = -math.pi
    angle_inc = 2.0 * math.pi / n
    ranges = np.full(n, default_r, dtype=np.float32)
    return ranges, angle_min, angle_inc


def test_adjust_stamp_midpoint_and_offset_cases():
    # ~7.7 Hz RPLiDAR: scan_time=0.1216s -> -0.5*0.1216 - 0.033 = -0.0938s across second boundary.
    assert adjust_stamp(100, 50_000_000, 0.1216) == (99, 956_200_000)
    assert adjust_stamp(42, 123_456_789, 0.1216, compensate_scan_midpoint=False, stamp_offset_sec=0.0) == (42, 123_456_789)
    for bad in (0.0, -0.1, float('nan'), 2.0):
        assert adjust_stamp(10, 50_000_000, bad) == (10, 17_000_000)
    assert adjust_stamp(0, 10_000_000, 0.1216) == (0, 0)


def test_filter_rear_cable_removes_cable_but_preserves_walls_and_front_poles():
    ranges, angle_min, angle_inc = _make_scan()
    angles = angle_min + np.arange(len(ranges)) * angle_inc
    # Inject a narrow rear wired-cable reflection at ~165 deg, range 0.21m (3 rays).
    rear_idxs = np.flatnonzero(np.abs(np.degrees(angles) - 165.0) <= 0.8)
    assert 1 <= len(rear_idxs) <= 5
    ranges[rear_idxs] = 0.21
    # Inject a narrow front pole at 0 deg, range 0.25m — must NOT be removed.
    front_idxs = np.flatnonzero(np.abs(np.degrees(angles)) <= 0.8)
    ranges[front_idxs] = 0.25
    out, removed = filter_rear_cable(ranges, angle_min, angle_inc, 0.12, 12.0)
    assert removed == len(rear_idxs)
    assert np.all(np.isinf(out[rear_idxs]))
    assert np.allclose(out[front_idxs], 0.25)

    # A continuous rear wall at 0.30m spanning wide angle must NOT be truncated.
    wall_ranges, angle_min, angle_inc = _make_scan()
    wall_idxs = np.flatnonzero(np.abs(np.degrees(angles)) >= 135.0)
    wall_ranges[wall_idxs] = 0.30
    out_wall, removed_wall = filter_rear_cable(wall_ranges, angle_min, angle_inc, 0.12, 12.0)
    assert removed_wall == 0
    assert np.allclose(out_wall[wall_idxs], 0.30)


def test_real_slam_config_and_rewritten_scan_topic_match_validated_tuning():
    from launch import LaunchContext
    from nav2_common.launch import RewrittenYaml

    cfg = Path(__file__).parents[1] / 'config'
    slam = yaml.safe_load((cfg / 'slam_real.yaml').read_text())['slam_toolbox']['ros__parameters']
    assert slam['ceres_loss_function'] == 'HuberLoss'
    assert slam['scan_queue_size'] == 1
    assert slam['restamp_tf'] is True
    assert slam['enable_interactive_mode'] is False
    assert slam['minimum_time_interval'] == 0.3
    assert slam['minimum_travel_distance'] == 0.35
    assert slam['minimum_travel_heading'] == 0.25
    assert slam['scan_buffer_size'] == 30
    assert slam['scan_buffer_maximum_scan_distance'] == 12.0
    assert slam['link_scan_maximum_distance'] == 2.0
    assert slam['loop_search_maximum_distance'] == 8.0
    assert slam['loop_match_minimum_chain_size'] == 6
    assert slam['loop_search_space_dimension'] == 10.0
    assert slam['correlation_search_space_smear_deviation'] == 0.1
    assert slam['angle_variance_penalty'] == 0.1
    assert slam['minimum_angle_penalty'] == 0.5
    assert slam['coarse_search_angle_offset'] == 0.12
    assert math.isclose(slam['coarse_angle_resolution'], 0.01745, abs_tol=1e-6)

    # Verify RewrittenYaml redirects all Nav2 & SLAM scan topics to /scan_conditioned cleanly
    # while leaving the bumper virtual_layer topic (/mission/virtual_obstacles) untouched.
    ctx = LaunchContext()
    rewritten_nav_path = RewrittenYaml(
        source_file=str(cfg / 'nav2.yaml'),
        param_rewrites={
            'local_costmap.local_costmap.ros__parameters.voxel_layer.scan.topic': '/scan_conditioned',
            'global_costmap.global_costmap.ros__parameters.obstacle_layer.scan.topic': '/scan_conditioned',
            'collision_monitor.ros__parameters.scan.topic': '/scan_conditioned',
        },
        convert_types=True,
    ).perform(ctx)
    rewritten_nav = yaml.safe_load(Path(rewritten_nav_path).read_text())
    assert rewritten_nav['local_costmap']['local_costmap']['ros__parameters']['voxel_layer']['scan']['topic'] == '/scan_conditioned'
    assert rewritten_nav['global_costmap']['global_costmap']['ros__parameters']['obstacle_layer']['scan']['topic'] == '/scan_conditioned'
    assert rewritten_nav['collision_monitor']['ros__parameters']['scan']['topic'] == '/scan_conditioned'
    assert rewritten_nav['local_costmap']['local_costmap']['ros__parameters']['virtual_layer']['virtual']['topic'] == '/mission/virtual_obstacles'
    assert rewritten_nav['global_costmap']['global_costmap']['ros__parameters']['virtual_layer']['virtual']['topic'] == '/mission/virtual_obstacles'

    rewritten_slam_path = RewrittenYaml(
        source_file=str(cfg / 'slam_real.yaml'),
        param_rewrites={'scan_topic': '/scan_conditioned'},
        convert_types=True,
    ).perform(ctx)
    rewritten_slam = yaml.safe_load(Path(rewritten_slam_path).read_text())
    assert rewritten_slam['slam_toolbox']['ros__parameters']['scan_topic'] == '/scan_conditioned'
