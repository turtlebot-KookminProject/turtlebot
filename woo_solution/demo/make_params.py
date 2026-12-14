#!/usr/bin/env python3
"""Write the demo-run Nav2 and SLAM parameter files from the Isaac-validated base.

The Nav2 base is the Isaac Sim configuration (config/nav2.yaml of
tb4_isaac_exploration) that produced the simulated three-marker runs. Only the
items that must differ on the real robot are overridden here: real time,
stamped velocity, speed limits, real sensor latency tolerances, no reversing,
and the command routing (velocity smoother -> demo_relay -> /cmd_vel; no guard or collision monitor).
"""

import argparse
import copy
import json
import math
import os
from pathlib import Path

import yaml

HERE = Path(os.path.abspath(__file__)).parent
NAV_BASE = HERE / "base" / "nav2_isaac.yaml"
SLAM_BASE = HERE / "base" / "slam_real.yaml"
# Costmap no-go area for every run (demo.sh start, field.sh, SIL). nav2_isaac.yaml keeps its Isaac-validated
# robot_radius 0.23 m / inflation 0.45 m / cost_scaling 4.0; the operator found that too wide on the robot.
# 2026-11-20: inflation 0.45 -> 0.35 (direct demo.sh runs had still used 0.45) -> 0.20/0.28/6.0, and after the
# practice run's costmap still showed wide blobs around every chair leg, narrowed to
#   robot_radius 0.175 m  (TurtleBot4's own Nav2 value; Create3 is 0.171 m, so almost no margin)
#   inflation    0.20 m   (cost fades out 2.5 cm past the robot)
#   cost_scaling 10.0     (cost falls off fast inside that band)
# Practice run 20261120_190613 still showed solid blocks over the desk rows and the robot got start-blocked
# among the chairs after approaching ID 5. Historical profiles use the nominal robot radius as inflation.
# The improved field profile sets TB4_INFLATION_RADIUS=0.21 to cover Nav2's padded footprint.
GOAL_XY_TOLERANCE = .12
GOAL_YAW_TOLERANCE = .15
DEFAULT_ROBOT_RADIUS = 0.175
DEFAULT_INFLATION_RADIUS = DEFAULT_ROBOT_RADIUS
DEFAULT_COST_SCALING = 10.0
SERVERS = [
    "controller_server",
    "planner_server",
    "smoother_server",
    "behavior_server",
    "bt_navigator",
    "velocity_smoother",
]

EXPLORATION_DEFAULTS = dict(explore_strategy="frontier", perimeter_second_loop=False,
                            perimeter_time_cap=300.0)


def exploration_params(overrides):
    """Resolve and validate the demo's exploration switches before launch."""
    params = {key: overrides.get(key, default) for key, default in EXPLORATION_DEFAULTS.items()}
    if params["explore_strategy"] not in ("frontier", "perimeter"):
        raise ValueError("explore_strategy must be frontier or perimeter")
    if type(params["perimeter_second_loop"]) is not bool:
        raise ValueError("perimeter_second_loop must be a boolean")
    cap = params["perimeter_time_cap"]
    if type(cap) not in (int, float) or not math.isfinite(cap) or cap <= 0:
        raise ValueError("perimeter_time_cap must be finite and positive")
    params["perimeter_time_cap"] = float(cap)
    return params


def _retopic(node, old, new):
    """Replace every `topic: old` inside a parameter tree (costmap / collision monitor sources)."""
    if isinstance(node, dict):
        for k, v in node.items():
            if k == "topic" and v == old:
                node[k] = new
            else:
                _retopic(v, old, new)
    elif isinstance(node, list):
        for v in node:
            _retopic(v, old, new)


NAV2_STACKS = ("default", "smac_rpp", "theta_rpp", "smac_rot_rpp", "smac_mppi")


def nav2_stack_mode():
    mode = os.environ.get("TB4_NAV2_STACK", "default")
    if mode not in NAV2_STACKS:
        raise ValueError(f"TB4_NAV2_STACK must be one of {NAV2_STACKS}")
    return mode


def _mppi_controller_params(speed, max_w):
    return {
        "plugin": "nav2_mppi_controller::MPPIController",
        "time_steps": 50,
        "model_dt": 0.05,
        "batch_size": 1000,
        # MPPI ax/az constrain per-step rollout deltas while velocity_smoother enforces chassis accel;
        # setting ax_max<=0.45 throttles step-1 sampling to <=0.0225 m/s and stalls short paths.
        "ax_max": 2.5,
        "ax_min": -2.5,
        "ay_max": 0.0,
        "ay_min": 0.0,
        "az_max": 3.5,
        "vx_std": min(0.22, speed * 0.75),
        "vy_std": 0.0,
        "wz_std": max(0.45, min(0.65, float(max_w) * 1.15)),
        "vx_max": float(speed),
        "vx_min": 0.0,
        "vy_max": 0.0,
        "wz_max": float(max_w),
        "iteration_count": 1,
        "prune_distance": 1.5,
        "transform_tolerance": 0.5,
        "temperature": 0.3,
        "gamma": 0.015,
        "motion_model": "DiffDrive",
        "visualize": False,
        "regenerate_noises": True,
        "critics": [
            "ConstraintCritic",
            "CostCritic",
            "GoalCritic",
            "GoalAngleCritic",
            "PathAlignCritic",
            "PathFollowCritic",
            "PathAngleCritic",
            "PreferForwardCritic",
        ],
        "ConstraintCritic": {"enabled": True, "cost_power": 1, "cost_weight": 4.0},
        "GoalCritic": {"enabled": True, "cost_power": 1, "cost_weight": 12.0, "threshold_to_consider": 1.4},
        "GoalAngleCritic": {"enabled": True, "cost_power": 1, "cost_weight": 3.0, "threshold_to_consider": 0.5},
        "PreferForwardCritic": {"enabled": True, "cost_power": 1, "cost_weight": 5.0, "threshold_to_consider": 0.5},
        "CostCritic": {
            "enabled": True,
            "cost_power": 1,
            "cost_weight": 3.81,
            "near_collision_cost": 253,
            "critical_cost": 300.0,
            "consider_footprint": False,
            "collision_cost": 1000000.0,
            "near_goal_distance": 1.0,
            "trajectory_point_step": 2,
        },
        "PathAlignCritic": {
            "enabled": True,
            "cost_power": 1,
            "cost_weight": 8.0,
            "max_path_occupancy_ratio": 0.05,
            "trajectory_point_step": 4,
            "threshold_to_consider": 0.4,
            "offset_from_furthest": 12,
            "use_path_orientations": False,
        },
        "PathFollowCritic": {
            "enabled": True,
            "cost_power": 1,
            "cost_weight": 10.0,
            "offset_from_furthest": 5,
            "threshold_to_consider": 0.4,
        },
        "PathAngleCritic": {
            "enabled": True,
            "cost_power": 1,
            "cost_weight": 6.0,
            "offset_from_furthest": 4,
            "threshold_to_consider": 0.5,
            "max_angle_to_furthest": 0.55,
            "mode": 0,
        },
    }


def _rotation_shim_params(max_w):
    return dict(
        plugin="nav2_rotation_shim_controller::RotationShimController",
        primary_controller="nav2_regulated_pure_pursuit_controller::RegulatedPurePursuitController",
        angular_dist_threshold=0.785,
        forward_sampling_distance=0.5,
        rotate_to_heading_angular_vel=float(max_w),
        max_angular_accel=10.0,
        simulate_ahead_time=1.0,
        rotate_to_goal_heading=False,
        closed_loop=True,
    )


def _planner_plugin_params(nav2_stack):
    if nav2_stack in ("smac_rpp", "smac_rot_rpp", "smac_mppi"):
        return {
            "plugin": "nav2_smac_planner::SmacPlanner2D",
            "tolerance": 0.5,
            "downsample_costmap": False,
            "downsampling_factor": 1,
            "allow_unknown": True,
            "max_iterations": 1000000,
            "max_on_approach_iterations": 1000,
            "max_planning_time": 2.0,
            "cost_travel_multiplier": 2.0,
            "use_final_approach_orientation": False,
            "smoother": {
                "max_iterations": 1000,
                "w_smooth": 0.3,
                "w_data": 0.2,
                "tolerance": 1.0e-10,
                "do_refinement": True,
            },
        }
    if nav2_stack == "theta_rpp":
        return {
            "plugin": "nav2_theta_star_planner::ThetaStarPlanner",
            "how_many_corners": 8,
            "w_euc_cost": 1.0,
            "w_traversal_cost": 2.0,
            "allow_unknown": True,
            "use_final_approach_orientation": False,
        }
    return None


def _configure_costmap(cm, robot_radius, cost_scaling, inflation_radius, virtual, raised_costmap):
    cm["transform_tolerance"] = 0.5
    if robot_radius:
        cm["robot_radius"] = robot_radius
    if cost_scaling is not None:
        cm["inflation_layer"]["cost_scaling_factor"] = cost_scaling
    if inflation_radius is not None:
        if not math.isfinite(inflation_radius) or inflation_radius < cm["robot_radius"]:
            raise ValueError("inflation radius must be finite and at least the robot radius")
        cm["inflation_layer"]["inflation_radius"] = inflation_radius
    if virtual:
        # Bumps on LiDAR-invisible obstacles and the locked room boundary (demo_autopilot.py).
        # Own layer so LiDAR rays through a mirror/glass cannot clear them.
        cm["plugins"] = [pl for pl in cm["plugins"] if pl != "inflation_layer"] + ["virtual_layer", "inflation_layer"]
        cm["virtual_layer"] = {
            "plugin": "nav2_costmap_2d::ObstacleLayer", "enabled": True, "footprint_clearing_enabled": False,
            "observation_sources": "virtual",
            "virtual": {"topic": "/demo/virtual_obstacles", "data_type": "PointCloud2", "marking": True,
                        "clearing": False, "min_obstacle_height": 0.0, "max_obstacle_height": 2.0,
                        "obstacle_max_range": 200.0, "obstacle_min_range": 0.0,
                        "expected_update_rate": 0.0, "observation_persistence": 0.0}}

    if type(raised_costmap) is not bool:
        raise ValueError('raised_costmap must be a boolean')
    if raised_costmap:
        cm['plugins'].insert(cm['plugins'].index('inflation_layer'), 'raised_snapshot')
        cm['raised_snapshot'] = dict(plugin='tb4_raised_snapshot::Layer', enabled=True,
            footprint_clearing_enabled=False, observation_sources='collision_depth',
            collision_depth=dict(topic='/demo/raised_obstacles', data_type='PointCloud2',
                sensor_frame='base_link', marking=True, clearing=False,
                min_obstacle_height=0., max_obstacle_height=2.,
                obstacle_max_range=200.,
                observation_persistence=.8, expected_update_rate=0.))


def _env_float(*names):
    for name in names:
        raw = os.environ.get(name, "").strip()
        if raw:
            return float(raw)
    return None


def _env_bool(name, default=False):
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return bool(default)
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"{name} must be a boolean env flag (0/1/true/false)")


def _resolve_angular_limits(max_w, scan_w=None, *, enforce_env_cap=True):
    mw_env = _env_float("TB4_MAX_W")
    if mw_env is not None:
        if not math.isfinite(mw_env) or (enforce_env_cap and not (0.2 <= mw_env <= 0.85)):
            raise ValueError("TB4_MAX_W must be finite and within 0.2-0.85 rad/s")
        max_w = mw_env
    sw_env = _env_float("TB4_SCAN_W")
    if sw_env is not None:
        scan_w = sw_env
    elif scan_w is None:
        scan_w = max_w
    if not math.isfinite(scan_w) or not (0.15 <= scan_w <= max_w):
        raise ValueError("scan_w must be finite and within 0.15 rad/s and max_w")
    return float(max_w), float(scan_w)


def nav_params(speed, max_w, scan_w=None, virtual=True, robot_radius=DEFAULT_ROBOT_RADIUS, scan_topic="/scan", raised_costmap=False, inflation_radius=DEFAULT_INFLATION_RADIUS, cost_scaling=DEFAULT_COST_SCALING, nav2_stack="default", adaptive_velocity=False, rotate_min_angle=None, c6_rpp_smac_trim=None):
    if nav2_stack not in NAV2_STACKS:
        raise ValueError(f"nav2_stack must be one of {NAV2_STACKS}")
    if type(adaptive_velocity) is not bool:
        raise ValueError("adaptive_velocity must be a boolean")
    use_c6 = _env_bool("TB4_NAV2_C6_RPP_SMAC_TRIM", False) if c6_rpp_smac_trim is None else bool(c6_rpp_smac_trim)
    max_w, scan_w = _resolve_angular_limits(max_w, scan_w)
    if os.environ.get("TB4_COST_SCALING"):
        cost_scaling = float(os.environ["TB4_COST_SCALING"])
    if os.environ.get("TB4_ROBOT_RADIUS") and robot_radius == DEFAULT_ROBOT_RADIUS:
        robot_radius = float(os.environ["TB4_ROBOT_RADIUS"])
    base = yaml.safe_load(NAV_BASE.read_text())
    out = {}
    for name in SERVERS + ["local_costmap", "global_costmap"]:
        out[name] = copy.deepcopy(base[name])

    def params(name):
        node = out[name]
        if name in ("local_costmap", "global_costmap"):
            return node[name]["ros__parameters"]
        return node["ros__parameters"]

    for name in out:
        p = params(name)
        p["use_sim_time"] = False
        p["enable_stamped_cmd_vel"] = True

    c = params("controller_server")
    c["controller_frequency"] = 20.0
    ft_env = _env_float("TB4_FAILURE_TOLERANCE")
    if ft_env is not None:
        if not math.isfinite(ft_env) or ft_env <= 0.0:
            raise ValueError("TB4_FAILURE_TOLERANCE must be finite and positive")
        c["failure_tolerance"] = ft_env
    else:
        c["failure_tolerance"] = 0.5
    c["general_goal_checker"].update(xy_goal_tolerance=GOAL_XY_TOLERANCE, yaw_goal_tolerance=GOAL_YAW_TOLERANCE)
    prog_time = _env_float("TB4_PROGRESS_TIME_ALLOWANCE")
    if prog_time is not None:
        if not math.isfinite(prog_time) or not (5.0 <= prog_time <= 30.0):
            raise ValueError("TB4_PROGRESS_TIME_ALLOWANCE must be finite and within 5.0-30.0")
    else:
        prog_time = 20.0
    c["progress_checker"].update(required_movement_radius=0.08, movement_time_allowance=prog_time)
    rpp = c["FollowPath"]
    rpp.update(
        desired_linear_vel=speed,
        rotate_to_heading_angular_vel=max_w,
        transform_tolerance=0.5,
        regulated_linear_scaling_min_speed=min(0.08, speed * 0.6),
        min_approach_linear_velocity=min(0.05, speed * 0.4),
        # Keep nav2_isaac.yaml's 10.0: RPP clamps angular vel to
        # odom_w +/- max_angular_accel * dt (dt=0.05s); 3.0 caps torque below
        # static caster friction (~0.18 rad/s) and stalls rotation in place.
        # Smoothness is enforced downstream by velocity_smoother (OPEN_LOOP).
        max_angular_accel=10.0,
        allow_reversing=False,
    )
    if adaptive_velocity and nav2_stack != "smac_mppi":
        rot_angle = float(rotate_min_angle) if rotate_min_angle is not None else 0.35
        if not math.isfinite(rot_angle) or not (0.2 <= rot_angle <= 1.57):
            raise ValueError("rotate_min_angle must be within 0.2-1.57 rad")
        rpp.update(
            lookahead_dist=0.55,
            min_lookahead_dist=0.42,
            max_lookahead_dist=0.80,
            approach_velocity_scaling_dist=0.30,
            min_approach_linear_velocity=min(0.14, speed * 0.50),
            regulated_linear_scaling_min_radius=0.55,
            regulated_linear_scaling_min_speed=min(0.14, speed * 0.50),
            rotate_to_heading_min_angle=rot_angle,
            use_cost_regulated_linear_velocity_scaling=True,
            cost_scaling_dist=0.28,
            cost_scaling_gain=0.85,
            inflation_cost_scaling_factor=float(cost_scaling if cost_scaling is not None else DEFAULT_COST_SCALING),
            max_allowed_time_to_collision_up_to_carrot=0.7,
        )
    if nav2_stack != "smac_mppi":
        min_la = _env_float("TB4_MIN_LOOKAHEAD_DIST", "TB4_MIN_LOOKAHEAD")
        if min_la is not None:
            if not math.isfinite(min_la) or min_la <= 0.12:
                raise ValueError("TB4_MIN_LOOKAHEAD_DIST must be finite and > 0.12")
            rpp["min_lookahead_dist"] = min_la
            rpp["max_lookahead_dist"] = max(float(rpp.get("max_lookahead_dist", 0.80)), min_la)
        la_dist = _env_float("TB4_LOOKAHEAD_DIST")
        if la_dist is not None:
            if not math.isfinite(la_dist) or la_dist <= 0.15:
                raise ValueError("TB4_LOOKAHEAD_DIST must be finite and > 0.15")
            rpp["lookahead_dist"] = la_dist
        max_la = _env_float("TB4_MAX_LOOKAHEAD_DIST")
        if max_la is not None:
            cur_min_la = float(rpp.get("min_lookahead_dist", 0.30))
            if not math.isfinite(max_la) or max_la < cur_min_la:
                raise ValueError("TB4_MAX_LOOKAHEAD_DIST must be finite and >= min_lookahead_dist")
            rpp["max_lookahead_dist"] = max_la
        la_time = _env_float("TB4_LOOKAHEAD_TIME")
        if la_time is not None:
            if not math.isfinite(la_time) or not (0.4 <= la_time <= 3.0):
                raise ValueError("TB4_LOOKAHEAD_TIME must be finite and within 0.4-3.0")
            rpp["lookahead_time"] = la_time
        app_dist = _env_float("TB4_APPROACH_SCALING_DIST")
        if app_dist is not None:
            if not math.isfinite(app_dist) or not (0.10 <= app_dist <= 1.0):
                raise ValueError("TB4_APPROACH_SCALING_DIST must be finite and within 0.10-1.0")
            rpp["approach_velocity_scaling_dist"] = app_dist
        reg_rad = _env_float("TB4_REGULATED_MIN_RADIUS")
        if reg_rad is not None:
            if not math.isfinite(reg_rad) or not (0.25 <= reg_rad <= 1.5):
                raise ValueError("TB4_REGULATED_MIN_RADIUS must be finite and within 0.25-1.5")
            rpp["regulated_linear_scaling_min_radius"] = reg_rad
        cs_dist = _env_float("TB4_COST_SCALING_DIST")
        if cs_dist is not None:
            if not math.isfinite(cs_dist) or not (0.20 <= cs_dist <= 0.80):
                raise ValueError("TB4_COST_SCALING_DIST must be finite and within 0.20-0.80")
            rpp["cost_scaling_dist"] = cs_dist
        cs_gain = _env_float("TB4_COST_SCALING_GAIN")
        if cs_gain is not None:
            if not math.isfinite(cs_gain) or not (0.20 <= cs_gain <= 1.0):
                raise ValueError("TB4_COST_SCALING_GAIN must be finite and within 0.20-1.0")
            rpp["cost_scaling_gain"] = cs_gain
        coll_t = _env_float("TB4_COLLISION_TIME")
        if coll_t is not None:
            if not math.isfinite(coll_t) or not (0.35 <= coll_t <= 1.5):
                raise ValueError("TB4_COLLISION_TIME must be finite and within 0.35-1.5")
            rpp["max_allowed_time_to_collision_up_to_carrot"] = coll_t
        min_app = _env_float("TB4_MIN_APPROACH_SPEED")
        if min_app is not None:
            if not math.isfinite(min_app) or min_app <= 0.0:
                raise ValueError("TB4_MIN_APPROACH_SPEED must be finite and positive")
            clamped_min_app = min(min_app, speed)
            rpp["min_approach_linear_velocity"] = clamped_min_app
            rpp["regulated_linear_scaling_min_speed"] = clamped_min_app
        if use_c6:
            c6_rot = float(rotate_min_angle) if (rotate_min_angle is not None and float(rotate_min_angle) >= 0.90) else 0.90
            if not math.isfinite(c6_rot) or not (0.2 <= c6_rot <= 1.57):
                raise ValueError("C6 rotate_to_heading_min_angle must be within 0.2-1.57 rad")
            rpp["rotate_to_heading_min_angle"] = c6_rot
    if nav2_stack == "smac_mppi":
        c["FollowPath"] = _mppi_controller_params(speed, max_w)
        if os.environ.get("TB4_MPPI_COST_WEIGHT") and isinstance(c["FollowPath"].get("CostCritic"), dict):
            c["FollowPath"]["CostCritic"]["cost_weight"] = float(os.environ["TB4_MPPI_COST_WEIGHT"])
        if os.environ.get("TB4_MPPI_CONSIDER_FOOTPRINT") and isinstance(c["FollowPath"].get("CostCritic"), dict):
            c["FollowPath"]["CostCritic"]["consider_footprint"] = os.environ["TB4_MPPI_CONSIDER_FOOTPRINT"].lower() in ("1", "true", "yes")
    elif nav2_stack == "smac_rot_rpp":
        c["FollowPath"].update(_rotation_shim_params(max_w))

    for name in ("local_costmap", "global_costmap"):
        _configure_costmap(params(name), robot_radius, cost_scaling, inflation_radius, virtual, raised_costmap)
    # global_costmap uses SLAM /map (static_layer) + short-range self-clearing obstacle_layer
    # (inf_is_valid + raytrace_max_range > obstacle_max_range prevents persistent interior ghosts
    # while allowing NavFn to route around unmapped table/chair legs near the robot)
    # + virtual_layer + raised_snapshot + inflation_layer.
    gcm = params("global_costmap")
    if "obstacle_layer" in gcm:
        gcm["obstacle_layer"]["footprint_clearing_enabled"] = True
        gcm["obstacle_layer"]["combination_method"] = 1
        gcm["obstacle_layer"]["scan"].update(
            clearing=True,
            marking=True,
            inf_is_valid=True,
            observation_persistence=0.0,
            obstacle_max_range=3.0,
            raytrace_max_range=6.5,
            obstacle_min_range=0.0,
            raytrace_min_range=0.0,
        )
    lcm = params("local_costmap")
    if "voxel_layer" in lcm and "scan" in lcm["voxel_layer"]:
        lcm["voxel_layer"]["scan"].update(
            clearing=True,
            marking=True,
            inf_is_valid=True,
            observation_persistence=0.0,
            obstacle_max_range=3.5,
            raytrace_max_range=6.5,
        )

    if scan_topic == "/demo/scan_walled":
        # The studio registration node republishes every SLAM grid, even before lock.
        cm = params("global_costmap")
        cm["static_layer"]["map_topic"] = "/demo/route_cost_map"
        cm["trinary_costmap"] = False

    planner = params("planner_server")
    # Goals from osp_tb4/core.py are already confined to the observed safe_grid
    # component; allow_unknown=True matches nav2_isaac.yaml so the few cells
    # directly under the robot's lidar blind spot do not block departure plans.
    plugin_cfg = _planner_plugin_params(nav2_stack)
    if plugin_cfg is not None:
        if os.environ.get("TB4_SMAC_COST_MULT") and "cost_travel_multiplier" in plugin_cfg:
            plugin_cfg["cost_travel_multiplier"] = float(os.environ["TB4_SMAC_COST_MULT"])
        if use_c6 and isinstance(plugin_cfg.get("smoother"), dict):
            plugin_cfg["smoother"]["max_iterations"] = 200
            plugin_cfg["smoother"]["tolerance"] = 1.0e-4
        planner["GridBased"] = plugin_cfg
    else:
        planner["GridBased"].update(tolerance=0.5, allow_unknown=True, use_astar=True)

    b = params("behavior_server")
    b["behavior_plugins"] = ["spin", "wait"]
    for key in ("backup", "drive_on_heading", "assisted_teleop"):
        b.pop(key, None)
    # Spin (scan) speed is separate from RPP rotate-to-heading: the camera runs
    # at ~6 fps on the robot and 0.7 rad/s smears small ArUco markers.
    scan_fast_turn = _env_bool("TB4_SCAN_FAST_TURN", False)
    beh_min_rot = min(0.30 if scan_fast_turn else (0.22 if scan_w > 0.35 else 0.15), scan_w)
    beh_acc_lim = 3.0 if scan_fast_turn else (2.2 if scan_w > 0.35 else 1.5)
    b.update(transform_tolerance=0.5, simulate_ahead_time=0.5, max_rotational_vel=scan_w,
             min_rotational_vel=beh_min_rot,
             rotational_acc_lim=beh_acc_lim)
    beh_hz = _env_float("TB4_BEHAVIOR_CYCLE_HZ")
    if beh_hz is not None:
        if not math.isfinite(beh_hz) or not (5.0 <= beh_hz <= 50.0):
            raise ValueError("TB4_BEHAVIOR_CYCLE_HZ must be finite and within 5.0-50.0")
        b["cycle_frequency"] = float(beh_hz)

    bt = params("bt_navigator")
    # The 20 ms default timed out while FollowPath was accepted later, leaving
    # the controller running after NavigateToPose aborted on a loaded VM.
    bt["default_server_timeout"] = 2000
    bt["navigators"] = ["navigate_to_pose"]
    bt.pop("navigate_through_poses", None)
    bt["default_nav_to_pose_bt_xml"] = str(HERE / "navigate_no_backup.xml")

    v = params("velocity_smoother")
    w_acc = 2.2 if max_w > 0.45 else (1.8 if adaptive_velocity else 1.5)
    # Keep C's acceleration limit when testing the higher rot080 speed cap.
    if os.environ.get("TB4_ROT080_KEEP_C_ACCEL") == "1":
        w_acc = min(w_acc, 1.8)
    lin_acc = (0.35 if speed <= 0.25 else 0.65) if adaptive_velocity else (0.25 if speed <= 0.25 else 0.45)
    lin_dec = (-0.6 if speed <= 0.25 else -0.95) if adaptive_velocity else (-0.5 if speed <= 0.25 else -0.9)
    vel_timeout = _env_float("TB4_VELOCITY_TIMEOUT")
    if vel_timeout is not None:
        if not math.isfinite(vel_timeout) or not (0.05 <= vel_timeout <= 2.0):
            raise ValueError("TB4_VELOCITY_TIMEOUT must be finite and within 0.05-2.0")
    else:
        vel_timeout = 0.5
    v.update(
        max_velocity=[speed, 0.0, max_w],
        min_velocity=[0.0, 0.0, -max_w],
        max_accel=[lin_acc, 0.0, w_acc],
        max_decel=[lin_dec, 0.0, -w_acc],
        velocity_timeout=float(vel_timeout),
        scale_velocities=False,
    )

    if scan_topic != "/scan":
        # Development people-wall emulation (glass_scan_wall.py): the costmaps read the scan
        # with the mirror/glass wall inserted.
        for name in ("local_costmap", "global_costmap"):
            _retopic(out[name], "/scan", scan_topic)
    return out


def transit_replan_mode(clutter_navigation):
    mode = os.environ.get("TB4_TRANSIT_REPLAN", "periodic")
    if mode not in ("periodic", "valid-path"):
        raise ValueError("TB4_TRANSIT_REPLAN must be periodic or valid-path")
    if mode == "valid-path" and clutter_navigation is not True:
        raise ValueError("TB4_TRANSIT_REPLAN=valid-path requires a profile with clutter_navigation")
    return mode


def prepare_transit(directory, nav_yaml, inspection_tree, prefer_unvisited=False, replan="periodic",
                    transit_xy_tolerance=None, *, nflb_goal_checker=None,
                    nflb_xy_tolerance=None, nflb_yaw_tolerance=None):
    """Give a plain frontier leg its own arrival heading tolerance (and optionally an NFLB-only checker)."""
    import xml.etree.ElementTree as ET

    config = yaml.safe_load(Path(nav_yaml).read_text())
    if prefer_unvisited:
        cm = config['global_costmap']['global_costmap']['ros__parameters']
        cm['static_layer']['map_topic'] = '/demo/exploration_cost_map'
        cm['trinary_costmap'] = False
    controller = config['controller_server']['ros__parameters']
    if 'transit_goal_checker' not in controller['goal_checker_plugins']:
        controller['goal_checker_plugins'].append('transit_goal_checker')
    controller['transit_goal_checker'] = dict(controller['general_goal_checker'],
                                             yaw_goal_tolerance=3.15)
    if transit_xy_tolerance is not None:
        tol = float(transit_xy_tolerance)
        if not math.isfinite(tol) or tol <= 0:
            raise ValueError("transit_xy_tolerance must be finite and positive")
        rpp_cfg = controller.get('FollowPath') or {}
        if rpp_cfg.get('use_rotate_to_heading', False):
            min_la = float(rpp_cfg.get('min_lookahead_dist', rpp_cfg.get('lookahead_dist', 0.30)))
            if tol > min_la - 0.12 + 1e-9:
                raise ValueError(
                    f"transit_xy_tolerance ({tol}) must be <= min_lookahead_dist - 0.12 ({min_la - 0.12:.2f})"
                )
        controller['transit_goal_checker']['xy_goal_tolerance'] = tol
        controller['transit_goal_checker']['stateful'] = False

    use_nflb_gc = (
        _env_bool("TB4_NFLB_GOAL_CHECKER", False)
        if nflb_goal_checker is None
        else bool(nflb_goal_checker)
    )
    if use_nflb_gc:
        nflb_xy_env = _env_float("TB4_NFLB_XY_TOL")
        nflb_xy = float(nflb_xy_tolerance) if nflb_xy_tolerance is not None else (float(nflb_xy_env) if nflb_xy_env is not None else 0.22)
        if not math.isfinite(nflb_xy) or nflb_xy <= 0.0:
            raise ValueError("nflb_xy_tolerance must be finite and positive")
        rpp_cfg = controller.get('FollowPath') or {}
        if rpp_cfg.get('use_rotate_to_heading', False):
            min_la = float(rpp_cfg.get('min_lookahead_dist', rpp_cfg.get('lookahead_dist', 0.30)))
            if nflb_xy > min_la - 0.12 + 1e-9:
                raise ValueError(
                    f"nflb_xy_tolerance ({nflb_xy}) must be <= min_lookahead_dist - 0.12 ({min_la - 0.12:.2f})"
                )
        nflb_yaw_env = _env_float("TB4_NFLB_YAW_TOL")
        nflb_yaw = (
            float(nflb_yaw_tolerance)
            if nflb_yaw_tolerance is not None
            else (
                float(nflb_yaw_env)
                if nflb_yaw_env is not None
                else float(controller['general_goal_checker'].get('yaw_goal_tolerance', GOAL_YAW_TOLERANCE))
            )
        )
        if not math.isfinite(nflb_yaw) or not (0.0 < nflb_yaw <= math.pi + 1e-6):
            raise ValueError("nflb_yaw_tolerance must be finite and within (0, pi]")
        if 'nflb_goal_checker' not in controller['goal_checker_plugins']:
            controller['goal_checker_plugins'].append('nflb_goal_checker')
        controller['nflb_goal_checker'] = dict(
            controller['general_goal_checker'],
            xy_goal_tolerance=float(nflb_xy),
            yaw_goal_tolerance=float(nflb_yaw),
            stateful=False,
        )

    def _build_bt_tree(goal_checker_id):
        bt = ET.parse(inspection_tree)
        flw, = bt.findall('.//FollowPath')
        flw.set('goal_checker_id', goal_checker_id)
        if replan == "valid-path":
            # Check at the existing cadence. Refresh periodically for cost changes
            # that do not invalidate a route, such as updated visit penalties.
            expiry_s = _env_float("TB4_TRANSIT_REPLAN_EXPIRY_S")
            if expiry_s is not None:
                if not math.isfinite(expiry_s) or not (1.0 <= expiry_s <= 60.0):
                    raise ValueError("TB4_TRANSIT_REPLAN_EXPIRY_S must be finite and within 1.0-60.0")
            else:
                expiry_s = 10.0
            rate, = bt.findall(".//RateController")
            planner, = list(rate)
            rate.remove(planner)
            fallback = ET.SubElement(rate, "Fallback", name="PlanOrKeepCurrentPath")
            check = ET.SubElement(fallback, "ReactiveSequence", name="CanReusePath")
            expiry = ET.SubElement(check, "Inverter")
            ET.SubElement(expiry, "PathExpiringTimer", seconds=f"{expiry_s:.1f}", path="{path}")
            goal = ET.SubElement(check, "Inverter")
            ET.SubElement(goal, "GlobalUpdatedGoal")
            ET.SubElement(check, "IsPathValid", path="{path}")
            fallback.append(planner)
        bt_wait = _env_float("TB4_BT_WAIT_S")
        if bt_wait is not None:
            if not math.isfinite(bt_wait) or not (0.1 <= bt_wait <= 5.0):
                raise ValueError("TB4_BT_WAIT_S must be finite and within 0.1-5.0")
            for wait_node in bt.findall(".//Wait"):
                wait_node.set("wait_duration", f"{bt_wait:g}")
        bt_retries_raw = os.environ.get("TB4_BT_RETRIES", "").strip()
        if bt_retries_raw:
            try:
                bt_retries = int(bt_retries_raw)
            except ValueError as exc:
                raise ValueError("TB4_BT_RETRIES must be an integer") from exc
            if not (0 <= bt_retries <= 5):
                raise ValueError("TB4_BT_RETRIES must be within 0-5")
            for rec_node in bt.findall(".//RecoveryNode"):
                rec_node.set("number_of_retries", str(bt_retries))
        return bt

    tree = _build_bt_tree('transit_goal_checker')
    path = directory / 'navigate_transit.xml'
    tree.write(path, encoding='utf-8')
    if use_nflb_gc:
        nflb_tree = _build_bt_tree('nflb_goal_checker')
        nflb_tree.write(directory / 'navigate_nflb.xml', encoding='utf-8')
    params = directory / 'nav2_clutter.yaml'
    params.write_text(yaml.safe_dump(config, sort_keys=False))
    return str(params), str(path)


def _parse_slam_override(env_name, *, kind="float", min_val=0.0, max_val=None, min_inclusive=False):
    raw = os.environ.get(env_name, "").strip()
    if not raw:
        return None
    if kind == "int":
        try:
            val = int(raw)
        except ValueError as exc:
            raise ValueError(f"{env_name} must be an integer") from exc
    else:
        val = float(raw)
        if not math.isfinite(val):
            raise ValueError(f"{env_name} must be finite")
    too_low = (val < min_val) if min_inclusive else (val <= min_val)
    if too_low or (max_val is not None and val > max_val):
        op = ">=" if min_inclusive else ">"
        bound = f"{min_val} <= v <= {max_val}" if min_inclusive and max_val is not None else (
            f"{min_val} < v <= {max_val}" if max_val is not None else f"{op} {min_val}"
        )
        raise ValueError(f"{env_name} must satisfy {bound}")
    return val


def slam_params(scan_topic="/scan"):
    # SLAM always reads the raw /scan (or cable-filtered scan when wired), also with the development scan wall:
    # a wall drawn from the pose estimate cannot correct that estimate, and with a lagging transform it dragged
    # SLAM off by 2.9-9.5 m in SIL (practice mode, start D). Costmaps / collision monitor use --scan-topic.
    cfg = yaml.safe_load(SLAM_BASE.read_text())
    ros_params = cfg["slam_toolbox"]["ros__parameters"]
    if scan_topic and scan_topic != "/scan":
        ros_params["scan_topic"] = scan_topic
    for env_name, param_key, spec in (
        ("TB4_SLAM_ANGLE_VAR", "angle_variance_penalty", {}),
        ("TB4_SLAM_DIST_VAR", "distance_variance_penalty", {}),
        ("TB4_SLAM_FINE_ANGLE_STEP", "fine_search_angle_offset", {}),
        ("TB4_SLAM_MIN_ANGLE_PEN", "minimum_angle_penalty", {"max_val": 1.0}),
        ("TB4_SLAM_MIN_DIST_PEN", "minimum_distance_penalty", {"max_val": 1.0}),
        ("TB4_SLAM_LOOP_MAX_DIST", "loop_search_maximum_distance", {}),
        ("TB4_SLAM_LOOP_MIN_CHAIN", "loop_match_minimum_chain_size", {"kind": "int", "min_val": 1, "min_inclusive": True}),
        ("TB4_SLAM_LOOP_RESP_COARSE", "loop_match_minimum_response_coarse", {"max_val": 1.0}),
        ("TB4_SLAM_LOOP_RESP_FINE", "loop_match_minimum_response_fine", {"max_val": 1.0}),
        ("TB4_SLAM_MIN_TRAVEL_DIST", "minimum_travel_distance", {}),
        ("TB4_SLAM_MIN_TRAVEL_HEADING", "minimum_travel_heading", {}),
        ("TB4_SLAM_CORR_SPACE_DIM", "correlation_search_space_dimension", {}),
        ("TB4_SLAM_COARSE_ANGLE_OFFSET", "coarse_search_angle_offset", {}),
        ("TB4_SLAM_COARSE_ANGLE_RES", "coarse_angle_resolution", {}),
    ):
        val = _parse_slam_override(env_name, **spec)
        if val is not None:
            ros_params[param_key] = val
    return cfg


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--speed", type=float, default=0.30)
    ap.add_argument("--max-w", type=float, default=0.5)
    ap.add_argument("--scan-w", type=float, default=None, help="Spin (scan) rad/s; default = --max-w")
    ap.add_argument("--no-virtual-obstacles", action="store_true")
    ap.add_argument("--robot-radius", type=float,
                    default=float(os.environ["TB4_ROBOT_RADIUS"]) if os.environ.get("TB4_ROBOT_RADIUS") else DEFAULT_ROBOT_RADIUS,
                    help=f"costmap robot_radius (default {DEFAULT_ROBOT_RADIUS}; base yaml 0.23)")
    ap.add_argument("--scan-topic", default="/scan",
                    help="LaserScan for costmaps/collision monitor (dev: /demo/scan_walled); SLAM keeps /scan")
    ap.add_argument("--slam-scan-topic", default="/scan",
                    help="LaserScan for slam_toolbox (default /scan; wired: /demo/scan_filtered)")
    ap.add_argument('--create3-full-speed', action='store_true')
    ap.add_argument('--accept-no-cliff-safety', action='store_true')
    ap.add_argument('--nav2-stack', default=None, choices=NAV2_STACKS)
    ap.add_argument('--adaptive-velocity', action='store_true')
    a = ap.parse_args()
    stack = a.nav2_stack if a.nav2_stack is not None else nav2_stack_mode()
    adaptive_velocity = a.adaptive_velocity or os.environ.get("TB4_ADAPTIVE_VELOCITY") == "1"
    rot_env = os.environ.get("TB4_ROTATE_MIN_ANGLE", "").strip()
    rotate_min_angle = float(rot_env) if rot_env else None
    if a.create3_full_speed != a.accept_no_cliff_safety:
        ap.error('full speed requires both --create3-full-speed and --accept-no-cliff-safety')
    cap = 0.46 if a.create3_full_speed else 0.306
    try:
        a.max_w, a.scan_w = _resolve_angular_limits(a.max_w, a.scan_w)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    if not 0.05 <= a.speed <= cap:
        raise SystemExit(f"speed must be within 0.05-{cap} m/s")
    if not 0.2 <= a.max_w <= 1.0:
        raise SystemExit("max-w must be within 0.2-1.0 rad/s")
    a.out.mkdir(parents=True, exist_ok=True)
    inflation_radius = float(os.environ["TB4_INFLATION_RADIUS"]) if os.environ.get("TB4_INFLATION_RADIUS") else DEFAULT_INFLATION_RADIUS
    (a.out / "nav2_demo.yaml").write_text(yaml.safe_dump(nav_params(a.speed, a.max_w, a.scan_w, not a.no_virtual_obstacles,
                                                                   a.robot_radius, a.scan_topic, json.loads(os.environ.get("TB4_AUTOPILOT_PARAMS") or "{}").get("raised_costmap", False), inflation_radius, nav2_stack=stack, adaptive_velocity=adaptive_velocity, rotate_min_angle=rotate_min_angle), sort_keys=False))
    (a.out / "slam_demo.yaml").write_text(yaml.safe_dump(slam_params(a.slam_scan_topic), sort_keys=False))
    (a.out / "params_meta.json").write_text(json.dumps(
        dict(create3_full_speed=a.create3_full_speed, speed=a.speed, max_w=a.max_w, scan_w=a.scan_w, virtual=not a.no_virtual_obstacles,
             robot_radius=a.robot_radius, inflation_radius=inflation_radius, scan_topic=a.scan_topic, slam_scan_topic=a.slam_scan_topic,
             nav2_stack=stack, nav_base=NAV_BASE.name, slam_base=SLAM_BASE.name,
             nflb_goal_checker=_env_bool("TB4_NFLB_GOAL_CHECKER", False),
             velocity_timeout=_env_float("TB4_VELOCITY_TIMEOUT") or 0.5,
             behavior_cycle_hz=_env_float("TB4_BEHAVIOR_CYCLE_HZ") or 10.0,
             scan_fast_turn=_env_bool("TB4_SCAN_FAST_TURN", False),
             c6_rpp_smac_trim=_env_bool("TB4_NAV2_C6_RPP_SMAC_TRIM", False)), indent=2))
    print(a.out / "nav2_demo.yaml")


if __name__ == "__main__":
    main()
