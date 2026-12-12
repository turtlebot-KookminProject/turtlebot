"""Integration tests verifying W1 (planner/tail-search/scan) and W2 (Nav2/BT/recovery) are active together."""

import json
import os
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest.mock import patch

try:
    import yaml
    HAS_YAML = True
except ImportError:
    HAS_YAML = False

try:
    import rclpy
    from rclpy.parameter import Parameter
    from sensor_msgs.msg import CameraInfo
    from demo_autopilot import DemoAutopilot
    HAS_ROS = True
except ImportError:
    HAS_ROS = False

import make_params
import retrace
import sweep_planner as sweep


DEMO_DIR = Path(__file__).resolve().parent


def _load_combo_arm():
    for rel in ("../../../arms_hc_combo.json", "../../../../candidates/arms_hc_combo.json"):
        p = (DEMO_DIR / rel).resolve()
        if p.is_file():
            return json.loads(p.read_text(encoding="utf-8"))[0]
    env_p = os.environ.get("TB4_COMBO_ARMS_JSON", "")
    if env_p and Path(env_p).is_file():
        return json.loads(Path(env_p).read_text(encoding="utf-8"))[0]
    return None


class ComboW1W2ConfigTests(unittest.TestCase):
    def test_arms_hc_combo_has_both_w1_and_w2_settings(self):
        arm = _load_combo_arm()
        if arm is None:
            self.skipTest("arms_hc_combo.json not adjacent to candidate checkout")
        ovr = arm["overrides"]
        env = arm["extra_env"]
        # W1 v4/v11a features (hub set-cover + minimal-arc sweep + 3D occlusion Gap A/B + v11a EE band & M2 hygiene)
        self.assertAlmostEqual(ovr["seen_size_m"], 0.092, places=4)
        self.assertEqual(ovr["seen_min_distance"], 0.85)
        self.assertEqual(ovr["novel_min_distance"], 0.85)
        self.assertTrue(ovr["seen_face_exact_self"])
        self.assertEqual(ovr["seen_max_incidence_deg"], 45.0)
        self.assertAlmostEqual(ovr["seen_unknown_normal_cos"], 0.7071, places=4)
        self.assertTrue(ovr["seen_hybrid_normal"])
        self.assertTrue(ovr["compact_lookback_enabled"])
        self.assertTrue(ovr["compact_lookback_turn_all_phases"])
        self.assertFalse(ovr["compact_lookback_only_last_marker"])
        self.assertAlmostEqual(ovr["compact_lookback_max_detour_m"], 1.8, places=3)
        self.assertEqual(ovr["compact_lookback_max_nav"], 8)
        self.assertEqual(ovr["compact_lookback_max_turns"], 12)
        self.assertEqual(ovr["compact_lookback_min_face_cells"], 3)
        self.assertEqual(ovr["compact_lookback_min_host_cells"], 6)
        self.assertAlmostEqual(ovr["compact_lookback_min_host_span_m"], 0.20, places=3)
        self.assertAlmostEqual(ovr["compact_lookback_nav_after_s"], 180.0, places=2)
        self.assertEqual(ovr["compact_lookback_nav_after_confirmed"], 2)
        self.assertEqual(ovr["compact_lookback_nav_gate_mode"], "and")
        self.assertTrue(ovr["compact_lookback_retire_failed_turn"])
        self.assertAlmostEqual(ovr["compact_lookback_turn_cooldown_s"], 25.0, places=2)
        self.assertTrue(ovr["seen_height_gate_enabled"])
        self.assertTrue(ovr["strike_occlusion_guard_enabled"])
        self.assertEqual(ovr["strike_max_range_m"], 2.15)
        self.assertEqual(ovr["strike_min_bearing_sep_deg"], 25.0)
        self.assertFalse(ovr["structure_views_enabled"])
        self.assertEqual(ovr["end_strip_soft_weight"], 0.5)
        self.assertTrue(ovr["end_strip_unlock_on_last_marker"])
        self.assertTrue(ovr["frontier_tsp_interior_first"])
        self.assertTrue(ovr["tiered_switch_on_last_marker"])
        self.assertEqual(ovr["tsp_hysteresis_s"], 2.5)
        self.assertEqual(ovr["frontier_tsp_hysteresis_s"], 0.0)
        self.assertFalse(ovr["tail_search_mode"])
        self.assertEqual(ovr["global_view_late_after_s"], 90.0)
        self.assertEqual(ovr["global_view_late_interleave_cooldown_s"], 18.0)
        self.assertEqual(ovr["global_view_late_interleave_min_streak"], 0)
        self.assertEqual(ovr["global_view_late_interleave_min_gain"], 12)
        self.assertFalse(ovr["global_view_cooldown_from_completion"])
        self.assertEqual(ovr["global_view_max_consecutive"], 2)
        self.assertTrue(ovr["tier1_match_camera_range"])
        self.assertTrue(ovr["frontier_cleared_prefilter"])
        self.assertTrue(ovr["frontier_streak_rollback"])
        self.assertAlmostEqual(ovr["compact_lookback_in_place_min_m"], 0.60, places=3)
        self.assertAlmostEqual(ovr["compact_lookback_close_miss_cooldown_s"], 25.0, places=2)
        self.assertTrue(ovr["compact_lookback_host_conn4"])
        self.assertTrue(ovr["compact_lookback_skip_confirmed_hosts"])
        self.assertAlmostEqual(ovr["compact_lookback_confirmed_face_radius_m"], 0.60, places=2)
        self.assertTrue(ovr["raised_costmap_pin_enabled"])
        self.assertAlmostEqual(ovr["raised_costmap_ttl_s"], 30.0, places=2)
        self.assertAlmostEqual(ovr["raised_costmap_pin_radius_m"], 1.5, places=2)
        self.assertAlmostEqual(ovr["raised_costmap_pin_max_ttl_s"], 120.0, places=2)
        self.assertEqual(ovr["raised_costmap_max_cells"], 4000)
        self.assertTrue(ovr["ghost_track_confirm_guard"])
        self.assertEqual(ovr["ghost_track_min_obs"], 2)
        self.assertAlmostEqual(ovr["ghost_track_min_range_m"], 3.5, places=2)
        self.assertAlmostEqual(ovr["ghost_track_confirmed_radius_m"], 1.0, places=2)
        self.assertAlmostEqual(ovr["ghost_track_defer_max_s"], 45.0, places=2)
        self.assertTrue(ovr["nav_timeout_from_plan"])
        self.assertTrue(ovr["surface_route_skip_late_zero_match"])
        self.assertTrue(ovr["confirm_close_gate"])
        self.assertTrue(ovr["cancel_approach_on_confirm"])
        self.assertAlmostEqual(ovr["cancel_approach_max_dist_m"], 1.70, places=2)
        self.assertAlmostEqual(ovr["cancel_approach_still_hold_s"], 0.5, places=2)
        self.assertAlmostEqual(ovr["cancel_approach_final_refine_dist_m"], 1.65, places=2)
        self.assertTrue(ovr["track_odom_reanchor"])
        self.assertTrue(ovr["nflb_enabled"])
        self.assertAlmostEqual(ovr["nflb_after_s"], 240.0, places=2)
        self.assertTrue(ovr["nflb_cancel_on_raised"])
        self.assertAlmostEqual(ovr["nflb_any_confirmed_after_s"], 300.0, places=2)
        self.assertTrue(ovr["nflb_tour_commit_enabled"])
        self.assertAlmostEqual(ovr["nflb_full_replan_min_s"], 90.0, places=2)
        self.assertAlmostEqual(ovr["nflb_full_replan_growth_frac"], 0.30, places=2)
        self.assertEqual(ovr["nflb_min_new_patches_replan"], 6)
        self.assertEqual(ovr["nflb_replan_stable_checks"], 2)
        self.assertTrue(ovr["nflb_budget_aware"])
        self.assertAlmostEqual(ovr["nflb_stop_fixed_s"], 10.0, places=2)
        self.assertAlmostEqual(ovr["nflb_travel_s_per_m"], 3.5, places=2)
        self.assertAlmostEqual(ovr["nflb_budget_reserve_s"], 10.0, places=2)
        self.assertTrue(ovr["nflb_patch_weighting_enabled"])
        self.assertTrue(ovr["nflb_heading_set_cover_enabled"])
        self.assertTrue(ovr["nflb_obs_vfov_envelope_enabled"])
        self.assertAlmostEqual(ovr["nflb_obs_marker_z_min_m"], 0.025, places=3)
        self.assertAlmostEqual(ovr["nflb_obs_marker_z_max_m"], 0.40, places=3)
        self.assertAlmostEqual(ovr["nflb_obs_min_range_m"], 0.25, places=3)
        self.assertAlmostEqual(ovr["nflb_obs_max_incidence_deg"], 60.0, places=2)
        self.assertTrue(ovr["nflb_tier2_in_tail_enabled"])
        self.assertTrue(ovr["nflb_latency_order_enabled"])
        self.assertEqual(ovr["global_view_far_frontier_dist_m"], 0.0)
        self.assertEqual(ovr["global_view_far_frontier_joint_m"], 10.0)
        self.assertEqual(ovr["global_view_far_frontier_max_count"], 2)
        self.assertEqual(ovr["global_view_far_frontier_gain"], 28.0)
        self.assertEqual(ovr["global_view_far_frontier_min_progress_m"], 1.0)
        self.assertEqual(ovr["global_view_far_frontier_max_detour_ratio"], 1.25)
        self.assertEqual(ovr["global_view_far_frontier_min_gain"], 12)
        self.assertEqual(ovr["global_view_tsp_min_sep_m"], 2.1)
        self.assertEqual(ovr["global_view_tsp_max_k"], 10)
        self.assertEqual(ovr["global_view_unvisited_boost"], 2.5)
        self.assertTrue(ovr["global_view_hub_cover"])
        self.assertTrue(ovr["global_view_hub_ml_tsp"])
        self.assertEqual(ovr["global_view_hub_sep_los_m"], 2.1)
        self.assertEqual(ovr["global_view_hub_sep_wall_m"], 0.80)
        self.assertTrue(ovr["minimal_arc_scan_enabled"])
        self.assertEqual(ovr["scan_secondary_min_rays"], 2)
        self.assertEqual(ovr["coverage_drive_by_min_rays"], 3)
        self.assertEqual(ovr["explore_drive_by_min_rays"], 8)
        self.assertAlmostEqual(ovr["arrival_face_max_turn_s"], 5.0, places=2)
        self.assertAlmostEqual(ovr["arrival_face_turn_overhead_s"], 1.2, places=2)
        self.assertTrue(ovr["scan_order_optimal"])
        self.assertEqual(ovr["scan_step"], 1.05)
        self.assertEqual(ovr["scan_dwell"], 0.5)
        self.assertFalse(ovr["outline_tail_interleave"])
        self.assertTrue(ovr["outline_skip_seen_visibility"])
        self.assertEqual(ovr["outline_phase2_cooldown_s"], 45.0)
        self.assertEqual(ovr["optical_leg_mode"], "coverage_frontiers")
        self.assertEqual(ovr["frontier_arrival_component"], "off")
        # W2 v2/v3 features
        self.assertTrue(ovr["recovery_escape_v2"])
        self.assertTrue(ovr["recovery_escape_v3"])
        self.assertEqual(ovr["recovery_reverse_speed"], 0.06)
        self.assertEqual(ovr["recovery_start_blocked_min_m"], 0.55)
        self.assertTrue(ovr["recovery_position_only_retrace"])
        self.assertEqual(ovr["progress_strict_recede_m"], 0.5)
        self.assertEqual(ovr["idle_relax_preserve_s"], 180.0)
        self.assertTrue(ovr["transit_allow_checked"])
        self.assertEqual(ovr["nav_timeout_min_s"], 24.0)
        self.assertEqual(ovr["nav_timeout_speed_mps"], 0.18)
        self.assertTrue(ovr["goal_clearance_quantization_pad"])
        self.assertEqual(ovr["approach_goal_clearance"], 0.36)
        self.assertEqual(ovr["frontier_goal_clearance"], 0.34)
        self.assertTrue(ovr["approach_confirm_range_cap"])
        self.assertAlmostEqual(ovr["approach_confirm_margin_m"], 0.14, places=3)
        self.assertTrue(ovr["approach_bearing_cycle"])
        self.assertTrue(ovr["safe_grid_main_component_guard"])
        self.assertEqual(ovr["goal_prefilter"], "all")
        self.assertTrue(ovr["frontier_goal_mask_clearance"])
        self.assertTrue(ovr["frontier_through_passage_allow"])
        self.assertAlmostEqual(ovr["frontier_through_passage_min_clearance"], 0.31, places=3)
        self.assertEqual(ovr["frontier_through_passage_min_unknown_cells"], 10)
        self.assertTrue(ovr["frontier_cleared_preempt"])
        self.assertAlmostEqual(ovr["frontier_cleared_radius_m"], 1.3, places=3)
        self.assertEqual(ovr["frontier_cleared_max_unknown"], 6)
        self.assertAlmostEqual(ovr["frontier_cleared_min_dist_m"], 0.6, places=3)
        self.assertEqual(env["TB4_TRANSIT_REPLAN"], "valid-path")
        self.assertEqual(env["TB4_MIN_LOOKAHEAD_DIST"], "0.35")
        self.assertEqual(env["TB4_LOOKAHEAD_DIST"], "0.44")
        self.assertEqual(env["TB4_ROTATE_MIN_ANGLE"], "0.65")
        self.assertEqual(env["TB4_MIN_APPROACH_SPEED"], "0.20")
        self.assertEqual(env["TB4_NFLB_GOAL_CHECKER"], "1")
        self.assertEqual(env["TB4_NFLB_XY_TOL"], "0.22")
        self.assertNotIn("TB4_NFLB_YAW_TOL", env)
        self.assertNotIn("TB4_VELOCITY_TIMEOUT", env)
        self.assertEqual(env["TB4_BEHAVIOR_CYCLE_HZ"], "20.0")
        self.assertEqual(env["TB4_SCAN_FAST_TURN"], "0")
        self.assertEqual(env["TB4_NAV2_C6_RPP_SMAC_TRIM"], "0")
        self.assertAlmostEqual(float(arm["max_w"]), 0.73, places=3)
        self.assertAlmostEqual(float(arm["scan_w"]), 0.53, places=3)
        self.assertTrue(ovr["nflb_goal_checker_enabled"])
        self.assertFalse(ovr["nflb_settled_arrival_enabled"])
        self.assertTrue(ovr["nflb_yaw_departure_opt_enabled"])
        self.assertFalse(ovr["nflb_fast_scan_turn_enabled"])
        self.assertFalse(ovr["nflb_still_gated_dwell_enabled"])
        self.assertFalse(ovr["nflb_precompute_next_enabled"])
        self.assertFalse(ovr["nflb_odom_skew_tolerant_enabled"])
        self.assertFalse(ovr["nflb_stall_gap_tol_enabled"])
        self.assertAlmostEqual(float(ovr["nflb_near_nav_occ_max_m"]), 0.85, places=3)
        self.assertAlmostEqual(float(ovr["nflb_near_nav_unk_max_m"]), 0.55, places=3)
        self.assertTrue(ovr["nflb_recessed_pocket_promote_enabled"])
        self.assertAlmostEqual(float(ovr["nflb_recessed_pocket_dn_thresh_m"]), 0.50, places=3)
        self.assertNotIn("nflb_near_nav_m", ovr)
        self.assertNotIn("nflb_promote_recessed_walls", ovr)
        self.assertEqual(env["TB4_ARUCO_TF_TIMEOUT_S"], "0.15")
        self.assertEqual(env["TB4_REGULATED_MIN_RADIUS"], "0.55")
        self.assertEqual(env["TB4_COST_SCALING_DIST"], "0.36")
        self.assertEqual(env["TB4_COST_SCALING_GAIN"], "0.75")
        self.assertEqual(env["TB4_COLLISION_TIME"], "0.70")
        self.assertEqual(env["TB4_ROBOT_RADIUS"], "0.245")
        self.assertEqual(env["TB4_INFLATION_RADIUS"], "0.45")
        self.assertEqual(env["TB4_EXPOSURE_TIMING"], "correct")
        # W3 Eagle-Eye ported; flag must be explicit ("0" or "1") in extra_env, not in overrides
        self.assertIn(env["TB4_EAGLE_EYE_NANO"], ("0", "1"))
        self.assertNotIn("eagle_eye", ovr)

    @unittest.skipUnless(HAS_YAML, "PyYAML required")
    def test_combo_make_params_and_pure_helpers_work_together(self):
        arm = _load_combo_arm()
        env = arm["extra_env"] if arm is not None else {
            "TB4_NAV2_STACK": "smac_rpp",
            "TB4_ROBOT_RADIUS": "0.245",
            "TB4_INFLATION_RADIUS": "0.45",
            "TB4_COST_SCALING": "3.1",
            "TB4_SMAC_COST_MULT": "3.5",
            "TB4_ADAPTIVE_VELOCITY": "1",
            "TB4_TRANSIT_REPLAN": "valid-path",
            "TB4_TRANSIT_REPLAN_EXPIRY_S": "15.0",
            "TB4_BT_WAIT_S": "0.35",
            "TB4_BT_RETRIES": "1",
            "TB4_TRANSIT_XY_TOL": "0.23",
            "TB4_MIN_LOOKAHEAD_DIST": "0.35",
            "TB4_LOOKAHEAD_DIST": "0.44",
            "TB4_MAX_LOOKAHEAD_DIST": "0.70",
            "TB4_LOOKAHEAD_TIME": "1.25",
            "TB4_ROTATE_MIN_ANGLE": "0.65",
            "TB4_MIN_APPROACH_SPEED": "0.20",
            "TB4_NFLB_GOAL_CHECKER": "1",
            "TB4_NFLB_XY_TOL": "0.22",
            "TB4_BEHAVIOR_CYCLE_HZ": "20.0",
            "TB4_SCAN_FAST_TURN": "0",
            "TB4_NAV2_C6_RPP_SMAC_TRIM": "0",
            "TB4_APPROACH_SCALING_DIST": "0.22",
            "TB4_REGULATED_MIN_RADIUS": "0.55",
            "TB4_COST_SCALING_DIST": "0.36",
            "TB4_COST_SCALING_GAIN": "0.75",
            "TB4_COLLISION_TIME": "0.70",
            "TB4_PROGRESS_TIME_ALLOWANCE": "12.0",
            "TB4_FAILURE_TOLERANCE": "0.45",
        }
        with patch.dict(os.environ, env, clear=False):
            scan_w_val = float(arm["scan_w"]) if arm is not None else 0.53
            cfg = make_params.nav_params(
                0.306, 0.73, scan_w_val,
                robot_radius=float(env["TB4_ROBOT_RADIUS"]),
                inflation_radius=float(env["TB4_INFLATION_RADIUS"]),
                cost_scaling=float(env["TB4_COST_SCALING"]),
                nav2_stack=env["TB4_NAV2_STACK"],
                adaptive_velocity=True,
                rotate_min_angle=float(env["TB4_ROTATE_MIN_ANGLE"]),
            )
            rpp = cfg["controller_server"]["ros__parameters"]["FollowPath"]
            self.assertAlmostEqual(rpp["min_lookahead_dist"], 0.35)
            self.assertAlmostEqual(rpp["lookahead_dist"], 0.44)
            self.assertAlmostEqual(rpp["rotate_to_heading_min_angle"], 0.65)
            self.assertAlmostEqual(rpp["cost_scaling_dist"], 0.36)
            self.assertAlmostEqual(rpp["cost_scaling_gain"], 0.75)
            self.assertAlmostEqual(rpp["min_approach_linear_velocity"], 0.20)
            self.assertAlmostEqual(rpp["regulated_linear_scaling_min_radius"], 0.55)
            self.assertAlmostEqual(rpp["max_allowed_time_to_collision_up_to_carrot"], 0.70)
            self.assertEqual(cfg["local_costmap"]["local_costmap"]["ros__parameters"]["robot_radius"], 0.245)
            self.assertEqual(cfg["global_costmap"]["global_costmap"]["ros__parameters"]["inflation_layer"]["inflation_radius"], 0.45)

            with tempfile.TemporaryDirectory() as td:
                tdir = Path(td)
                nav_yaml = tdir / "nav2_demo.yaml"
                nav_yaml.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
                _, transit_xml = make_params.prepare_transit(
                    tdir, nav_yaml, DEMO_DIR / "navigate_no_backup.xml",
                    prefer_unvisited=True,
                    replan=make_params.transit_replan_mode(True),
                    transit_xy_tolerance=float(env["TB4_TRANSIT_XY_TOL"]),
                )
                root = ET.parse(transit_xml).getroot()
                self.assertEqual(root.find(".//PathExpiringTimer").attrib["seconds"], "15.0")
                self.assertEqual(root.find(".//RecoveryNode").attrib["number_of_retries"], "1")
                self.assertEqual(root.find(".//Wait").attrib["wait_duration"], "0.35")

        # W1 sweep ordering + W2 open_sector escape both callable cleanly
        ordered = sweep.order_headings([2.5, 0.3, -2.6], 0.0)
        self.assertAlmostEqual(ordered[0], 0.3)
        yaw_choice = retrace.open_sector_escape_yaw([0.5] * 90 + [4.0] * 180 + [0.5] * 90, -3.14159, 6.28318 / 360, 0.12, 12.0, 0.0)
        self.assertIsNotNone(yaw_choice)


@unittest.skipUnless(HAS_ROS and HAS_YAML, "ROS2 runtime and PyYAML required")
class ComboW1W2LiveNodeTests(unittest.TestCase):
    def test_demo_autopilot_initializes_both_w1_and_w2_features(self):
        arm = _load_combo_arm()
        if arm is None:
            self.skipTest("arms_hc_combo.json not available")
        node = None
        if rclpy.ok():
            rclpy.shutdown()
        try:
            with tempfile.TemporaryDirectory() as td:
                params = {
                    "output_dir": td,
                    "autostart": False,
                    "mission_mode": "adaptive",
                    "target_count": 3,
                    "time_limit": 600.0,
                    "travel_speed": 0.306,
                    "max_angular": float(arm["max_w"]),
                    "scan_angular": float(arm["scan_w"]),
                    "prior_dir": "",
                    "room_scope": "glass",
                    "view_rules": "v13",
                    "scan_policy": "sector",
                    "weave": True,
                    "size_agnostic": False,
                    "phone_gate": False,
                    "marker_size_min": 0.15,
                    "marker_size_max": 0.25,
                    "arrival_face_yaw": True,
                    "arrival_face_range_m": 1.9,
                    "arrival_face_max_turn_s": 3.0,
                    "raised_costmap": True,
                    "outline_inspection": True,
                    "structure_pair_retire": True,
                    "near_sector": True,
                    "near_sector_record": True,
                    "prefer_unvisited": True,
                    "bumper_escape": True,
                    "raised_clearance_max_z": 0.45,
                    "raised_clearance_path_check": True,
                    "tiered_soft_fallback": True,
                    "raised_clearance_starve_s": 30.0,
                    "tsp_exploration": True,
                    "tsp_coverage": True,
                    "frontier_split_span": 2.5,
                    "irls_marker_fusion": True,
                    "goal_prefilter": "all",
                    "visit_map_input": "/map",
                    "reposition_turn_radius": 0.245,
                    "corner_footprint_radius": 0.245,
                    "raised_exclusion_radius": 0.265,
                }
                params.update(arm["overrides"])
                ap_yaml = Path(td) / "combo_ap_params.yaml"
                ap_yaml.write_text(yaml.safe_dump({"/**": {"ros__parameters": params}}), encoding="utf-8")
                rclpy.init(args=["--ros-args", "--params-file", str(ap_yaml)])
                node = DemoAutopilot()
                # Feed 720p CameraInfo so seen_min_distance and readable_range resolve
                ci = CameraInfo()
                ci.width, ci.height = 1280, 720
                ci.k = [1018.552, 0.0, 640.0, 0.0, 1018.552, 360.0, 0.0, 0.0, 1.0]
                node.camera_info(ci)
                # Assert W1 v4/v9/v11a features active
                self.assertAlmostEqual(node.seen_size_m, 0.092, places=4)
                self.assertAlmostEqual(node.readable_range, 1018.552 * 0.092 / 22.0, places=3)
                self.assertAlmostEqual(node.visibility.max_range, 1018.552 * 0.092 / 22.0, places=3)
                self.assertAlmostEqual(node.moving_range, 2.0, places=3)
                self.assertAlmostEqual(node.seen_min_distance(), 0.85, places=2)
                self.assertAlmostEqual(node._novel_min_distance(), 0.85, places=2)
                self.assertTrue(node.face_exact_self)
                self.assertAlmostEqual(node.seen_max_incidence_deg, 45.0, places=2)
                self.assertAlmostEqual(node.seen_unknown_normal_cos, 0.7071, places=4)
                self.assertTrue(node.seen_hybrid_normal)
                self.assertTrue(node.incidence.hybrid_normal)
                self.assertTrue(node.tiers.inc.hybrid_normal)
                self.assertAlmostEqual(node.incidence.cos_min, 0.7071, places=3)
                self.assertAlmostEqual(node.tiers.inc.cos_min, 0.7071, places=3)
                self.assertTrue(node.compact_lookback_enabled)
                self.assertTrue(node.compact_lookback_turn_all_phases)
                self.assertFalse(node.compact_lookback_only_last_marker)
                self.assertAlmostEqual(node.compact_lookback_max_detour_m, 1.8, places=3)
                self.assertEqual(node.compact_lookback_max_nav, 8)
                self.assertEqual(node.compact_lookback_max_turns, 12)
                self.assertEqual(node.compact_lookback_min_face_cells, 3)
                self.assertEqual(node.compact_lookback_min_host_cells, 6)
                self.assertAlmostEqual(node.compact_lookback_min_host_span_m, 0.20, places=3)
                self.assertAlmostEqual(node.compact_lookback_nav_after_s, 180.0, places=2)
                self.assertEqual(node.compact_lookback_nav_after_confirmed, 2)
                self.assertEqual(node.compact_lookback_nav_gate_mode, "and")
                self.assertTrue(node.compact_lookback_retire_failed_turn)
                self.assertAlmostEqual(node.compact_lookback_turn_cooldown_s, 25.0, places=2)
                self.assertTrue(node.seen_height_gate_enabled)
                self.assertTrue(node.strike_occlusion_guard_enabled)
                self.assertAlmostEqual(node.strike_max_range_m, 2.15, places=2)
                self.assertAlmostEqual(node.strike_min_bearing_sep_deg, 25.0, places=1)
                self.assertFalse(node.structure_views_enabled)
                self.assertAlmostEqual(node.end_strip_soft_weight, 0.50, places=2)
                self.assertTrue(node.end_strip_unlock_on_last_marker)
                self.assertTrue(node.frontier_tsp_interior_first)
                self.assertTrue(node.tiered_switch_on_last_marker)
                self.assertAlmostEqual(node.tsp_hysteresis_s, 2.5, places=2)
                self.assertAlmostEqual(node.frontier_tsp_hysteresis_s, 0.0, places=2)
                self.assertFalse(node.tail_search_mode)
                self.assertAlmostEqual(node.global_late_after_s, 90.0, places=2)
                self.assertAlmostEqual(node.global_view_late_interleave_cooldown_s, 18.0, places=2)
                self.assertEqual(node.global_view_late_interleave_min_streak, 0)
                self.assertEqual(node.global_view_late_interleave_min_gain, 12)
                self.assertAlmostEqual(node.global_view_far_frontier_joint_m, 10.0, places=2)
                self.assertEqual(node.global_view_far_frontier_max_count, 2)
                self.assertAlmostEqual(node.global_view_far_frontier_gain, 28.0, places=2)
                self.assertAlmostEqual(node.global_view_far_frontier_min_progress_m, 1.0, places=2)
                self.assertAlmostEqual(node.global_view_far_frontier_max_detour_ratio, 1.25, places=2)
                self.assertEqual(node.global_view_far_frontier_min_gain, 12)
                self.assertTrue(node.global_view_hub_cover)
                self.assertTrue(node.global_view_hub_ml_tsp)
                self.assertAlmostEqual(node.global_view_hub_sep_los_m, 2.1, places=2)
                self.assertAlmostEqual(node.global_view_hub_sep_wall_m, 0.80, places=2)
                self.assertEqual(node.global_view_tsp_max_k, 10)
                self.assertAlmostEqual(node.global_view_unvisited_boost, 2.5, places=2)
                self.assertTrue(node.minimal_arc_scan_enabled)
                self.assertEqual(node.scan_secondary_min_rays, 2)
                self.assertTrue(node.scan_order_optimal)
                self.assertAlmostEqual(node.scan_step, 1.05, places=2)
                self.assertAlmostEqual(node.scan_dwell, 0.50, places=2)
                self.assertFalse(node.outline_route.tail_interleave)
                self.assertTrue(node.outline_skip_seen_visibility)
                # Assert W3 Eagle-Eye helper matches arm extra_env flag ("0" or "1")
                import sys as _sys
                mac_dir = str(DEMO_DIR / "mac_aruco")
                if mac_dir not in _sys.path:
                    _sys.path.insert(0, mac_dir)
                import mac_aruco_depth as mad
                with patch.dict(os.environ, arm["extra_env"], clear=False):
                    expected_ee = arm["extra_env"]["TB4_EAGLE_EYE_NANO"] == "1"
                    self.assertEqual(mad._eagle_eye_flag_from_env(), expected_ee)
                # Assert W2 features active simultaneously
                self.assertTrue(node.recovery_escape_v2)
                self.assertTrue(node.recovery_escape_v3)
                self.assertAlmostEqual(node.recovery_reverse_speed, 0.06, places=3)
                self.assertAlmostEqual(node.recovery_reverse_timeout_s, 12.0, places=2)
                self.assertAlmostEqual(node.recovery_start_blocked_min_m, 0.55, places=2)
                self.assertTrue(node.recovery_position_only_retrace)
                self.assertAlmostEqual(node.progress_strict_recede_m, 0.50, places=2)
                self.assertAlmostEqual(node.idle_relax_preserve_s, 180.0, places=1)
                self.assertTrue(node.transit_allow_checked)
                self.assertEqual(node.nav_timeout_min_s, 24.0)
                self.assertAlmostEqual(node.nav_timeout_speed_mps, 0.18, places=2)
                self.assertTrue(node.goal_clearance_quantization_pad)
                self.assertAlmostEqual(node.approach_goal_clearance, 0.36, places=2)
                self.assertAlmostEqual(node.frontier_goal_clearance, 0.34, places=2)
                self.assertEqual(node.goal_prefilter, "all")
                self.assertTrue(node.frontier_goal_mask_clearance)
                self.assertTrue(node.frontier_through_passage_allow)
                self.assertAlmostEqual(node.frontier_through_passage_min_clearance, 0.31, places=3)
                self.assertEqual(node.frontier_through_passage_min_unknown_cells, 10)
                self.assertTrue(node.frontier_cleared_preempt)
                self.assertAlmostEqual(node.frontier_cleared_radius_m, 1.3, places=2)
                self.assertEqual(node.frontier_cleared_max_unknown, 6)
                self.assertAlmostEqual(node.frontier_cleared_min_dist_m, 0.6, places=2)
                self.assertTrue(node.approach_confirm_range_cap)
                self.assertAlmostEqual(node.approach_confirm_margin_m, 0.14, places=3)
                self.assertTrue(node.approach_bearing_cycle)
                self.assertTrue(node.safe_grid_main_component_guard)
                self.assertTrue(node.compact_lookback_free_normals)
                self.assertTrue(node.compact_lookback_prioritize_compact)
                # Assert v11a.3 final flags (ON: A, B, C4N, CT0.60, E, G, T, MS0; OFF: D, O; seen_min=0.85)
                self.assertTrue(node.frontier_cleared_prefilter)
                self.assertTrue(node.frontier_streak_rollback)
                self.assertEqual(node.global_view_late_interleave_min_streak, 0)
                self.assertFalse(node.global_view_cooldown_from_completion)
                self.assertEqual(node.global_view_max_consecutive, 2)
                self.assertEqual(node.explore_drive_by_min_rays, 8)
                self.assertAlmostEqual(node.arrival_budget, 5.0, places=2)
                self.assertAlmostEqual(node.arrival_turn_overhead_s, 1.2, places=2)
                self.assertAlmostEqual(node.compact_lookback_in_place_min_m, 0.60, places=2)
                self.assertAlmostEqual(node.compact_lookback_close_miss_cooldown_s, 25.0, places=1)
                self.assertTrue(node.compact_lookback_host_conn4)
                self.assertTrue(node.compact_lookback_skip_confirmed_hosts)
                self.assertAlmostEqual(node.compact_lookback_confirmed_face_radius_m, 0.60, places=2)
                self.assertTrue(node.raised_costmap_pin_enabled)
                self.assertAlmostEqual(node.raised_costmap_ttl_s, 30.0, places=1)
                self.assertAlmostEqual(node.raised_costmap_pin_radius_m, 1.5, places=2)
                self.assertAlmostEqual(node.raised_costmap_pin_max_ttl_s, 120.0, places=1)
                self.assertEqual(node.raised_costmap_max_cells, 4000)
                if node._collision is not None:
                    self.assertAlmostEqual(node._collision.ttl, 30.0, places=1)
                    self.assertAlmostEqual(node._collision.pin_radius, 1.5, places=2)
                    self.assertAlmostEqual(node._collision.pin_max_ttl, 120.0, places=1)
                    self.assertEqual(node._collision.max_cells, 4000)
                self.assertTrue(node.ghost_track_confirm_guard)
                self.assertEqual(node.ghost_track_min_obs, 2)
                self.assertAlmostEqual(node.ghost_track_min_range_m, 3.5, places=2)
                self.assertAlmostEqual(node.ghost_track_confirmed_radius_m, 1.0, places=2)
                self.assertAlmostEqual(node.ghost_track_defer_max_s, 45.0, places=1)
                self.assertTrue(node.tier1_match_camera_range)
                self.assertAlmostEqual(node.tiers.big.max_range, 1018.552 * 0.10 / 22.0, places=3)
                self.assertGreater(node.tiers.big.max_range, node.visibility.max_range)
                self.assertIsInstance(node.seen_face_t1, dict)
                self.assertTrue(node.nav_timeout_from_plan)
                self.assertTrue(node.surface_route_skip_late_zero_match)
                self.assertTrue(node.confirm_close_gate)
                self.assertEqual(node.confirm_close_min_obs, 4)
                self.assertAlmostEqual(node.confirm_close_range_m, 1.9, places=2)
                self.assertAlmostEqual(node.confirm_final_still_hold_s, 0.5, places=2)
                self.assertTrue(node.cancel_approach_on_confirm)
                self.assertAlmostEqual(node.cancel_approach_max_dist_m, 1.70, places=2)
                self.assertAlmostEqual(node.cancel_approach_still_hold_s, 0.5, places=2)
                self.assertAlmostEqual(node.cancel_approach_final_refine_dist_m, 1.65, places=2)
                self.assertTrue(node.track_odom_reanchor)
                self.assertTrue(node.nflb_enabled)
                self.assertAlmostEqual(node.nflb_after_s, 240.0, places=2)
                self.assertAlmostEqual(node.nflb_any_confirmed_after_s, 300.0, places=2)
                self.assertTrue(node.nflb_tour_commit_enabled)
                self.assertAlmostEqual(node.nflb_full_replan_min_s, 90.0, places=2)
                self.assertAlmostEqual(node.nflb_full_replan_growth_frac, 0.30, places=2)
                self.assertEqual(node.nflb_min_new_patches_replan, 6)
                self.assertEqual(node.nflb_replan_stable_checks, 2)
                self.assertTrue(node.nflb_budget_aware)
                self.assertAlmostEqual(node.nflb_stop_fixed_s, 10.0, places=2)
                self.assertAlmostEqual(node.nflb_travel_s_per_m, 3.5, places=2)
                self.assertAlmostEqual(node.nflb_budget_reserve_s, 10.0, places=2)
                self.assertTrue(node.nflb_patch_weighting_enabled)
                self.assertTrue(node.nflb_heading_set_cover_enabled)
                self.assertTrue(node.nflb_obs_vfov_envelope_enabled)
                self.assertAlmostEqual(node.nflb_obs_marker_z_min_m, 0.025, places=3)
                self.assertAlmostEqual(node.nflb_obs_marker_z_max_m, 0.40, places=3)
                self.assertAlmostEqual(node.nflb_obs_min_range_m, 0.25, places=3)
                self.assertAlmostEqual(node.nflb_obs_max_incidence_deg, 60.0, places=2)
                self.assertTrue(node.nflb_tier2_in_tail_enabled)
                self.assertTrue(node.nflb_latency_order_enabled)
                self.assertTrue(node.nflb_prefix_cliff_guard_enabled)
                self.assertTrue(node.nflb_t1_strict_stage3)
                self.assertTrue(node.nflb_latency_first_orienteering)
                self.assertAlmostEqual(node.nflb_lfo_alpha, 1.0, places=3)
                self.assertTrue(node.nflb_verify_weak_seen_enabled)
                self.assertTrue(node.nflb_t3_opportunistic_heading_enabled)
                self.assertIsNotNone(node._nflb)
                self.assertTrue(node._nflb.tour_commit_enabled)
                self.assertEqual(node._nflb.min_new_patches_replan, 6)
                self.assertEqual(node._nflb.replan_stable_checks, 2)
                self.assertTrue(node._nflb.budget_aware)
                self.assertAlmostEqual(node._nflb.stop_fixed_s, 10.0, places=2)
                self.assertAlmostEqual(node._nflb.travel_s_per_m, 3.5, places=2)
                self.assertAlmostEqual(node._nflb.budget_reserve_s, 10.0, places=2)
                self.assertTrue(node._nflb.patch_weighting_enabled)
                self.assertTrue(node._nflb.heading_set_cover_enabled)
                self.assertTrue(node._nflb.obs_vfov_envelope_enabled)
                self.assertAlmostEqual(node._nflb.obs_marker_z_min_m, 0.025, places=3)
                self.assertAlmostEqual(node._nflb.obs_marker_z_max_m, 0.40, places=3)
                self.assertAlmostEqual(node._nflb.obs_min_range_m, 0.25, places=3)
                self.assertAlmostEqual(node._nflb.obs_max_incidence_deg, 60.0, places=2)
                self.assertTrue(node._nflb.tier2_in_tail_enabled)
                self.assertTrue(node._nflb.latency_order_enabled)
                self.assertTrue(node._nflb.prefix_cliff_guard_enabled)
                self.assertTrue(node._nflb.t1_strict_stage3)
                self.assertTrue(node._nflb.latency_first_orienteering)
                self.assertAlmostEqual(node._nflb.lfo_alpha, 1.0, places=3)
                self.assertTrue(node._nflb.verify_weak_seen_enabled)
                self.assertTrue(node._nflb.t3_opportunistic_heading_enabled)
                self.assertAlmostEqual(node.seen_min_distance(), 0.85, places=2)
                self.assertAlmostEqual(node._novel_min_distance(), 0.85, places=2)
                # Startup telemetry (run_args.json) must record every v11a.10 & v11a.11 arm setting verbatim
                run_args_path = Path(td) / "run_args.json"
                self.assertTrue(run_args_path.is_file(), "DemoAutopilot startup must write run_args.json")
                run_args = json.loads(run_args_path.read_text(encoding="utf-8"))
                self.assertAlmostEqual(float(run_args["global_view_late_after_s"]), 90.0, places=2)
                self.assertEqual(run_args["global_view_max_consecutive"], 2)
                self.assertEqual(run_args["global_view_late_interleave_min_streak"], 0)
                self.assertFalse(run_args["global_view_cooldown_from_completion"])
                self.assertEqual(run_args["compact_lookback_nav_gate_mode"], "and")
                self.assertAlmostEqual(float(run_args["compact_lookback_nav_after_s"]), 180.0, places=2)
                self.assertEqual(run_args["compact_lookback_nav_after_confirmed"], 2)
                self.assertEqual(run_args["compact_lookback_max_nav"], 8)
                self.assertEqual(run_args["explore_drive_by_min_rays"], 8)
                self.assertEqual(run_args["drive_by_scan_min_rays"], 4)
                self.assertEqual(run_args["coverage_drive_by_min_rays"], 3)
                self.assertTrue(run_args["arrival_face_yaw"])
                self.assertAlmostEqual(float(run_args["arrival_face_max_turn_s"]), 5.0, places=2)
                self.assertAlmostEqual(float(run_args["arrival_face_turn_overhead_s"]), 1.2, places=2)
                self.assertTrue(run_args["nflb_prefix_cliff_guard_enabled"])
                self.assertTrue(run_args["nflb_t1_strict_stage3"])
                self.assertTrue(run_args["nflb_latency_first_orienteering"])
                self.assertAlmostEqual(float(run_args["nflb_lfo_alpha"]), 1.0, places=3)
                self.assertTrue(run_args["nflb_verify_weak_seen_enabled"])
                self.assertTrue(run_args["nflb_t3_opportunistic_heading_enabled"])
                self.assertFalse(run_args["nflb_odom_skew_tolerant_enabled"])
                self.assertFalse(run_args["nflb_stall_gap_tol_enabled"])
                self.assertAlmostEqual(float(run_args["nflb_near_nav_occ_max_m"]), 0.85, places=3)
                self.assertAlmostEqual(float(run_args["nflb_near_nav_unk_max_m"]), 0.55, places=3)
                self.assertTrue(run_args["nflb_recessed_pocket_promote_enabled"])
                self.assertAlmostEqual(float(run_args["nflb_recessed_pocket_dn_thresh_m"]), 0.50, places=3)
                self.assertFalse(run_args["nflb_promote_recessed_walls"])
                self.assertAlmostEqual(float(run_args["nflb_obs_marker_z_min_m"]), 0.025, places=3)
        finally:
            if node is not None:
                node.destroy_node()
            if rclpy.ok():
                rclpy.shutdown()


if __name__ == "__main__":
    unittest.main()
