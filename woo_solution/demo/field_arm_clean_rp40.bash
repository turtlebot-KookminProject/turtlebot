#!/usr/bin/env bash
# Field arm cand_hc_combo_v113_clean_rp40 (clean 733497e settings + real angular profile max_w 0.40, scan_w 0.40, scan_dwell 0.75).
# Sourced by field.sh start/start-real right after improved_profile.bash (default since 2026-12-12; TB4_FIELD_ARM=field7 skips it).
# Mapping is the sim runner's (run_isaac_1128.py:300-332): extra_env exported after improved_profile.bash, then the
# arm overrides merged into TB4_AUTOPILOT_PARAMS on top of {"mac_aruco_nano": true}; max_w/scan_w go to demo.sh.
# Source: candidates/arms_hc_combo.json sha256 3e635551c76208062f102c51459acd6b678985d1122601b5388a1393fe101cb7 (hc/oracle-v113-rp 63c5c23, export 63c5c238c5ae5c88e15be863c56aff0b80467908).
# Generated, do not edit by hand: field_arms/cand_hc_combo_v113_clean_rp40.json holds the same arm record.
if [[ ${TB4_RESEARCH_PROFILE-} != R720ShortLocalNearPublishedGuard || ${TB4_RGB_RES-} != 720 ]]; then
  printf 'field arm clean_rp40 needs TB4_RESEARCH_PROFILE=R720ShortLocalNearPublishedGuard and TB4_RGB_RES=720 (got %s / %s); use TB4_FIELD_ARM=field7 for other profiles\n' "${TB4_RESEARCH_PROFILE-}" "${TB4_RGB_RES-}" >&2
  return 2
fi
export TB4_NAV2_STACK=smac_rpp
export TB4_ROBOT_RADIUS=0.245
export TB4_INFLATION_RADIUS=0.45
export TB4_COST_SCALING=3.1
export TB4_SMAC_COST_MULT=3.5
export TB4_ADAPTIVE_VELOCITY=1
export TB4_TRANSIT_REPLAN=valid-path
export TB4_TRANSIT_REPLAN_EXPIRY_S=15.0
export TB4_BT_WAIT_S=0.35
export TB4_BT_RETRIES=1
export TB4_TRANSIT_XY_TOL=0.23
export TB4_MIN_LOOKAHEAD_DIST=0.35
export TB4_LOOKAHEAD_DIST=0.44
export TB4_MAX_LOOKAHEAD_DIST=0.70
export TB4_LOOKAHEAD_TIME=1.25
export TB4_ROTATE_MIN_ANGLE=0.65
export TB4_MIN_APPROACH_SPEED=0.20
export TB4_NFLB_GOAL_CHECKER=1
export TB4_NFLB_XY_TOL=0.22
export TB4_BEHAVIOR_CYCLE_HZ=20.0
export TB4_SCAN_FAST_TURN=0
export TB4_NAV2_C6_RPP_SMAC_TRIM=0
export TB4_APPROACH_SCALING_DIST=0.22
export TB4_REGULATED_MIN_RADIUS=0.55
export TB4_COST_SCALING_DIST=0.36
export TB4_COST_SCALING_GAIN=0.75
export TB4_COLLISION_TIME=0.70
export TB4_PROGRESS_TIME_ALLOWANCE=12.0
export TB4_FAILURE_TOLERANCE=0.45
export TB4_SLAM_ANGLE_VAR=4.0
export TB4_SLAM_DIST_VAR=2.0
export TB4_SLAM_MIN_ANGLE_PEN=0.9
export TB4_SLAM_MIN_DIST_PEN=0.8
export TB4_SLAM_LOOP_MAX_DIST=3.0
export TB4_SLAM_LOOP_MIN_CHAIN=15
export TB4_SLAM_LOOP_RESP_COARSE=0.50
export TB4_SLAM_LOOP_RESP_FINE=0.65
export TB4_SLAM_CORR_SPACE_DIM=0.30
export TB4_SLAM_COARSE_ANGLE_OFFSET=0.06
export TB4_SLAM_COARSE_ANGLE_RES=0.00873
export TB4_SLAM_FINE_ANGLE_STEP=0.00175
export TB4_EXPOSURE_TIMING=correct
export TB4_EAGLE_EYE_NANO=1
export TB4_ARUCO_TF_TIMEOUT_S=0.15
TB4_FIELD_ARM_OVERRIDES='{"mac_aruco_nano":true,"tiered_seen":true,"tiered_switch_s":120.0,"tiered_switch_on_last_marker":true,"tier1_seen_size_m":0.1,"tier1_match_camera_range":true,"seen_size_m":0.092,"seen_min_distance":0.85,"novel_min_distance":0.85,"seen_face_bins":8,"seen_face_strict_neighbors":true,"seen_face_exact_self":true,"seen_max_incidence_deg":45.0,"seen_unknown_normal_cos":0.7071,"seen_hybrid_normal":true,"compact_lookback_enabled":true,"compact_lookback_turn_all_phases":true,"compact_lookback_only_last_marker":false,"compact_lookback_pass_radius_m":2.5,"compact_lookback_max_detour_m":1.8,"compact_lookback_in_place_min_m":0.6,"compact_lookback_in_place_max_m":3.0,"compact_lookback_close_miss_cooldown_s":25.0,"compact_lookback_max_nav":8,"compact_lookback_max_turns":12,"compact_lookback_min_face_cells":3,"compact_lookback_free_normals":true,"compact_lookback_prioritize_compact":true,"compact_lookback_min_host_cells":6,"compact_lookback_min_host_span_m":0.2,"compact_lookback_host_conn4":true,"compact_lookback_skip_confirmed_hosts":true,"compact_lookback_confirmed_face_radius_m":0.6,"compact_lookback_nav_after_s":180.0,"compact_lookback_nav_after_confirmed":2,"compact_lookback_nav_gate_mode":"and","compact_lookback_retire_failed_turn":true,"compact_lookback_turn_cooldown_s":25.0,"seen_height_gate_enabled":true,"strike_occlusion_guard_enabled":true,"strike_max_range_m":2.15,"strike_min_bearing_sep_deg":25.0,"tier1_raised_clearance_m":0.23,"raised_clearance_all_tiers":false,"tier1_probe_limit":6,"raised_min_z":0.2,"raised_costmap_pin_enabled":true,"raised_costmap_ttl_s":30.0,"raised_costmap_pin_radius_m":1.5,"raised_costmap_pin_max_ttl_s":120.0,"raised_costmap_max_cells":4000,"tsp_clearance":0.27,"tsp_hysteresis_s":2.5,"frontier_tsp_hysteresis_s":0.0,"scan_goal_clearance":0.41,"virtual_goal_clearance":0.44,"goal_prefilter":"all","frontier_goal_mask_clearance":true,"frontier_through_passage_allow":true,"frontier_through_passage_min_clearance":0.31,"frontier_through_passage_min_unknown_cells":10,"frontier_cleared_preempt":true,"frontier_cleared_radius_m":1.3,"frontier_cleared_max_unknown":6,"frontier_cleared_min_dist_m":0.6,"frontier_cleared_prefilter":true,"frontier_streak_rollback":true,"goal_clearance_quantization_pad":true,"approach_goal_clearance":0.36,"frontier_goal_clearance":0.34,"scan_step":1.05,"scan_dwell":0.75,"scan_order_optimal":true,"minimal_arc_scan_enabled":true,"scan_secondary_min_rays":2,"scan_max_sectors":2,"coverage_scan_max_sectors":3,"coverage_skip_arrival_face":true,"arrival_face_max_turn_s":5.0,"arrival_face_turn_overhead_s":1.2,"scan_visit_memory_ttl_s":18.0,"drive_by_mode":"adaptive","drive_by_scan_min_rays":4,"coverage_drive_by_min_rays":3,"explore_drive_by_min_rays":8,"drive_by_explore_scan":true,"drive_by_skip_confirm_scan":true,"close_range_fusion_m":1.4,"close_range_min_samples":5,"close_fusion_max_w":0.3,"still_close_hold_s":1.2,"approach_standoff_max_m":1.0,"confirm_max_range_m":1.65,"approach_confirm_range_cap":true,"approach_confirm_margin_m":0.14,"approach_bearing_cycle":true,"approach_retry_cap_enabled":true,"safe_grid_main_component_guard":true,"final_close_refine_s":7.0,"final_close_refine_dist_m":1.25,"final_close_refine_min_samples":10,"confirm_close_gate":true,"cancel_approach_on_confirm":true,"cancel_approach_max_dist_m":1.7,"cancel_approach_still_hold_s":0.5,"cancel_approach_final_refine_dist_m":1.65,"track_odom_reanchor":true,"nflb_enabled":true,"nflb_after_s":240.0,"nflb_cancel_on_raised":true,"nflb_any_confirmed_after_s":300.0,"nflb_tour_commit_enabled":true,"nflb_full_replan_min_s":90.0,"nflb_full_replan_growth_frac":0.3,"nflb_min_new_patches_replan":6,"nflb_replan_stable_checks":2,"nflb_budget_aware":true,"nflb_stop_fixed_s":10.0,"nflb_travel_s_per_m":3.5,"nflb_budget_reserve_s":10.0,"nflb_patch_weighting_enabled":true,"nflb_heading_set_cover_enabled":true,"nflb_obs_vfov_envelope_enabled":true,"nflb_obs_marker_z_min_m":0.025,"nflb_obs_marker_z_max_m":0.4,"nflb_obs_min_range_m":0.25,"nflb_obs_max_incidence_deg":60.0,"nflb_tier2_in_tail_enabled":true,"nflb_latency_order_enabled":true,"nflb_prefix_cliff_guard_enabled":true,"nflb_t1_strict_stage3":true,"nflb_latency_first_orienteering":true,"nflb_lfo_alpha":1.0,"nflb_verify_weak_seen_enabled":true,"nflb_t3_opportunistic_heading_enabled":true,"nflb_goal_checker_enabled":true,"nflb_settled_arrival_enabled":false,"nflb_yaw_departure_opt_enabled":true,"nflb_fast_scan_turn_enabled":false,"nflb_still_gated_dwell_enabled":false,"nflb_precompute_next_enabled":false,"nflb_odom_skew_tolerant_enabled":false,"nflb_stall_gap_tol_enabled":false,"nflb_near_nav_occ_max_m":0.85,"nflb_near_nav_unk_max_m":0.55,"nflb_recessed_pocket_promote_enabled":true,"nflb_recessed_pocket_dn_thresh_m":0.5,"nflb_last_call_enabled":true,"far_alias_suppress_enabled":true,"nflb_near_stop_merge_enabled":true,"nflb_latency_order_deterministic_enabled":true,"blur_angular":0.65,"min_frontier_cells":8,"tsp_frontier_only":true,"tsp_local_max_streak":1,"tsp_local_radius":3.0,"structure_views_enabled":false,"end_strip_margin_m":2.2,"end_strip_max_s":210.0,"end_strip_soft_weight":0.5,"end_strip_unlock_on_last_marker":true,"frontier_tsp_interior_first":true,"tail_search_mode":false,"tail_search_min_elapsed_s":45.0,"tail_search_fallback_elapsed_s":150.0,"global_view_every":1,"global_view_after":60.0,"global_view_cooldown_s":3.0,"global_view_min_gain":2,"global_view_explore_min_gain":16,"global_view_explore_max_path_m":4.5,"global_view_late_min_gain":2,"global_view_late_after_s":90.0,"global_view_late_cooldown_s":3.0,"global_view_late_interleave":true,"global_view_late_interleave_cooldown_s":18.0,"global_view_late_interleave_min_streak":0,"global_view_late_interleave_min_gain":12,"global_view_cooldown_from_completion":false,"global_view_max_consecutive":2,"global_view_far_frontier_dist_m":0.0,"global_view_far_frontier_joint_m":10.0,"global_view_far_frontier_max_count":2,"global_view_far_frontier_gain":28.0,"global_view_far_frontier_min_progress_m":1.0,"global_view_far_frontier_max_detour_ratio":1.25,"global_view_far_frontier_min_gain":12,"global_view_defer_while_frontiers":true,"global_view_tsp":true,"global_view_tsp_los_nms":true,"global_view_tsp_min_sep_m":2.1,"global_view_phase2_tiers":"16,10,6,2","global_view_tsp_dist_weight":0.05,"global_view_tsp_dedup_sep_m":2.1,"global_view_tsp_min_views":4,"global_view_tsp_max_k":10,"global_view_compact_bonus":1.6,"global_view_sublinear_gain":true,"global_view_unvisited_dist_m":2.6,"global_view_unvisited_max_inject":6,"global_view_unvisited_boost":2.5,"global_view_hub_cover":true,"global_view_hub_sep_los_m":2.1,"global_view_hub_sep_wall_m":0.8,"global_view_hub_pool_limit":80,"global_view_hub_pre_sep_m":0.85,"global_view_hub_min_marginal_gain":4,"global_view_hub_protrusion_bonus":1.5,"global_view_hub_ml_tsp":true,"global_view_hub_tsp_alpha":0.85,"global_view_hub_gain_power":0.55,"global_view_hub_commit_bonus_s":3.5,"surface_route_timeout_scale":1.4,"surface_route_timeout_slack_s":14.0,"surface_route_skip_late_zero_match":true,"outline_defer_while_frontiers":true,"outline_tail_interleave":false,"outline_skip_seen_visibility":true,"outline_phase2_cooldown_s":45.0,"outline_dwell_cap_s":1.0,"outline_frontier_max_goals":12,"furniture_end_looks":false,"blocked_zone_radius":1.3,"blocked_zone_timeout_radius":1.15,"failed_goal_cooldown_s":120.0,"failed_goal_cooldown_radius_m":1.5,"progress_timeout":15.0,"progress_strict_recede_m":0.5,"idle_escape_sec":10.0,"idle_relax_preserve_s":180.0,"pinched_start_retrace_enabled":true,"nav_timeout_min_s":24.0,"nav_timeout_speed_mps":0.18,"nav_timeout_from_plan":true,"ghost_track_confirm_guard":true,"ghost_track_min_obs":2,"ghost_track_min_range_m":3.5,"ghost_track_confirmed_radius_m":1.0,"ghost_track_defer_max_s":45.0,"transit_allow_checked":true,"recovery_escape_v2":true,"recovery_escape_v3":true,"recovery_reverse_speed":0.06,"recovery_reverse_timeout_s":12.0,"recovery_start_blocked_min_m":0.55,"recovery_position_only_retrace":true,"revisit_gaussian_radius":1.45,"confirmed_repel_radius":2.2,"optical_leg_mode":"coverage_frontiers","frontier_arrival_component":"off"}'
TB4_AUTOPILOT_PARAMS="$(OVR="$TB4_FIELD_ARM_OVERRIDES" python3 -c 'import json,os; p=json.loads(os.environ["TB4_AUTOPILOT_PARAMS"]); p.update(json.loads(os.environ["OVR"])); print(json.dumps(p))')" || return 2
export TB4_AUTOPILOT_PARAMS
unset TB4_FIELD_ARM_OVERRIDES
export TB4_FIELD_ARM_NAME=cand_hc_combo_v113_clean_rp40
TB4_IMPROVED_RUN=(--speed 0.306 --max-w 0.40 --scan-w 0.40 --targets 3 --time-limit 600 --view-rules v13)
printf 'field arm: %s (max_w 0.40, scan_w 0.40, scan_dwell 0.75, Nav2 smac_rpp, robot_radius 0.245, inflation 0.45)\n' "$TB4_FIELD_ARM_NAME" >&2
