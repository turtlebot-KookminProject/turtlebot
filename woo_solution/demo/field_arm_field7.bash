#!/usr/bin/env bash
# Field arm "field7": the 2026-11-28 run-7 parameter values (woo_solution 8365d91, R720ShortLocalNearPublishedGuard,
# max_w 0.40, scan_w 0.30, scan_dwell 0.75) applied to THIS code. It is a parameter rollback, not the 8365d91 code itself;
# for the field-proven code restore the 8365d91 install (FIELD_TEST_20261212_ko.md 1.3).
# TB4_AUTOPILOT_PARAMS below is the exact output of 8365d91:woo_solution/demo/improved_profile.bash for that profile at 720p.
# Sourced by field.sh with TB4_FIELD_ARM=field7, after improved_profile.bash. Generated, do not edit by hand.
if [[ ${TB4_RESEARCH_PROFILE-} != R720ShortLocalNearPublishedGuard || ${TB4_RGB_RES-} != 720 ]]; then
  printf 'field arm field7 needs TB4_RESEARCH_PROFILE=R720ShortLocalNearPublishedGuard and TB4_RGB_RES=720 (got %s / %s)\n' "${TB4_RESEARCH_PROFILE-}" "${TB4_RGB_RES-}" >&2
  return 2
fi
export TB4_AUTOPILOT_PARAMS='{"scan_policy":"sector","weave":true,"furniture_end_looks":true,"size_agnostic":false,"phone_gate":false,"marker_size_min":0.15,"marker_size_max":0.25,"seen_size_m":0.05,"end_size_m":0.05,"tiered_seen":true,"tier1_raised_clearance_m":0.23,"tiered_switch_s":300.0,"arrival_face_yaw":true,"arrival_face_range_m":1.9,"arrival_face_max_turn_s":3.0,"raised_costmap":true,"raised_min_z":0.3,"outline_inspection":true,"structure_pair_retire":true,"local_view_max_streak":1,"near_sector":true,"near_sector_record":true,"motion_published_retry":true,"clutter_navigation":true,"prefer_unvisited":true,"bumper_escape":true,"mac_aruco_nano":true,"raised_clearance_max_z":0.45,"raised_clearance_path_check":true,"tiered_soft_fallback":true,"raised_clearance_starve_s":30.0,"tsp_exploration":true,"tsp_frontier_only":false,"tsp_local_radius":5.0,"tsp_local_max_streak":3,"tsp_coverage":true,"global_view_every":3,"frontier_split_span":2.5,"scan_dwell":0.75,"irls_marker_fusion":true,"scan_goal_clearance":0.40,"goal_prefilter":"all"}'
export TB4_INFLATION_RADIUS=0.21 TB4_ADAPTIVE_VELOCITY=1 TB4_TRANSIT_XY_TOL=0.25
export TB4_FIELD_ARM_NAME=field7_params_20261128
TB4_IMPROVED_RUN=(--speed 0.306 --max-w 0.40 --scan-w 0.30 --targets 3 --time-limit 600 --view-rules v13)
printf 'field arm: %s (11/28 run-7 parameter values on this code; max_w 0.40, scan_w 0.30)\n' "$TB4_FIELD_ARM_NAME" >&2
