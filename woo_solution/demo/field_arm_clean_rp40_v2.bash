#!/usr/bin/env bash
# Field arm cand_hc_combo_v113_clean_rp40_v2 (2026-12-12 v2): clean_rp40 unchanged + the v2 explorer switches
# (field_arms/cand_hc_combo_v113_clean_rp40_v2.json "v2_overrides"):
#   start_escape_*     the start and first departure are never held: escape on the first start block, no
#                      suppression before departure, turn/back-out down to 0.20 m radial (rear check kept),
#                      Nav2 robot_radius 0.175 until the robot is 0.6 m from its start, then 0.245 again;
#   stall_attribution  logging only: tick_profile event for every decision tick >= 1 s.
# Speed 0.306, max_w/scan_w 0.40, scan_dwell 0.75, 600 s, 720p and every Nav2/SLAM value stay those of clean_rp40.
# Sourced by field.sh start/start-real (default arm of this tree). Generated, do not edit by hand.
_v2_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$_v2_dir/field_arm_clean_rp40.bash" 2>/dev/null || {
  printf 'field arm clean_rp40_v2 needs TB4_RESEARCH_PROFILE=R720ShortLocalNearPublishedGuard and TB4_RGB_RES=720 (got %s / %s)\n' "${TB4_RESEARCH_PROFILE-}" "${TB4_RGB_RES-}" >&2
  return 2; }
unset _v2_dir
if [[ ${TB4_ROBOT_RADIUS-} != 0.245 ]]; then
  echo "field arm clean_rp40_v2: start_escape_restore_radius_m 0.245 must equal TB4_ROBOT_RADIUS (got ${TB4_ROBOT_RADIUS-})" >&2
  return 2
fi
TB4_FIELD_ARM_V2_OVERRIDES='{"start_escape_enabled":false,"start_escape_radius_m":0.175,"start_escape_restore_radius_m":0.245,"start_escape_depart_m":0.6,"start_escape_turn_min_radial_m":0.2,"stall_attribution":true,"approach_reseed_retarget_m":1.0,"instant_abort_tight_radial_m":0.0,"nflb_tiny_hop_skip_m":1.2,"marker_hints":true,"marker_hint_min_px":12.0,"marker_hint_deny_ids":[0,341,682,1023],"marker_hint_min_sightings":2,"marker_hint_bearing_tol_deg":6.0,"marker_hint_standoff_m":1.8,"marker_hint_max_goals":4,"marker_hint_goal_cap_s":45.0,"marker_hint_cooldown_s":15.0,"marker_hint_min_remaining_s":40.0}'
TB4_AUTOPILOT_PARAMS="$(OVR="$TB4_FIELD_ARM_V2_OVERRIDES" python3 -c 'import json,os; p=json.loads(os.environ["TB4_AUTOPILOT_PARAMS"]); p.update(json.loads(os.environ["OVR"])); print(json.dumps(p))')" || return 2
export TB4_AUTOPILOT_PARAMS
unset TB4_FIELD_ARM_V2_OVERRIDES
export TB4_FIELD_ARM_NAME=cand_hc_combo_v113_clean_rp40_v2
printf 'field arm: %s (clean_rp40 + stall attribution + v3 reseed retarget + v4 NFLB tiny-hop skip 1.2 m ; tight instant-abort retrace and start escape off)\n' "$TB4_FIELD_ARM_NAME" >&2
