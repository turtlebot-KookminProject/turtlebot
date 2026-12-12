#!/usr/bin/env bash
# Shared exploration profile for the normal and studio-glass modes.
# Only the studio mode adds the glass-wall guard.
# Close-range marker size (seen_size_m, end_size_m). A wall counts as read from fx*size/22 px away, but not from closer
# than the 1.71 m framing distance. At 640x360 (fx 509) 0.05 m reads only to 1.16 m: the close stage never records a
# wall and never offers a goal (field run 20261120_201857: close_cells 0, candidates_t2 0 for the whole run; SIL at
# 360p over the 72 gate conditions: 82/144 with 0.05, 169/216 with 0.10). 0.10 m at 360p reads to 2.31 m, the range
# 0.05 m has at 720p.
# Only an explicit TB4_RGB_RES=360 switches (field.sh sets it for the wired path); everything else keeps 0.05.
# A named arm sets the complete solver parameter JSON and requires a separately configured 720p RGB camera.
# Raised arms also require the installed tb4_raised_snapshot Nav2 plugin. Example:
# TB4_RGB_RES=720 TB4_RESEARCH_PROFILE=R720NearFace bash ~/tb4_demo/field.sh start-real
_tb4_load_profile() {
  local close=0.05 t1_clear=0.23 arm='' extra=''
  local face='"arrival_face_yaw":true,"arrival_face_range_m":1.9,"arrival_face_max_turn_s":3.0'
  local track='"marker_reacquire":true,"reverse_scan_guard":true'
  local raised='"raised_costmap":true,"raised_min_z":0.3'
  case "${TB4_RESEARCH_PROFILE-}" in
    ''|R720)            ;;
    R720NearFace)       arm=$face ;;
    R720RouteTrackGuard) arm='"surface_route":true,'"$track" ;;
    R720TransitTrack)   arm="$face"',"transit_surface_glance":true,'"$track" ;;
    R720SweepTrack)     arm='"surface_route_interleaved":true,'"$track" ;;
    R720Raised)         arm=$raised ;;
    R720Structure)      arm='"structure_survey":true,'"$track" ;;
    R720FaceRaised)     arm="$face,$raised" ;;
    R720Outline)        arm="$face,$raised"',"outline_inspection":true' ;;
    R720OutlineBounded) arm="$face,$raised"',"outline_inspection":true,"structure_pair_retire":true' ;;
    R720OpticalAlignment) arm="$face,$raised"',"outline_inspection":true,"structure_pair_retire":true,"optical_structure_alignment":true' ;;
    R720OpticalShortLocal) arm="$face,$raised"',"outline_inspection":true,"structure_pair_retire":true,"optical_structure_alignment":true,"local_view_max_streak":1' ;;
    R720ShortLocalNear) arm="$face,$raised"',"outline_inspection":true,"structure_pair_retire":true,"optical_structure_alignment":true,"local_view_max_streak":1,"near_sector":true,"near_sector_record":true' ;;
    R720ShortLocalNearPublishedRetry) arm="$face,$raised"',"outline_inspection":true,"structure_pair_retire":true,"optical_structure_alignment":true,"local_view_max_streak":1,"near_sector":true,"near_sector_record":true,"motion_published_retry":true' ;;
    R720ShortLocalNearPublishedGuard) arm="$face,$raised"',"outline_inspection":true,"structure_pair_retire":true,"local_view_max_streak":1,"near_sector":true,"near_sector_record":true,"motion_published_retry":true,"clutter_navigation":true,"prefer_unvisited":true,"bumper_escape":true,"mac_aruco_nano":true,"raised_clearance_max_z":0.45,"raised_clearance_path_check":true,"tiered_soft_fallback":true,"raised_clearance_starve_s":30.0,"tsp_exploration":true,"tsp_frontier_only":false,"tsp_local_radius":5.0,"tsp_local_max_streak":3,"tsp_coverage":true,"global_view_every":3,"frontier_split_span":2.5,"scan_dwell":0.75,"irls_marker_fusion":true,"scan_goal_clearance":0.40,"goal_prefilter":"all","drive_by_mode":"adaptive","drive_by_scan_min_rays":12,"drive_by_skip_confirm_scan":true,"drive_by_explore_scan":true,"outline_frontier_cooldown_s":24.0,"outline_frontier_max_path_m":3.5,"outline_frontier_max_goals":6,"revisit_gaussian_radius":2.0,"confirmed_repel_radius":2.0' ;;
    R720DriveByAdaptive) arm="$face,$raised"',"outline_inspection":true,"structure_pair_retire":true,"local_view_max_streak":1,"near_sector":true,"near_sector_record":true,"motion_published_retry":true,"clutter_navigation":true,"prefer_unvisited":true,"bumper_escape":true,"mac_aruco_nano":true,"raised_clearance_max_z":0.45,"raised_clearance_path_check":true,"tiered_soft_fallback":true,"raised_clearance_starve_s":30.0,"tsp_exploration":true,"tsp_frontier_only":false,"tsp_local_radius":5.0,"tsp_local_max_streak":3,"tsp_coverage":true,"global_view_every":3,"frontier_split_span":2.5,"scan_dwell":0.75,"irls_marker_fusion":true,"scan_goal_clearance":0.40,"goal_prefilter":"all","drive_by_mode":"adaptive","drive_by_scan_min_rays":14,"drive_by_skip_confirm_scan":true,"revisit_gaussian_radius":2.5,"confirmed_repel_radius":2.5' ;;
    *) printf 'Unknown TB4_RESEARCH_PROFILE: %s\n' "$TB4_RESEARCH_PROFILE" >&2; return 2 ;;
  esac
  if [[ -n ${TB4_RESEARCH_PROFILE-} ]]; then
    if [[ ${TB4_RGB_RES-} != 720 ]]; then
      printf '%s requires explicit TB4_RGB_RES=720\n' "$TB4_RESEARCH_PROFILE" >&2
      return 2
    fi
    extra=',"tiered_switch_s":300.0'"${arm:+,$arm}"
  elif [[ ${TB4_RGB_RES-} == 360 ]]; then
    close=0.10
  fi
  export TB4_AUTOPILOT_PARAMS='{"scan_policy":"sector","weave":true,"furniture_end_looks":true,"size_agnostic":false,"phone_gate":false,"marker_size_min":0.15,"marker_size_max":0.25,"seen_size_m":'"$close"',"end_size_m":'"$close"',"tiered_seen":true,"tier1_raised_clearance_m":'"$t1_clear$extra"'}'
  if [[ -n ${TB4_RESEARCH_PROFILE-} ]]; then
    printf 'TB4_RESEARCH_PROFILE=%s TB4_AUTOPILOT_PARAMS=%s\n' "$TB4_RESEARCH_PROFILE" "$TB4_AUTOPILOT_PARAMS" >&2
  fi
}
_tb4_load_profile || { unset -f _tb4_load_profile; return 2; }
unset -f _tb4_load_profile
case "${TB4_RESEARCH_PROFILE:-}" in
  R720ShortLocalNearPublishedGuard)
    # Keep 0.21 m inflation clearance, smooth RPP + rolling transit, and verified R1128-opt c7b_full_1128 defaults.
    export TB4_INFLATION_RADIUS="${TB4_INFLATION_RADIUS:-0.21}"
    export TB4_ADAPTIVE_VELOCITY="${TB4_ADAPTIVE_VELOCITY:-1}"
    export TB4_TRANSIT_XY_TOL="${TB4_TRANSIT_XY_TOL:-0.25}"
    ;;
  R720DriveByAdaptive)
    # Continuous adaptive drive-by profile with Gaussian revisit memory and wider curve-tracking angle (3090_challenge hard8: 6/8 560/600 0 col).
    export TB4_INFLATION_RADIUS="${TB4_INFLATION_RADIUS:-0.21}"
    export TB4_ADAPTIVE_VELOCITY="${TB4_ADAPTIVE_VELOCITY:-1}"
    export TB4_TRANSIT_XY_TOL="${TB4_TRANSIT_XY_TOL:-0.25}"
    export TB4_ROTATE_MIN_ANGLE="${TB4_ROTATE_MIN_ANGLE:-0.90}"
    ;;
  *)
    export TB4_INFLATION_RADIUS="${TB4_INFLATION_RADIUS:-0.175}"
    ;;
esac
# Use Create 3's normal-mode straight-line limit, <0.45 rad/s blur threshold, and 0.30 rad/s scan spin.
TB4_IMPROVED_RUN=(--speed 0.306 --max-w 0.40 --scan-w 0.30 --targets 3 --time-limit 600 --view-rules v13)
