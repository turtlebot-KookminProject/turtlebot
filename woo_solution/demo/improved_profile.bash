#!/usr/bin/env bash
# Shared exploration profile for the normal and studio-glass modes.
# Only the studio mode adds the glass-wall guard.
# Close-range marker size (seen_size_m, end_size_m). A wall counts as read from fx*size/22 px away, but not from closer
# than the 1.71 m framing distance. At 640x360 (fx 509) 0.05 m reads only to 1.16 m: the close stage never records a
# wall and never offers a goal (field run 20261120_201857: close_cells 0, candidates_t2 0 for the whole run; SIL at
# 360p over the 72 gate conditions: 82/144 with 0.05, 169/216 with 0.10). 0.10 m at 360p reads to 2.31 m, the range
# 0.05 m has at 720p.
# Only an explicit TB4_RGB_RES=360 switches (field.sh sets it for the wired path); everything else keeps 0.05.
case "${TB4_RGB_RES-}" in 360) tb4_close=0.10 ;; *) tb4_close=0.05 ;; esac
export TB4_AUTOPILOT_PARAMS='{"scan_policy":"sector","weave":true,"furniture_end_looks":true,"size_agnostic":false,"phone_gate":false,"marker_size_min":0.15,"marker_size_max":0.25,"seen_size_m":'"$tb4_close"',"end_size_m":'"$tb4_close"',"tiered_seen":true,"tier1_raised_clearance_m":0.23}'
unset tb4_close
export TB4_INFLATION_RADIUS="${TB4_INFLATION_RADIUS:-0.175}"   # costmap no-go band; see make_params.py
TB4_IMPROVED_RUN=(--speed 0.30 --max-w 0.7 --scan-w 0.7 --targets 3 --time-limit 600 --view-rules v13)
