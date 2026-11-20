#!/usr/bin/env bash
# Shared exploration profile for the normal and studio-glass modes.
# Only the studio mode adds the glass-wall guard.
export TB4_AUTOPILOT_PARAMS='{"scan_policy":"sector","weave":true,"furniture_end_looks":true,"size_agnostic":false,"phone_gate":false,"marker_size_min":0.15,"marker_size_max":0.25,"seen_size_m":0.05,"end_size_m":0.05,"tiered_seen":true,"tier1_raised_clearance_m":0.23}'
export TB4_INFLATION_RADIUS="${TB4_INFLATION_RADIUS:-0.175}"   # costmap no-go band; see make_params.py
TB4_IMPROVED_RUN=(--speed 0.30 --max-w 0.7 --scan-w 0.7 --targets 3 --time-limit 600 --view-rules v13)
