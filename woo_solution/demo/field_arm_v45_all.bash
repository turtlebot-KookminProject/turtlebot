#!/usr/bin/env bash
# Sourced after improved_profile.bash. Keep the v2 motion, footprint and camera contract.
_v45_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd) || return 2
source "$_v45_dir/field_arm_clean_rp40_v2.bash" 2>/dev/null || {
  unset _v45_dir
  echo "v45_all requires clean_rp40_v2 with R720ShortLocalNearPublishedGuard and 720p RGB" >&2
  return 2
}
unset _v45_dir

export TB4_CPP_VIS="${TB4_CPP_VIS:-1}"
export TB4_TIMEOUT_PROMOTE_CANDIDATES="${TB4_TIMEOUT_PROMOTE_CANDIDATES:-1}"
TB4_AUTOPILOT_PARAMS="$(python3 - <<'PY'
import json
import os

params = json.loads(os.environ["TB4_AUTOPILOT_PARAMS"])
params.update(
    track_dead_far_reseed=True,
    pull_preempt_refund=True,
    stale_far_retrace=True,
    toohigh_near_only=True,
    flex_hop_bounds=True,
    flex_idle_coverage=True,
    report_depth_inv_bias_k=0.0573,
    motion_published_retry=True,
    motion_exposure_sync=True,
    motion_wiener_gray=True,
    motion_exposure_sec=0.010,
    marker_hints=False,
    nflb_local_escape_streak=5,
    timeout_promote_candidates=os.environ["TB4_TIMEOUT_PROMOTE_CANDIDATES"] == "1",
)
print(json.dumps(params, allow_nan=False))
PY
)" || return 2
export TB4_AUTOPILOT_PARAMS
export TB4_FIELD_ARM_NAME=cand_hc_combo_v113_clean_rp40_v45_all
printf 'field arm %s · 720p · max_w/scan_w 0.40/0.40 · radius/inflation 0.22/0.40 · S3 + flex · depth 0.0573 · Wiener 10 ms · K3 active 5 · CPP %s · promotion %s\n' \
  "$TB4_FIELD_ARM_NAME" "$TB4_CPP_VIS" "$TB4_TIMEOUT_PROMOTE_CANDIDATES" >&2
