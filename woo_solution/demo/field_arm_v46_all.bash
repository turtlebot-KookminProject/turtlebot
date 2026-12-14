#!/usr/bin/env bash
# Explicit opt-in. Disable all P1 options or a subset for paired offline trials.
_v46_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd) || return 2
source "$_v46_dir/field_arm_v45_all.bash" || return 2
unset _v46_dir
TB4_AUTOPILOT_PARAMS="$(python3 - <<'PY'
import json
import os

params = json.loads(os.environ["TB4_AUTOPILOT_PARAMS"])
p1 = (
    "arrival_marker_relook_once", "relook_reapproach_once",
    "nflb_turn_cost_and_skip_guard", "far_bearing_passive_bias",
    "unexplored_region_unblock_retry_once",
)
flags = ("timeout_promote_skip_on_abort", "run_meta_diagnostics_enabled", "tier1_hop_summary_log", *p1)
group = os.getenv("TB4_V46_P1_ENABLED", "1")
if group not in ("0", "1"):
    raise SystemExit("TB4_V46_P1_ENABLED must be 0 or 1")
for key in flags:
    name = "TB4_V46_" + key.upper()
    value = os.getenv(name, group if key in p1 else "1")
    if value not in ("0", "1"):
        raise SystemExit(name + " must be 0 or 1")
    params[key] = value == "1"
params["nflb_unseen_face_yaw_bias"] = False
print(json.dumps(params, allow_nan=False))
PY
)" || return 2
export TB4_AUTOPILOT_PARAMS
export TB4_FIELD_ARM=v46_all
export TB4_FIELD_ARM_NAME=cand_hc_combo_v113_clean_rp40_v46_all
export TB4_SLIM_RVIZ="${TB4_SLIM_RVIZ:-1}"
export TB4_LAPTOP_SFX="${TB4_LAPTOP_SFX:-1}"
printf 'field arm %s · P1 group default %s · unseen face yaw OFF\n' \
  "$TB4_FIELD_ARM_NAME" "${TB4_V46_P1_ENABLED:-1}" >&2
