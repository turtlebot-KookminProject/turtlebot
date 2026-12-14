#!/usr/bin/env bash
# Offline only. Extract the actual arm selector, never execute field.sh, demo.sh or startup.
set -euo pipefail
demo=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$demo/.." && pwd)
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
sed -n '/^    case "[$]{TB4_FIELD_ARM:-/,/^    esac$/p' "$root/field.sh" > "$scratch/arm_case.bash"
[[ -s "$scratch/arm_case.bash" ]] || exit 1
run_field() {
  local arm=$1 capture=$2
  shift 2
  env -i PATH="$PATH" HOME="$scratch" TB4_TEST_CAPTURE="$capture" TB4_RGB_RES=720 \
    TB4_RESEARCH_PROFILE=R720ShortLocalNearPublishedGuard ${arm:+TB4_FIELD_ARM="$arm"} "$@" \
    bash -e -c 'cd "$1"; source ./improved_profile.bash 2>/dev/null; source "$2"; python3 - "${TB4_IMPROVED_RUN[@]}" > "$TB4_TEST_CAPTURE"' _ "$demo" "$scratch/arm_case.bash" <<'PY'
import json, os, sys
print(json.dumps({"args": sys.argv[1:], "params": json.loads(os.environ["TB4_AUTOPILOT_PARAMS"]),
                  "env": {k: v for k, v in os.environ.items() if k.startswith("TB4_")}}, sort_keys=True))
PY
}
run_field "" "$scratch/v45.json"
run_field v45_all "$scratch/explicit.json"
run_field v46_all "$scratch/v46.json" 2>"$scratch/v46.log"
grep -Fq 'unseen face yaw OFF' "$scratch/v46.log"
run_field v46_all "$scratch/p0.json" TB4_V46_P1_ENABLED=0 TB4_V46_TIER1_HOP_SUMMARY_LOG=0
run_field v46_all "$scratch/single.json" TB4_V46_P1_ENABLED=0 TB4_V46_FAR_BEARING_PASSIVE_BIAS=1
if run_field v46_all "$scratch/bad.json" TB4_V46_P1_ENABLED=maybe 2>/dev/null; then exit 1; fi
if run_field v46_all "$scratch/bad.json" TB4_V46_RELOOK_REAPPROACH_ONCE=2 2>/dev/null; then exit 1; fi
run_field v45_all "$scratch/disabled.json" TB4_CPP_VIS=0 TB4_TIMEOUT_PROMOTE_CANDIDATES=0
run_field clean_rp40_v2 "$scratch/v2.json"
run_field clean_rp40 "$scratch/default.json"
run_field field7 "$scratch/field7.json"
run_field profile "$scratch/profile_arm.json"
if run_field unknown "$scratch/rejected.json" 2>/dev/null; then exit 1; fi
TB4_RGB_RES=720 TB4_RESEARCH_PROFILE=R720ShortLocalNearPublishedGuard \
  bash -c 'source "$1/improved_profile.bash" 2>/dev/null; printf %s "$TB4_AUTOPILOT_PARAMS"' _ "$demo" > "$scratch/profile.json"
# 11/28 run-7 values: F7_PARAMS from the caller (e.g. generated from 8365d91), else the value recorded in field_arm_field7.bash
if [[ -n ${F7_PARAMS:-} ]]; then printf %s "$F7_PARAMS" > "$scratch/f7_expected.json"
else TB4_RGB_RES=720 TB4_RESEARCH_PROFILE=R720ShortLocalNearPublishedGuard \
  bash -c 'source "$1/field_arm_field7.bash" 2>/dev/null; printf %s "$TB4_AUTOPILOT_PARAMS"' _ "$demo" > "$scratch/f7_expected.json"; fi
python3 - "$demo/field_arms/cand_hc_combo_v113_clean_rp40.json" "$scratch" "$demo/field_arms/cand_hc_combo_v113_clean_rp40_v2.json" <<'PY'
import json, sys
arm = json.load(open(sys.argv[1]))
arm2 = json.load(open(sys.argv[3]))
d = sys.argv[2]
base = json.load(open(f"{d}/profile.json"))
cap = json.load(open(f"{d}/default.json"))
f7 = json.load(open(f"{d}/field7.json"))
# sim runner mapping, run_isaac_1128.py:301-302 and :322
expected = dict(base)
over = {"mac_aruco_nano": True}
over.update(arm["overrides"])
expected.update(over)
def flag(args, name):
    return float(args[args.index(name) + 1])
errors = []
if cap["params"] != expected:
    keys = sorted(set(cap["params"]) | set(expected))
    errors.append(("params", [(k, cap["params"].get(k), expected.get(k)) for k in keys if cap["params"].get(k) != expected.get(k)]))
bad_env = {k: (cap["env"].get(k), v) for k, v in arm["extra_env"].items() if cap["env"].get(k) != str(v)}
if bad_env:
    errors.append(("extra_env", bad_env))
for name, want in (("--speed", 0.306), ("--max-w", arm["max_w"]), ("--scan-w", arm["scan_w"])):
    if abs(flag(cap["args"], name) - want) > 1e-9:
        errors.append((name, flag(cap["args"], name), want))
if cap["env"].get("TB4_RESEARCH_PROFILE") != arm["research_profile"] or cap["env"].get("TB4_RGB_RES") != "720":
    errors.append(("profile", cap["env"].get("TB4_RESEARCH_PROFILE"), cap["env"].get("TB4_RGB_RES")))
f7_expected = json.loads(open(f"{d}/f7_expected.json").read())
if f7["params"] != f7_expected or flag(f7["args"], "--scan-w") != 0.30 or flag(f7["args"], "--max-w") != 0.40:
    errors.append(("field7", "TB4_FIELD_ARM=field7 does not reproduce the 11/28 run-7 parameters"))
if (f7["env"].get("TB4_INFLATION_RADIUS"), f7["env"].get("TB4_TRANSIT_XY_TOL")) != ("0.21", "0.25"):
    errors.append(("field7", "Nav2 env differs from 11/28"))
if any(k in f7["env"] for k in ("TB4_NAV2_STACK", "TB4_ROBOT_RADIUS", "TB4_SLAM_ANGLE_VAR")):
    errors.append(("field7", "arm environment leaked into the field7 path"))
v2 = json.load(open(f"{d}/v2.json"))
expected_v2 = dict(expected)
expected_v2.update(arm2["v2_overrides"])
if v2["params"] != expected_v2:
    keys = sorted(set(v2["params"]) | set(expected_v2))
    errors.append(("v2 params", [(k, v2["params"].get(k), expected_v2.get(k)) for k in keys if v2["params"].get(k) != expected_v2.get(k)]))
v2_diff = sorted(k for k in set(v2["params"]) | set(cap["params"]) if v2["params"].get(k) != cap["params"].get(k))
if v2_diff != sorted(arm2["v2_overrides"]):
    errors.append(("v2 vs clean_rp40 params differ outside v2_overrides", v2_diff))
v2_env = arm2.get("v2_extra_env", {})
if arm2["overrides"] != dict(arm["overrides"], **arm2["v2_overrides"]) or arm2["extra_env"] != dict(arm["extra_env"], **v2_env):
    errors.append(("v2 json", "is not clean_rp40 + v2_overrides + v2_extra_env"))
bad_v2_env = {k: (v2["env"].get(k), v) for k, v in arm2["extra_env"].items() if v2["env"].get(k) != str(v)}
if bad_v2_env:
    errors.append(("v2 extra_env", bad_v2_env))
if arm2["v2_overrides"].get("start_escape_restore_radius_m") != float(v2["env"].get("TB4_ROBOT_RADIUS", "nan")):
    errors.append(("v2 start_escape_restore_radius_m != TB4_ROBOT_RADIUS", arm2["v2_overrides"].get("start_escape_restore_radius_m"), v2["env"].get("TB4_ROBOT_RADIUS")))
env_diff = sorted(k for k in set(v2["env"]) | set(cap["env"]) if v2["env"].get(k) != cap["env"].get(k))
if env_diff != sorted(["TB4_AUTOPILOT_PARAMS", "TB4_FIELD_ARM", "TB4_FIELD_ARM_NAME", "TB4_TEST_CAPTURE", *v2_env]):  # params checked above
    errors.append(("v2 vs clean_rp40 env", env_diff))
if v2["args"] != cap["args"]:
    errors.append(("v2 vs clean_rp40 args", v2["args"], cap["args"]))
if v2["env"].get("TB4_FIELD_ARM_NAME") != arm2["arm"] or v2["env"].get("TB4_FIELD_ARM") != "clean_rp40_v2":
    errors.append(("explicit v2", v2["env"].get("TB4_FIELD_ARM_NAME")))
profile = json.load(open(f"{d}/profile_arm.json"))
if profile["env"].get("TB4_FIELD_ARM_NAME") != "improved_profile_only" or profile["params"] != base:
    errors.append(("profile", "profile branch differs from improved_profile.bash"))
expected_v45 = dict(expected_v2, track_dead_far_reseed=True, pull_preempt_refund=True,
                    stale_far_retrace=True, toohigh_near_only=True, flex_hop_bounds=True, flex_idle_coverage=True,
                    report_depth_inv_bias_k=0.0573, motion_published_retry=True, motion_exposure_sync=True,
                    motion_wiener_gray=True, motion_exposure_sec=0.010, marker_hints=False,
                    nflb_local_escape_streak=5, timeout_promote_candidates=True)
v46 = json.load(open(f"{d}/v46.json"))
p1 = ("arrival_marker_relook_once", "relook_reapproach_once", "nflb_turn_cost_and_skip_guard",
      "far_bearing_passive_bias", "unexplored_region_unblock_retry_once")
policy = dict(expected_v45, timeout_promote_skip_on_abort=True, run_meta_diagnostics_enabled=True,
              tier1_hop_summary_log=True, nflb_unseen_face_yaw_bias=False)
assert v46["params"] == dict(policy, **dict.fromkeys(p1, True))
assert all(v46["env"][key] == "1" for key in ("TB4_CPP_VIS", "TB4_SLIM_RVIZ", "TB4_LAPTOP_SFX"))
assert v46["env"]["TB4_FIELD_ARM"] == "v46_all"
p0 = dict(policy, **dict.fromkeys(p1, False))
assert json.load(open(f"{d}/p0.json"))["params"] == dict(p0, tier1_hop_summary_log=False)
assert json.load(open(f"{d}/single.json"))["params"] == dict(p0, far_bearing_passive_bias=True)
assert v46["args"] == v2["args"]
assert v46["env"]["TB4_FIELD_ARM_NAME"] == "cand_hc_combo_v113_clean_rp40_v46_all"
for name, switch in (("v45", "1"), ("explicit", "1"), ("disabled", "0")):
    actual = json.load(open(f"{d}/{name}.json"))
    wanted = dict(expected_v45, timeout_promote_candidates=switch == "1")
    if actual["params"] != wanted or actual["args"] != v2["args"]:
        errors.append((name, "unexpected v45 parameters or changed run arguments"))
    expected_env = dict(v2["env"], TB4_FIELD_ARM_NAME="cand_hc_combo_v113_clean_rp40_v45_all",
                        TB4_FIELD_ARM="v45_all", TB4_CPP_VIS=switch, TB4_TIMEOUT_PROMOTE_CANDIDATES=switch,
                        TB4_TEST_CAPTURE=f"{d}/{name}.json", TB4_AUTOPILOT_PARAMS=actual["env"]["TB4_AUTOPILOT_PARAMS"])
    if name == "v45":
        del expected_env["TB4_FIELD_ARM"]
        default = actual
    if actual["env"] != expected_env:
        errors.append((name, "unexpected arm environment", sorted(set(actual["env"].items()) ^ set(expected_env.items()))))
print(json.dumps({"v2_arm": v2["env"].get("TB4_FIELD_ARM_NAME"), "v2_minus_clean_rp40": {k: v2["params"].get(k) for k in v2_diff},
                  "v2_env_minus_clean_rp40": {k: v2["env"].get(k) for k in v2_env}}, indent=1))
print(json.dumps({"default_arm": default["env"].get("TB4_FIELD_ARM_NAME"), "params_keys": len(default["params"]),
                  "override_keys": len(over), "extra_env_keys": len(arm["extra_env"]),
                  "args_default": default["args"], "args_field7": f7["args"], "errors": errors}, indent=1))
sys.exit(1 if errors else 0)
PY
echo "test_field_arm: PASS"
