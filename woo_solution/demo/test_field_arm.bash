#!/usr/bin/env bash
# Offline: bash demo/test_field_arm.bash
# Runs the real field.sh start-real (cleanup, dashboard and preflight off; demo.sh replaced by a capture stub) and checks:
#   1. default arm  == the sim runner's mapping (run_isaac_1128.py:300-332) of field_arms/cand_hc_combo_v113_clean_rp40.json:
#      TB4_AUTOPILOT_PARAMS = improved_profile.bash params + {"mac_aruco_nano": true} + arm overrides,
#      every arm extra_env value exported, --speed 0.306 --max-w 0.40 --scan-w 0.40;
#   2. TB4_FIELD_ARM=field7 == the 11/28 run-7 values (8365d91 improved_profile.bash output, --scan-w 0.30, no arm env);
#      the expected JSON is passed as F7_PARAMS by the caller or taken from field_arm_field7.bash.
set -euo pipefail
demo=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$demo/.." && pwd)
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
home="$scratch/home"
mkdir -p "$home/tb4_demo/demo"
cp "$root/field.sh" "$home/tb4_demo/field.sh"
cp "$demo/improved_profile.bash" "$demo/field_arm_clean_rp40.bash" "$demo/field_arm_field7.bash" "$home/tb4_demo/demo/"
cat > "$home/tb4_demo/demo/demo.sh" <<'STUB'
#!/usr/bin/env bash
python3 - "$@" > "$TB4_TEST_CAPTURE" <<'PY'
import json, os, sys
print(json.dumps({"args": sys.argv[1:], "params": json.loads(os.environ["TB4_AUTOPILOT_PARAMS"]),
                  "env": {k: v for k, v in os.environ.items() if k.startswith("TB4_")}}, sort_keys=True))
PY
STUB
chmod +x "$home/tb4_demo/demo/demo.sh"
run_field() {  # $1 = TB4_FIELD_ARM value ('' = unset), $2 = capture file
  env -i PATH="$PATH" HOME="$home" TB4_TEST_CAPTURE="$2" TB4_NO_CLEANUP=1 TB4_NO_DASH=1 TB4_NO_RVIZ=1 \
    TB4_FASTDDS_PROFILE=/dev/null ${1:+TB4_FIELD_ARM=$1} bash "$home/tb4_demo/field.sh" start-real
}
run_field "" "$scratch/default.json"
run_field field7 "$scratch/field7.json"
TB4_RGB_RES=720 TB4_RESEARCH_PROFILE=R720ShortLocalNearPublishedGuard \
  bash -c 'source "$1/improved_profile.bash" 2>/dev/null; printf %s "$TB4_AUTOPILOT_PARAMS"' _ "$demo" > "$scratch/profile.json"
# 11/28 run-7 values: F7_PARAMS from the caller (e.g. generated from 8365d91), else the value recorded in field_arm_field7.bash
if [[ -n ${F7_PARAMS:-} ]]; then printf %s "$F7_PARAMS" > "$scratch/f7_expected.json"
else TB4_RGB_RES=720 TB4_RESEARCH_PROFILE=R720ShortLocalNearPublishedGuard \
  bash -c 'source "$1/field_arm_field7.bash" 2>/dev/null; printf %s "$TB4_AUTOPILOT_PARAMS"' _ "$demo" > "$scratch/f7_expected.json"; fi
python3 - "$demo/field_arms/cand_hc_combo_v113_clean_rp40.json" "$scratch" <<'PY'
import json, sys
arm = json.load(open(sys.argv[1]))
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
print(json.dumps({"default_arm": cap["env"].get("TB4_FIELD_ARM_NAME"), "params_keys": len(cap["params"]),
                  "override_keys": len(over), "extra_env_keys": len(arm["extra_env"]),
                  "args_default": cap["args"], "args_field7": f7["args"], "errors": errors}, indent=1))
sys.exit(1 if errors else 0)
PY
echo "test_field_arm: PASS"
