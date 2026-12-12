#!/usr/bin/env bash
# Offline: bash demo/test_improved_profile.bash [directory containing installed field.sh and sim_mac.sh]
set -euo pipefail
demo=$(cd "$(dirname "$0")" && pwd)
wrappers=${1:-"$demo/.."}
wrappers=$(cd "$wrappers" && pwd)

python3 - "$demo/improved_profile.bash" <<'PY'
import json
import os
import subprocess
import sys

profile = sys.argv[1]
base = dict(scan_policy='sector', weave=True, furniture_end_looks=True, size_agnostic=False,
            phone_gate=False, marker_size_min=.15, marker_size_max=.25, tiered_seen=True,
            tier1_raised_clearance_m=.23, seen_size_m=.05, end_size_m=.05)
face = dict(arrival_face_yaw=True, arrival_face_range_m=1.9, arrival_face_max_turn_s=3.)
track = dict(marker_reacquire=True, reverse_scan_guard=True)
raised = dict(raised_costmap=True, raised_min_z=.3)
arms = {
    'R720': {}, 'R720NearFace': face, 'R720Raised': raised, 'R720FaceRaised': dict(face, **raised),
    'R720RouteTrackGuard': dict(track, surface_route=True),
    'R720TransitTrack': dict(face, **track, transit_surface_glance=True),
    'R720SweepTrack': dict(track, surface_route_interleaved=True),
    'R720Structure': dict(track, structure_survey=True),
    'R720Outline': dict(face, **raised, outline_inspection=True),
    'R720OutlineBounded': dict(face, **raised, outline_inspection=True, structure_pair_retire=True),
}
def load(name=None, res=None):
    env = {k:v for k,v in os.environ.items() if not k.startswith(('TB4_', 'BASH_ENV'))}
    if name is not None:
        env['TB4_RESEARCH_PROFILE'] = name
    if res is not None:
        env['TB4_RGB_RES'] = res
    return subprocess.run(['/bin/bash', '-eu', '-c',
        'source "$1"; printf "%s\n" "$TB4_AUTOPILOT_PARAMS" "${TB4_RGB_RES-unset}" "$TB4_INFLATION_RADIUS" "${TB4_ADAPTIVE_VELOCITY-unset}" "${TB4_TRANSIT_XY_TOL-unset}" "${TB4_ROTATE_MIN_ANGLE-unset}" "${TB4_FAILURE_TOLERANCE-unset}" "${TB4_MIN_LOOKAHEAD_DIST-unset}" "${TB4_MIN_APPROACH_SPEED-unset}"',
        'test-profile', profile], env=env, capture_output=True, text=True)
for name, changes in [(None, {}), *arms.items()]:
    for res in (('720',) if name else (None, '360', '720', '1080')):
        r = load(name, res)
        assert r.returncode == 0, r.stderr
        params, camera, radius, adaptive, transit_tol, rot_min, fail_tol, min_la, min_app = r.stdout.splitlines()
        expected = dict(base)
        if name:
            expected.update(tiered_switch_s=300., **changes)
        elif res == '360':
            expected.update(seen_size_m=.10, end_size_m=.10)
        assert json.dumps(json.loads(params),sort_keys=True) == json.dumps(expected,sort_keys=True), name
        assert camera == (res or 'unset') and radius == '0.175'
        assert adaptive == 'unset' and transit_tol == 'unset' and rot_min == 'unset'
        assert fail_tol == 'unset' and min_la == 'unset' and min_app == 'unset'
for name, res in [('typo','720'), ('R720FaceRaised',None), ('R720FaceRaised','360'), ('R720','1080'), ('R720Outline',None), ('R720Outline','360'),
                  ('R720OutlineBounded',None), ('R720OutlineBounded','360'), ('R720OutlineBounded','1080')]:
    r = load(name, res)
    assert r.returncode == 2 and name in r.stderr and not r.stdout

r = load('R720ShortLocalNearPublishedGuard', '720')
assert r.returncode == 0, r.stderr
params, camera, radius, adaptive, transit_tol, rot_min, fail_tol, min_la, min_app = r.stdout.splitlines()
gp = json.loads(params)
assert camera == '720' and radius == '0.21', (camera, radius)
assert adaptive == '1' and transit_tol == '0.25' and rot_min == 'unset', (adaptive, transit_tol, rot_min)
assert fail_tol == 'unset' and min_la == 'unset' and min_app == 'unset', (fail_tol, min_la, min_app)
assert gp['tier1_raised_clearance_m'] == 0.23 and gp['raised_clearance_max_z'] == 0.45, gp
assert gp['raised_clearance_path_check'] is True and gp['tiered_soft_fallback'] is True and gp['raised_clearance_starve_s'] == 30.0, gp
assert gp['tsp_exploration'] is True and gp['tsp_frontier_only'] is False and gp['irls_marker_fusion'] is True, gp
assert gp['tsp_coverage'] is True and gp['tsp_local_radius'] == 5.0 and gp['tsp_local_max_streak'] == 3 and gp['global_view_every'] == 3, gp
assert gp['frontier_split_span'] == 2.5 and gp['scan_dwell'] == 0.75, gp
assert gp['scan_goal_clearance'] == 0.40 and gp['goal_prefilter'] == 'all', gp
assert gp['drive_by_mode'] == 'adaptive' and gp['drive_by_scan_min_rays'] == 12 and gp['drive_by_skip_confirm_scan'] is True, gp
assert gp['drive_by_explore_scan'] is True and gp['outline_frontier_cooldown_s'] == 24.0, gp
assert gp['outline_frontier_max_path_m'] == 3.5 and gp['outline_frontier_max_goals'] == 6, gp
assert gp['revisit_gaussian_radius'] == 2.0 and gp['confirmed_repel_radius'] == 2.0, gp
for removed in ('recovery_swept_handoff', 'optical_structure_alignment'):
    assert removed not in gp, removed

r_db = load('R720DriveByAdaptive', '720')
assert r_db.returncode == 0, r_db.stderr
p_db, c_db, rad_db, ad_db, tol_db, rot_db, fail_db, la_db, app_db = r_db.stdout.splitlines()
gp_db = json.loads(p_db)
assert c_db == '720' and rad_db == '0.21' and ad_db == '1' and tol_db == '0.25' and rot_db == '0.90'
assert fail_db == 'unset' and la_db == 'unset' and app_db == 'unset'
assert gp_db['drive_by_mode'] == 'adaptive' and gp_db['drive_by_scan_min_rays'] == 14 and gp_db['drive_by_skip_confirm_scan'] is True
assert gp_db['revisit_gaussian_radius'] == 2.5 and gp_db['confirmed_repel_radius'] == 2.5
PY

# Run the normal wrapper branches, intercepting the installed path and the final start command.
# An empty working directory and command search path isolate the wrapper from installed executables.
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
ln -s "$demo/improved_profile.bash" "$scratch/improved_profile.bash"
start_args=(--speed 0.306 --max-w 0.40 --scan-w 0.30 --targets 3 --time-limit 600 --view-rules v13)
check_start() {
  [[ $# == ${#expected[@]} ]] || exit 1
  local word
  for word in "${expected[@]}"; do [[ "$1" == "$word" ]] || exit 1; shift; done
  [[ "$TB4_AUTOPILOT_PARAMS" == "$expected_params" && "$TB4_INFLATION_RADIUS" == 0.24 ]] || exit 1
  printf 'captured %s\n' "$wrapper"
}
wrapper_start() (
  local wrapper=$1 mode=$2 res=$3 name=$4
  unset TB4_RESEARCH_PROFILE TB4_RGB_RES TB4_SIL_ARGS
  [[ -z $name ]] || export TB4_RESEARCH_PROFILE=$name
  [[ -z $res ]] || export TB4_RGB_RES=$res
  export TB4_INFLATION_RADIUS=0.24
  local expected_params
  expected_params=$(export TB4_RESEARCH_PROFILE=${name:-R720ShortLocalNearPublishedGuard}; TB4_RGB_RES=${res:-720}; builtin source "$demo/improved_profile.bash"; printf %s "$TB4_AUTOPILOT_PARAMS")
  local expected=(start "${start_args[@]}" --record)
  [[ $mode != start ]] || expected+=(--dev-glass-guard)
  export TB4_NO_CLEANUP=1 TB4_NO_DASH=1 TB4_SKIP_PRE=1
  export TB4_FIELD_ARM=profile  # 2026-12-12: these assertions cover improved_profile.bash alone; demo/test_field_arm.bash checks the field arms
  # Only shell builtins and the interceptors below are available to the wrapper.
  PATH="$scratch"
  uname() { printf 'Linux\n'; }
  cd() { [[ "$1" == "$HOME/tb4_demo/demo" ]] || exit 1; builtin cd "$scratch"; }
  mkdir() { [[ "$*" == "-p $HOME/tb4_demo/sim_runs" ]] || exit 1; }
  source() {
    case "$1" in
      ./improved_profile.bash) builtin source "$1" ;;
      "$HOME/tb4_demo/demo/improved_profile.bash") builtin source "$scratch/improved_profile.bash" ;;
      "$HOME/tb4_demo/demo/demo_env.bash") : ;;
      *) exit 1 ;;
    esac
  }
  function ./demo.sh { check_start "$@"; }
  exec() {
    [[ "$1" == bash && "$2" == "$0" ]] || exit 1
    shift 2
    check_start "$@"
    [[ "$TB4_SIL_ARGS" == "$camera_args" ]] || exit 1
  }
  if [[ $wrapper == field.sh ]]; then
    builtin source "$wrappers/$wrapper" "$mode"
  else
    local cam=raw camera_args='--camera-res 640x360 --depth-res same --camera-jpeg 0 --depth-holes passive'
    if [[ ${res:-720} == 720 ]]; then
      cam=rgbjpeg
      camera_args='--camera-res 1280x720 --depth-res 640x360 --camera-jpeg 80 --camera-rgb-jpeg-only --depth-holes passive'
    fi
    expected=(start 'test world.json' "${start_args[@]}" --camera "$cam" --no-rviz)
    builtin source "$wrappers/$wrapper" "$mode" 'test world.json' --no-rviz
  fi
)
for wrapper in field.sh sim_mac.sh; do
  # Ubuntu field installs ship field.sh only; Mac and the portable source bundle ship both.
  if [[ $wrapper == sim_mac.sh && ! -f $wrappers/macos/pixi.toml && ! -f $wrappers/sim_mac.sh ]]; then continue; fi
  for pair in default R720FaceRaised R720Outline R720OutlineBounded; do
    if [[ $pair == default ]]; then res=''; name=''; else res=720; name=$pair; fi
    captured=$(wrapper_start "$wrapper" start-real "$res" "$name")
    [[ $captured == *"captured $wrapper"* ]]
  done
done
captured=$(wrapper_start field.sh start "" "")
[[ $captured == *'captured field.sh'* ]]
captured=$(wrapper_start field.sh start 720 R720NearFace)
[[ $captured == *'captured field.sh'* ]]
# Capture dispatch with the field startup hooks enabled. No installed commands are on PATH.
field_dispatch() (
  local mode=$1
  export TB4_RESEARCH_PROFILE=$2
  unset TB4_RGB_RES TB4_SKIP_PRE TB4_NO_CLEANUP TB4_NO_DASH
  export TB4_FIELD_ARM=profile
  if [[ -n $3 ]]; then export TB4_RGB_RES=$3; fi
  PATH=$scratch
  uname() { printf 'Linux\n'; }
  cd() { [[ "$1" == "$HOME/tb4_demo/demo" ]] || exit 1; builtin cd "$scratch"; }
  source() {
    case "$1" in
      ./improved_profile.bash) echo profile >&3; builtin source "$1" ;;
      ./demo_env.bash) : ;;
      *) exit 1 ;;
    esac
  }
  function ./demo.sh { echo "demo $*" >&3; }
  ros2() { echo "ros2 $*" >&3; }
  id() { echo 1000; }
  systemctl() { echo "systemctl $*" >&3; }
  pkill() { echo "pkill $*" >&3; }
  command_not_found_handle() { echo "unexpected $*" >&3; return 127; }
  builtin source "$wrappers/field.sh" "$mode"
)

# A valid Outline selection must also fail before cleanup, preflight or dashboard in glass practice.
for name in R720Outline R720OutlineBounded; do
  if field_dispatch start "$name" 720 3>"$scratch/dispatch" >"$scratch/stdout" 2>"$scratch/stderr"; then
    exit 1
  else
    [[ $? == 2 && $(<"$scratch/dispatch") == profile && $(<"$scratch/stderr") == *"requires no prior"* ]]
  fi
done

for name in typo R720FaceRaised; do
  res=720
  if [[ $name == R720FaceRaised ]]; then res=360; fi  # named 720 profile with incompatible camera
  for mode in estop abort stop release status go console start start-real; do
    set +e
    field_dispatch "$mode" "$name" "$res" 3>"$scratch/dispatch" >"$scratch/stdout" 2>"$scratch/stderr"
    rc=$?
    set -e
    case "$mode" in
      start|start-real)
        expected=profile
        expect_rc=2
        [[ $(<"$scratch/stderr") == *"$name"* ]] ;;
      estop|release)
        value=true
        if [[ $mode == release ]]; then value=false; fi
        expected="ros2 topic pub --once -w 0 --qos-durability transient_local --qos-reliability reliable /demo/estop std_msgs/msg/Bool {data: $value}"
        expect_rc=0 ;;
      stop)
        expected=$'demo stop\nsystemctl --user stop tb4-field-dashboard\npkill -u 1000 -f [d]emo/demo_dashboard.py'
        expect_rc=0 ;;
      *) expected="demo $mode"; expect_rc=0 ;;
    esac
    if [[ $rc != "$expect_rc" || $(<"$scratch/dispatch") != "$expected" ]]; then
      printf 'Unexpected %s dispatch for %s (exit %s):\n' "$mode" "$name" "$rc" >&2
      cat "$scratch/dispatch" "$scratch/stderr" >&2
      exit 1
    fi
  done
done
printf 'Passed profile mappings, wrapper starts, control dispatch and early rejection (%s).\n' "$wrappers"
