#!/usr/bin/env bash
# Build the portable Ubuntu 24.04 / Apple silicon field bundle (run on Mac or Linux).
# Output: woo_solution/dist/tb4_demo_bundle_<date>.tar.gz  (+ .sha256)
set -eo pipefail
DEMO="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd -- "$DEMO/.." && pwd)"
SRC="$ROOT/ws_src"
OUT="$DEMO/../dist"
NAME="tb4_demo_bundle_$(date +%Y%m%d_%H%M)"
STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT
mkdir -p "$STAGE/$NAME/ws_src" "$OUT"
rsync -a --exclude __pycache__ --exclude '*.pyc' --exclude 'evidence*' --exclude '.ruff_cache' \
  --exclude 'analysis/research' \
  "$DEMO/" "$STAGE/$NAME/demo/"
bash "$DEMO/stage_route_fixture.bash" "$ROOT" "$STAGE/$NAME/demo"
# Field-run files the install check reads (smoke_blocked_autopilot, test_prior_room*, test_blocked_zones);
# the rest of the evidence (camera frames, logs) stays out of the bundle.
for f in wireless/evidence_20261116_run{1,2,3,4}/map.yaml wireless/evidence_20261116_run{1,2,3,4}/map.pgm \
         wireless/evidence_20261116_run{1,3}/events.jsonl wireless/evidence_20261116_run1/mirror_constraint/run1_to_studio.json; do
  mkdir -p "$(dirname "$STAGE/$NAME/demo/$f")"; cp "$DEMO/$f" "$STAGE/$NAME/demo/$f"
done
rsync -a --exclude __pycache__ --exclude '*.pyc' "$SRC/osp_tb4" "$SRC/autopilot_package" "$STAGE/$NAME/ws_src/"
cp "$ROOT/install_laptop.sh" "$ROOT/install_mac.sh" "$ROOT/field.sh" "$ROOT/mac_field.sh" "$ROOT/sim_mac.sh" "$ROOT/fastdds_wired_peers.xml" "$STAGE/$NAME/"
mkdir -p "$STAGE/$NAME/macos"
rsync -a --exclude __pycache__ --exclude '*.pyc' "$ROOT/macos/jepa_view/" "$STAGE/$NAME/macos/jepa_view/"
cp "$ROOT/macos/"{pixi.toml,pixi.lock,fastdds_wired.xml,fastdds_localhost.xml} "$STAGE/$NAME/macos/"
cp "$DEMO/README_ko.md" "$STAGE/$NAME/README_ko.md"
( cd "$STAGE" && COPYFILE_DISABLE=1 tar --no-xattrs -czf "$OUT/$NAME.tar.gz" "$NAME" 2>/dev/null \
  || COPYFILE_DISABLE=1 tar -czf "$OUT/$NAME.tar.gz" "$NAME" )
( cd "$OUT" && (shasum -a 256 "$NAME.tar.gz" 2>/dev/null || sha256sum "$NAME.tar.gz") > "$NAME.tar.gz.sha256" )
echo "$OUT/$NAME.tar.gz"
