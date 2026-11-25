#!/bin/bash
set -eu
host=${HOST:-milab_pro6000_dev}
local_port=${LOCAL_PORT:-18770}
remote_port=${DASHBOARD_PORT:-8770}
sock="${DASHBOARD_SOCKET:-$HOME/.ssh/tb4-isaacdash-$local_port-$remote_port}"
case "${1:-}" in
  --stop) exec ssh -S "$sock" -O exit "$host" ;;
  '') ;;
  *) printf 'Usage: %s [--stop]\n' "$0" >&2; exit 2 ;;
esac
if ! ssh -S "$sock" -O check "$host" 2>/dev/null; then
  ssh -fNM -S "$sock" -o ExitOnForwardFailure=yes -L "127.0.0.1:$local_port:127.0.0.1:$remote_port" "$host"
fi
printf 'http://127.0.0.1:%s/\n' "$local_port"
