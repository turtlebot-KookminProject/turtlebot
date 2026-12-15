#!/usr/bin/env bash
set -eu
umask 077
if (( $# > 1 )); then
  echo 'mac_console.sh [p0|full|c] 형식으로 실행하세요.' >&2
  exit 2
fi
profile="${1-p0}"
case "$profile" in
  p0|full|c) ;;
  *) echo 'p0, full, c 중 하나를 선택하세요.' >&2; exit 2 ;;
esac
export TB4_MAC_HOST="${TB4_MAC_HOST:-rnd-nt-gram}"
if [[ "$TB4_MAC_HOST" != rnd-nt-gram ]]; then
  echo '등록된 Gram 별칭만 허용합니다.' >&2
  exit 2
fi
cd -- "$(dirname "${BASH_SOURCE[0]}")"
exec python3 -IB ./console.py "$profile"
