#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"

# Replace atomically so a running planner never maps a partially written ELF.
tmp=$(mktemp -d .build.XXXXXXXX)
trap 'rm -rf -- "$tmp"' EXIT
"${CXX:-g++}" -std=c++17 -O3 -ffp-contract=off -fPIC -shared \
    -Wall -Wextra -Werror visibility.cpp -o "$tmp/libvisibility.so"
mv -f -- "$tmp/libvisibility.so" libvisibility.so
