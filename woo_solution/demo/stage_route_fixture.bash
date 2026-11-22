#!/bin/bash
# Copy the two recorded SLAM files consumed by test_surface_route and test_structure_survey.
set -eu
fixture=20261120_201857
dest="$2/testdata/$fixture"
if [[ -f "$dest/map.yaml" && -f "$dest/map.pgm" ]]; then exit 0; fi  # Already in the portable bundle.
mkdir -p "$dest"
cp "$1/field_runs/$fixture"/map.{yaml,pgm} "$dest/"
