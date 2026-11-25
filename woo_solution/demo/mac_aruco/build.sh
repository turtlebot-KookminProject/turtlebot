#!/bin/bash
set -eu
cd "$(dirname "$0")"
prefix=${OPENCV_PREFIX:-"$HOME/tb4_demo/macos/.pixi/envs/default"}
clang++ -O3 -std=c++17 -fPIC -dynamiclib -I"$prefix/include/opencv4" \
  -L"$prefix/lib" -Wl,-rpath,"$prefix/lib" nano.cpp \
  -lopencv_objdetect -lopencv_calib3d -lopencv_imgproc -lopencv_core -o libnano.dylib
