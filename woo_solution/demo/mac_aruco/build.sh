#!/bin/bash
set -euo pipefail
cd -- "$(dirname -- "$0")"

case "$(uname -s)" in
  Linux)
    build_dir=$(mktemp -d)
    trap 'rm -rf "$build_dir"' EXIT
    cp aruco_nano.h nano.cpp "$build_dir/"
    version=$(pkg-config --modversion opencv4)
    if [[ $version == 4.6.* ]]; then
      sed -i \
        -e 's@opencv2/objdetect/aruco_detector.hpp@opencv2/aruco.hpp@' \
        -e 's@cv::VTraits<cv::v_uint8>::vlanes()@cv::v_uint8::nlanes@g' \
        -e 's@cv::v_ne(cv::vx_load((uchar\*)(row_ptr + c)), v_zero)@cv::vx_load((uchar*)(row_ptr + c)) != v_zero@g' \
        -e 's@cv::v_eq(cv::vx_load((uchar\*)(row_ptr + c)), v_zero)@cv::vx_load((uchar*)(row_ptr + c)) == v_zero@g' \
        -e 's@dicts= {cv::aruco::getPredefinedDictionary(cv::aruco::DICT_ARUCO_MIP_36h12)}@dicts= {*cv::aruco::getPredefinedDictionary(cv::aruco::DICT_ARUCO_ORIGINAL)}@' \
        "$build_dir/aruco_nano.h"
    fi
    read -r -a opencv_flags <<< "$(pkg-config --cflags --libs opencv4)"
    "${CXX:-g++}" -O3 -std=c++17 -shared -fPIC -I"$build_dir" "$build_dir/nano.cpp" \
      "${opencv_flags[@]}" -o libnano.so
    ;;
  Darwin)
    prefix=${OPENCV_PREFIX:-"$HOME/tb4_demo/macos/.pixi/envs/default"}
    clang++ -O3 -std=c++17 -fPIC -dynamiclib -I"$prefix/include/opencv4" \
      -L"$prefix/lib" -Wl,-rpath,"$prefix/lib" nano.cpp \
      -lopencv_objdetect -lopencv_calib3d -lopencv_imgproc -lopencv_core -o libnano.dylib
    ;;
  *)
    echo "Unsupported OS: $(uname -s)" >&2
    exit 1
    ;;
esac
