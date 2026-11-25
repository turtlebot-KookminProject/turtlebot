#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

destination="${XDG_DATA_HOME:-$HOME/.local/share}/seongmin/aruco_nano"
mkdir -p "$destination"
build_dir=$(mktemp -d "$destination/build.XXXXXX")
trap 'find "$build_dir" -maxdepth 1 -type f -delete; rmdir "$build_dir"' EXIT
header="$build_dir/aruco_nano.h"
revision=c99989bcab795ffa65d9e12df9de15f27677a835
curl -fsSL "https://raw.githubusercontent.com/rmsalinas/aruco_nano/$revision/aruco_nano.h" -o "$header"
printf '%s  %s\n' ebd9d8035e8b0a927b86ee9e7d010ed081c5337c6bd7b1c79afe171b604919eb "$header" | sha256sum -c -

read -r -a opencv_flags <<< "$(pkg-config --cflags --libs opencv4)"
version=$(pkg-config --modversion opencv4)
if [[ $version == 4.6.* ]]; then
    # Match the OpenCV 4.6 dictionary and SIMD APIs used by the pinned header.
    sed -i \
        -e 's@opencv2/objdetect/aruco_detector.hpp@opencv2/aruco.hpp@' \
        -e "s@cv::VTraits<cv::v_uint8>::vlanes()@cv::v_uint8::nlanes@g" \
        -e 's@cv::v_ne(cv::vx_load((uchar\*)(row_ptr + c)), v_zero)@cv::vx_load((uchar*)(row_ptr + c)) != v_zero@g' \
        -e 's@cv::v_eq(cv::vx_load((uchar\*)(row_ptr + c)), v_zero)@cv::vx_load((uchar*)(row_ptr + c)) == v_zero@g' \
        -e 's@dicts= {cv::aruco::getPredefinedDictionary(cv::aruco::DICT_ARUCO_MIP_36h12)}@dicts= {*cv::aruco::getPredefinedDictionary(cv::aruco::DICT_ARUCO_ORIGINAL)}@' \
        "$header"
fi
"${CXX:-c++}" -O3 -std=c++17 -shared -fPIC -I"$build_dir" aruco_nano_adapter.cpp \
    -o "$build_dir/libseongmin_aruco_nano.so" "${opencv_flags[@]}"
mv -- "$build_dir/libseongmin_aruco_nano.so" "$destination/"
