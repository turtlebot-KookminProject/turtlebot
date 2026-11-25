#include "aruco_nano.h"

extern "C" int seongmin_aruco_nano_detect(
    const unsigned char *pixels, int width, int height,
    int capacity, int *ids, float *corners) noexcept {
    try {
        static const auto parameters = [] {
            cv::setNumThreads(1);
            aruco_nano::DetectorParameters params;
#if CV_VERSION_MAJOR == 4 && CV_VERSION_MINOR < 7
            params.dicts = {*cv::aruco::getPredefinedDictionary(cv::aruco::DICT_ARUCO_ORIGINAL)};
#else
            params.dicts = {cv::aruco::getPredefinedDictionary(cv::aruco::DICT_ARUCO_ORIGINAL)};
#endif
            return params;
        }();
        const cv::Mat gray(height, width, CV_8UC1, const_cast<unsigned char *>(pixels));
        const auto markers = aruco_nano::MarkerDetector::detect(gray, parameters);
        if (markers.size() > static_cast<size_t>(capacity)) {
            return static_cast<int>(markers.size());
        }
        for (size_t i = 0; i < markers.size(); ++i) {
            ids[i] = markers[i].id;
            for (size_t corner = 0; corner < 4; ++corner) {
                corners[8 * i + 2 * corner] = markers[i][corner].x;
                corners[8 * i + 2 * corner + 1] = markers[i][corner].y;
            }
        }
        return static_cast<int>(markers.size());
    } catch (...) {
        return -1;
    }
}
