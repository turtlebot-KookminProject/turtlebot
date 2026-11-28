#include <opencv2/core/version.hpp>
#if CV_VERSION_MAJOR > 4 || (CV_VERSION_MAJOR == 4 && CV_VERSION_MINOR >= 7)
#include <opencv2/objdetect/aruco_detector.hpp>
#else
#include <opencv2/aruco.hpp>
#endif
#include "aruco_nano.h"
#include <algorithm>
#include <cmath>

extern "C" int detect_gray(const unsigned char *gray, int width, int height,
                            int *ids, float *corners, int capacity) {
    try {
        static const auto params = [] {
            cv::setNumThreads(1);
            aruco_nano::DetectorParameters p;
#if CV_VERSION_MAJOR > 4 || (CV_VERSION_MAJOR == 4 && CV_VERSION_MINOR >= 7)
            p.dicts = {cv::aruco::getPredefinedDictionary(cv::aruco::DICT_ARUCO_ORIGINAL)};
#else
            p.dicts = {*cv::aruco::getPredefinedDictionary(cv::aruco::DICT_ARUCO_ORIGINAL)};
#endif
            return p;
        }();
        cv::Mat pixels(height, width, CV_8UC1, const_cast<unsigned char *>(gray));
        auto markers = aruco_nano::MarkerDetector::detect(pixels, params);
        if (markers.size() > static_cast<size_t>(capacity)) return -1;
        const float max_x = width > 0 ? std::nextafter(static_cast<float>(width), 0.0f) : 0.0f;
        const float max_y = height > 0 ? std::nextafter(static_cast<float>(height), 0.0f) : 0.0f;
        int n = 0;
        for (const auto &m : markers) {
            if (m.size() != 4) continue;
            ids[n] = m.id;
            for (int i = 0; i < 4; ++i) {
                float x = m[i].x;
                float y = m[i].y;
                if (std::isfinite(x) && x >= -1.0f && x <= static_cast<float>(width) + 1.5f) {
                    x = std::max(0.0f, std::min(x, max_x));
                }
                if (std::isfinite(y) && y >= -1.0f && y <= static_cast<float>(height) + 1.5f) {
                    y = std::max(0.0f, std::min(y, max_y));
                }
                corners[8*n + 2*i] = x;
                corners[8*n + 2*i + 1] = y;
            }
            ++n;
        }
        return n;
    } catch (...) { return -1; }
}
