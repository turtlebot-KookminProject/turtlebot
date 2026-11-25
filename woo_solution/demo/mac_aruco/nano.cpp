#include <opencv2/objdetect/aruco_detector.hpp>
#include "aruco_nano.h"
#include <cmath>

extern "C" int detect_gray(const unsigned char *gray, int width, int height,
                            int *ids, float *corners, int capacity) {
    try {
        static const auto params = [] {
            cv::setNumThreads(1);
            aruco_nano::DetectorParameters p;
            p.dicts = {cv::aruco::getPredefinedDictionary(cv::aruco::DICT_ARUCO_ORIGINAL)};
            return p;
        }();
        cv::Mat pixels(height, width, CV_8UC1, const_cast<unsigned char *>(gray));
        auto markers = aruco_nano::MarkerDetector::detect(pixels, params);
        if (markers.size() > static_cast<size_t>(capacity)) return -1;
        int n = 0;
        for (const auto &m : markers) {
            if (m.size() != 4) continue;
            ids[n] = m.id;
            for (int i = 0; i < 4; ++i) {
                corners[8*n + 2*i] = m[i].x;
                corners[8*n + 2*i + 1] = m[i].y;
            }
            ++n;
        }
        return n;
    } catch (...) { return -1; }
}
