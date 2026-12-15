#pragma once

#include <opencv2/core.hpp>
#include <opencv2/objdetect.hpp>
#include <string>
#include <vector>

namespace alpr {

struct DetectorConfig {
    double scaleFactor = 1.1;
    int minNeighbors = 4;
    cv::Size minSize{40, 20};
    cv::Size maxSize{400, 200};
    double minAspectRatio = 1.3;
    double maxAspectRatio = 3.8;
    double nmsIouThreshold = 0.4;
    int cropPaddingPx = 10;
    bool equalizeContrast = true;
};

struct PlateDetection {
    cv::Rect bbox;
    double aspectRatio = 0.0;
};

class PlateDetector {
public:
    bool load(const std::string& cascadePath);
    bool isLoaded() const;

    // Detects candidate license plate boxes and applies aspect-ratio + IoU suppression.
    std::vector<PlateDetection> detect(const cv::Mat& frame,
                                       const DetectorConfig& cfg = {});

    // Safely crops a plate region with optional pixel padding clamped to image bounds.
    static cv::Mat cropPlate(const cv::Mat& frame,
                             const cv::Rect& bbox,
                             int paddingPx = 10);

private:
    cv::CascadeClassifier cascade_;
    bool loaded_ = false;
};

} // namespace alpr
