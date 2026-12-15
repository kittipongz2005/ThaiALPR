#include "plate_detector.hpp"

#include <algorithm>
#include <opencv2/imgproc.hpp>

namespace alpr {

namespace {

double computeIoU(const cv::Rect& a, const cv::Rect& b) {
    const cv::Rect inter = a & b;
    const double interArea = static_cast<double>(inter.area());
    if (interArea <= 0.0) {
        return 0.0;
    }
    const double unionArea = static_cast<double>(a.area() + b.area()) - interArea;
    return (unionArea > 0.0) ? (interArea / unionArea) : 0.0;
}

std::vector<cv::Rect> suppressOverlaps(std::vector<cv::Rect> boxes, double iouThreshold) {
    std::sort(boxes.begin(), boxes.end(), [](const cv::Rect& a, const cv::Rect& b) {
        return a.area() > b.area();
    });

    std::vector<cv::Rect> kept;
    for (const auto& box : boxes) {
        bool overlaps = false;
        for (const auto& existing : kept) {
            if (computeIoU(box, existing) > iouThreshold) {
                overlaps = true;
                break;
            }
        }
        if (!overlaps) {
            kept.push_back(box);
        }
    }
    return kept;
}

} // namespace

bool PlateDetector::load(const std::string& cascadePath) {
    loaded_ = cascade_.load(cascadePath);
    return loaded_;
}

bool PlateDetector::isLoaded() const {
    return loaded_;
}

std::vector<PlateDetection> PlateDetector::detect(const cv::Mat& frame,
                                                  const DetectorConfig& cfg) {
    std::vector<PlateDetection> results;
    if (!loaded_ || frame.empty()) {
        return results;
    }

    cv::Mat gray;
    if (frame.channels() == 3) {
        cv::cvtColor(frame, gray, cv::COLOR_BGR2GRAY);
    } else if (frame.channels() == 4) {
        cv::cvtColor(frame, gray, cv::COLOR_BGRA2GRAY);
    } else {
        gray = frame;
    }

    if (cfg.equalizeContrast) {
        cv::equalizeHist(gray, gray);
    }

    std::vector<cv::Rect> rawBoxes;
    cascade_.detectMultiScale(gray,
                              rawBoxes,
                              cfg.scaleFactor,
                              cfg.minNeighbors,
                              cv::CASCADE_SCALE_IMAGE,
                              cfg.minSize,
                              cfg.maxSize);

    const cv::Rect bounds(0, 0, frame.cols, frame.rows);
    std::vector<cv::Rect> filtered;
    filtered.reserve(rawBoxes.size());

    for (const auto& raw : rawBoxes) {
        const cv::Rect box = raw & bounds;
        if (box.width <= 0 || box.height <= 0) {
            continue;
        }
        const double ratio = static_cast<double>(box.width) / static_cast<double>(box.height);
        if (ratio < cfg.minAspectRatio || ratio > cfg.maxAspectRatio) {
            continue;
        }
        filtered.push_back(box);
    }

    const auto kept = suppressOverlaps(std::move(filtered), cfg.nmsIouThreshold);
    results.reserve(kept.size());
    for (const auto& box : kept) {
        PlateDetection det;
        det.bbox = box;
        det.aspectRatio = static_cast<double>(box.width) / static_cast<double>(box.height);
        results.push_back(det);
    }
    return results;
}

cv::Mat PlateDetector::cropPlate(const cv::Mat& frame,
                                 const cv::Rect& bbox,
                                 int paddingPx) {
    if (frame.empty() || bbox.width <= 0 || bbox.height <= 0) {
        return {};
    }
    const int pad = std::max(0, paddingPx);
    const cv::Rect padded(bbox.x - pad, bbox.y - pad, bbox.width + pad * 2, bbox.height + pad * 2);
    const cv::Rect clamped = padded & cv::Rect(0, 0, frame.cols, frame.rows);
    if (clamped.width <= 0 || clamped.height <= 0) {
        return {};
    }
    return frame(clamped).clone();
}

} // namespace alpr
