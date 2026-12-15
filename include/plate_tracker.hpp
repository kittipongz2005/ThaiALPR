#pragma once

#include "plate_detector.hpp"

#include <opencv2/core.hpp>
#include <string>
#include <unordered_map>
#include <vector>

namespace alpr {

struct TrackerConfig {
    float maxMatchDistance = 90.0f;
    float distanceWeight = 0.50f;
    float colorWeight = 0.50f;
    float minMatchScore = 0.35f;
    int maxMissingFrames = 12;
    int minHitsToConfirm = 2;
    int velocityLookback = 5;
    int maxTrajectoryPoints = 25;
    int cropPaddingPx = 10;
};

struct TrackedPlate {
    int id = 0;
    cv::Rect bbox;
    cv::Point center;
    cv::Point predictedCenter;
    cv::Scalar color;
    cv::Mat histogram;
    std::vector<cv::Point> trajectory;

    int firstFrame = 0;
    int lastFrame = 0;
    int hitCount = 0;
    int missingFrames = 0;
    bool confirmed = false;

    cv::Mat bestPlateCrop;
    double bestSharpness = 0.0;

    std::unordered_map<std::string, double> textVotes;
    std::string bestText;
    double bestConfidence = 0.0;
    int ocrReads = 0;
};

class PlateTracker {
public:
    explicit PlateTracker(TrackerConfig cfg = {});

    // Updates tracks with detections from the current frame and archives expired confirmed tracks.
    const std::vector<TrackedPlate>& update(int frameIndex,
                                            const cv::Mat& frame,
                                            const std::vector<PlateDetection>& detections);

    // Adds a weighted OCR reading vote for a tracked plate ID.
    void addOcrObservation(int trackId, const std::string& text, double confidence);

    // Moves remaining confirmed active tracks into completed tracks at end-of-stream.
    void flushAll();

    const std::vector<TrackedPlate>& activeTracks() const;
    const std::vector<TrackedPlate>& completedTracks() const;

    // Collects all confirmed tracks (both active and completed), sorted by ID.
    std::vector<TrackedPlate> allConfirmedTracks() const;

    // Draws bounding boxes, IDs, and trajectories onto a BGR visualization frame.
    void drawTracks(cv::Mat& frame) const;

private:
    TrackerConfig cfg_;
    int nextId_ = 1;
    std::vector<TrackedPlate> active_;
    std::vector<TrackedPlate> completed_;

    static cv::Mat computeHistogram(const cv::Mat& bgrPatch);
    static double computeSharpness(const cv::Mat& patch);
    static float computeDistance(const cv::Point& a, const cv::Point& b);
    static cv::Scalar colorForId(int id);
};

} // namespace alpr
