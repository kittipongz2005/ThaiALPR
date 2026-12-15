#include "plate_tracker.hpp"

#include <algorithm>
#include <cmath>
#include <opencv2/imgproc.hpp>

namespace alpr {

cv::Mat PlateTracker::computeHistogram(const cv::Mat& bgrPatch) {
    if (bgrPatch.empty()) {
        return {};
    }
    cv::Mat hsv;
    if (bgrPatch.channels() == 3) {
        cv::cvtColor(bgrPatch, hsv, cv::COLOR_BGR2HSV);
    } else if (bgrPatch.channels() == 4) {
        cv::Mat bgr;
        cv::cvtColor(bgrPatch, bgr, cv::COLOR_BGRA2BGR);
        cv::cvtColor(bgr, hsv, cv::COLOR_BGR2HSV);
    } else {
        cv::Mat bgr;
        cv::cvtColor(bgrPatch, bgr, cv::COLOR_GRAY2BGR);
        cv::cvtColor(bgr, hsv, cv::COLOR_BGR2HSV);
    }

    const int hBins = 32;
    const int sBins = 32;
    const int histSize[] = { hBins, sBins };
    const float hRange[] = { 0.0f, 180.0f };
    const float sRange[] = { 0.0f, 256.0f };
    const float* ranges[] = { hRange, sRange };
    const int channels[] = { 0, 1 };

    cv::Mat hist;
    cv::calcHist(&hsv, 1, channels, cv::Mat(), hist, 2, histSize, ranges, true, false);
    cv::normalize(hist, hist, 0.0, 1.0, cv::NORM_MINMAX);
    return hist;
}

double PlateTracker::computeSharpness(const cv::Mat& patch) {
    if (patch.empty()) {
        return 0.0;
    }
    cv::Mat gray;
    if (patch.channels() == 3) {
        cv::cvtColor(patch, gray, cv::COLOR_BGR2GRAY);
    } else if (patch.channels() == 4) {
        cv::cvtColor(patch, gray, cv::COLOR_BGRA2GRAY);
    } else {
        gray = patch;
    }
    cv::Mat lap;
    cv::Laplacian(gray, lap, CV_64F);
    cv::Scalar mean, stddev;
    cv::meanStdDev(lap, mean, stddev);
    return stddev[0] * stddev[0];
}

float PlateTracker::computeDistance(const cv::Point& a, const cv::Point& b) {
    const float dx = static_cast<float>(a.x - b.x);
    const float dy = static_cast<float>(a.y - b.y);
    return std::sqrt(dx * dx + dy * dy);
}

cv::Scalar PlateTracker::colorForId(int id) {
    cv::RNG rng(static_cast<uint64>(id * 7919 + 137));
    return cv::Scalar(rng.uniform(40, 255), rng.uniform(40, 255), rng.uniform(40, 255));
}

PlateTracker::PlateTracker(TrackerConfig cfg) : cfg_(cfg) {}

const std::vector<TrackedPlate>& PlateTracker::update(int frameIndex,
                                                      const cv::Mat& frame,
                                                      const std::vector<PlateDetection>& detections) {
    // 1. Predict next center using recent velocity.
    for (auto& track : active_) {
        track.missingFrames += 1;
        const size_t lookback = static_cast<size_t>(std::max(1, cfg_.velocityLookback));
        if (track.trajectory.size() >= lookback) {
            const cv::Point& prev = track.trajectory[track.trajectory.size() - lookback];
            const float dx = static_cast<float>(track.center.x - prev.x) / static_cast<float>(lookback);
            const float dy = static_cast<float>(track.center.y - prev.y) / static_cast<float>(lookback);
            track.predictedCenter = cv::Point(
                track.center.x + static_cast<int>(std::lround(dx * 1.5f)),
                track.center.y + static_cast<int>(std::lround(dy * 1.5f)));
        } else {
            track.predictedCenter = track.center;
        }
    }

    // 2. Match detections to active tracks (one-to-one greedy best score).
    std::vector<bool> trackMatched(active_.size(), false);

    for (const auto& det : detections) {
        const cv::Point detCenter(det.bbox.x + det.bbox.width / 2,
                                  det.bbox.y + det.bbox.height / 2);
        const cv::Mat patch = PlateDetector::cropPlate(frame, det.bbox, cfg_.cropPaddingPx);
        const cv::Mat detHist = computeHistogram(patch);
        const double sharpness = computeSharpness(patch);

        int bestIdx = -1;
        float bestScore = -1.0f;

        for (size_t j = 0; j < active_.size(); ++j) {
            if (trackMatched[j]) {
                continue;
            }
            const float dist = computeDistance(detCenter, active_[j].predictedCenter);
            if (dist > cfg_.maxMatchDistance) {
                continue;
            }

            const float distScore = 1.0f - (dist / cfg_.maxMatchDistance);
            double colorSim = 0.5;
            if (!detHist.empty() && !active_[j].histogram.empty()) {
                colorSim = std::max(0.0, cv::compareHist(detHist, active_[j].histogram, cv::HISTCMP_CORREL));
            }
            const float score = cfg_.distanceWeight * distScore +
                                cfg_.colorWeight * static_cast<float>(colorSim);
            if (score > bestScore) {
                bestScore = score;
                bestIdx = static_cast<int>(j);
            }
        }

        if (bestIdx >= 0 && bestScore >= cfg_.minMatchScore) {
            auto& t = active_[static_cast<size_t>(bestIdx)];
            trackMatched[static_cast<size_t>(bestIdx)] = true;

            t.trajectory.push_back(t.center);
            if (static_cast<int>(t.trajectory.size()) > cfg_.maxTrajectoryPoints) {
                t.trajectory.erase(t.trajectory.begin());
            }

            t.bbox = det.bbox;
            t.center = detCenter;
            t.lastFrame = frameIndex;
            t.hitCount += 1;
            t.missingFrames = 0;
            if (t.hitCount >= cfg_.minHitsToConfirm) {
                t.confirmed = true;
            }

            if (!detHist.empty() && !t.histogram.empty()) {
                cv::addWeighted(t.histogram, 0.8, detHist, 0.2, 0.0, t.histogram);
            }
            if (!patch.empty() && sharpness > t.bestSharpness) {
                t.bestSharpness = sharpness;
                t.bestPlateCrop = patch.clone();
            }
        } else {
            TrackedPlate created;
            created.id = nextId_++;
            created.bbox = det.bbox;
            created.center = detCenter;
            created.predictedCenter = detCenter;
            created.color = colorForId(created.id);
            created.histogram = detHist;
            created.firstFrame = frameIndex;
            created.lastFrame = frameIndex;
            created.hitCount = 1;
            created.missingFrames = 0;
            created.confirmed = (cfg_.minHitsToConfirm <= 1);
            created.bestPlateCrop = patch.clone();
            created.bestSharpness = sharpness;
            active_.push_back(std::move(created));
            trackMatched.push_back(true);
        }
    }

    // 3. Archive expired confirmed tracks and prune stale tentative ones.
    for (auto it = active_.begin(); it != active_.end();) {
        if (it->missingFrames > cfg_.maxMissingFrames) {
            if (it->confirmed) {
                completed_.push_back(std::move(*it));
            }
            it = active_.erase(it);
        } else {
            ++it;
        }
    }

    return active_;
}

void PlateTracker::addOcrObservation(int trackId, const std::string& text, double confidence) {
    if (text.empty()) {
        return;
    }

    for (auto& track : active_) {
        if (track.id != trackId) {
            continue;
        }
        const double weight = std::max(0.1, confidence);
        track.textVotes[text] += weight;
        track.ocrReads += 1;

        std::string winner;
        double topWeight = -1.0;
        for (const auto& [candidate, score] : track.textVotes) {
            if (score > topWeight) {
                topWeight = score;
                winner = candidate;
            }
        }
        track.bestText = winner;
        track.bestConfidence = std::max(track.bestConfidence, confidence);
        return;
    }
}

void PlateTracker::flushAll() {
    for (auto& track : active_) {
        if (track.confirmed) {
            completed_.push_back(std::move(track));
        }
    }
    active_.clear();
}

const std::vector<TrackedPlate>& PlateTracker::activeTracks() const {
    return active_;
}

const std::vector<TrackedPlate>& PlateTracker::completedTracks() const {
    return completed_;
}

std::vector<TrackedPlate> PlateTracker::allConfirmedTracks() const {
    std::vector<TrackedPlate> out = completed_;
    for (const auto& track : active_) {
        if (track.confirmed) {
            out.push_back(track);
        }
    }
    std::sort(out.begin(), out.end(), [](const TrackedPlate& a, const TrackedPlate& b) {
        return a.id < b.id;
    });
    return out;
}

void PlateTracker::drawTracks(cv::Mat& frame) const {
    if (frame.empty()) {
        return;
    }

    for (const auto& track : active_) {
        if (track.missingFrames >= 4) {
            continue;
        }
        const int thickness = track.confirmed ? 2 : 1;
        cv::rectangle(frame, track.bbox, track.color, thickness);
        cv::circle(frame, track.center, 3, cv::Scalar(0, 0, 255), cv::FILLED);

        std::string label = "ID:" + std::to_string(track.id);
        if (!track.confirmed) {
            label += "?";
        }
        const cv::Point labelPos(track.bbox.x, std::max(18, track.bbox.y - 6));
        cv::putText(frame, label, labelPos, cv::FONT_HERSHEY_SIMPLEX, 0.55,
                    track.color, 2, cv::LINE_AA);

        if (track.trajectory.size() > 1) {
            cv::polylines(frame, track.trajectory, false, track.color, 2, cv::LINE_AA);
        }
    }
}

} // namespace alpr
