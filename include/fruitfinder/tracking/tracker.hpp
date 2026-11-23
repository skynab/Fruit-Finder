#pragma once

#include <array>
#include <cstdint>
#include <vector>

#include <opencv2/core.hpp>

#include "fruitfinder/detection/detection.hpp"
#include "fruitfinder/tracking/kalman.hpp"

namespace fruitfinder {

/// Tracker settings. Every duration is in seconds, never frames, so the same settings
/// work at 30 fps and at 1000 fps.
struct TrackerConfig {
    float high_score = 0.5f;          ///< detections >= this are matched first, may start tracks
    float low_score = 0.1f;           ///< [low, high): only extend existing tracks (ByteTrack)
    float new_track_score = 0.5f;     ///< minimum score to start a new track
    float min_iou = 0.1f;             ///< below this, a match needs the Mahalanobis gate
    double gate_mahalanobis2 = 16.0;  ///< centre gate, chi-square with 2 dof
    float min_gate_size_frac = 1.0f;  ///< centres closer than this x track size always pass the
                                      ///< gate (keeps small fast fruit at high fps from falling out)
    float class_mismatch_cost = 0.6f; ///< added cost for a class disagreement (< 0 = forbid)
    int confirm_hits = 3;             ///< detections needed to confirm a new track
    double tentative_timeout_s = 0.25;///< unconfirmed tracks die after this long unseen
    double max_coast_s = 1.0;         ///< confirmed tracks die after this long unseen
    BoxKalmanParams kalman;
};

enum class TrackState { Tentative, Confirmed, Lost };

[[nodiscard]] const char* toString(TrackState s);

struct Track {
    uint32_t id = 0;
    FruitClass cls = FruitClass::Unknown;  ///< confidence-weighted vote over detections
    TrackState state = TrackState::Tentative;
    cv::Rect2f box;                        ///< Kalman estimate at the last update time
    cv::Point2f velocity;                  ///< px/s
    float confidence = 0.f;                ///< smoothed detection score
    int hits = 0;                          ///< detections assigned so far
    int64_t first_seen_ns = 0;
    int64_t last_detected_ns = 0;
    int64_t last_updated_ns = 0;
    std::array<float, kFruitClassCount + 1> class_votes{};
    BoxKalman kalman;

    [[nodiscard]] cv::Point2f center() const {
        return {box.x + box.width / 2.f, box.y + box.height / 2.f};
    }
};

/// Multi-object tracker: Kalman prediction per track, Hungarian assignment with IoU and
/// Mahalanobis gating, ByteTrack-style use of low-score detections, time-based track
/// lifecycle and class voting.
class Tracker {
public:
    explicit Tracker(TrackerConfig config = {}) : cfg_(std::move(config)) {}

    /// Advance all tracks to @p t_ns and fold in the detections from that time.
    /// A timestamp earlier than the previous one (e.g. replay restarted) resets the tracker.
    const std::vector<Track>& update(const std::vector<Detection>& detections, int64_t t_ns);

    /// All live tracks (tentative, confirmed and lost).
    [[nodiscard]] const std::vector<Track>& tracks() const { return tracks_; }

    /// Confirmed tracks that were detected in the latest update (the tracker's "output").
    [[nodiscard]] std::vector<const Track*> activeTracks() const;

    void reset();

    [[nodiscard]] const TrackerConfig& config() const { return cfg_; }

private:
    [[nodiscard]] double matchCost(const Track& t, const Detection& d) const;
    /// Assign @p dets (indices into the update's detections) to @p track_idx; returns
    /// pairs and marks used entries.
    void associate(const std::vector<size_t>& track_idx, const std::vector<size_t>& det_idx,
                   const std::vector<Detection>& dets, std::vector<bool>& track_matched,
                   std::vector<bool>& det_used, int64_t t_ns);
    void applyDetection(Track& t, const Detection& d, int64_t t_ns);

    TrackerConfig cfg_;
    std::vector<Track> tracks_;
    uint32_t next_id_ = 1;
    int64_t last_t_ns_ = 0;
    bool started_ = false;
};

}  // namespace fruitfinder
