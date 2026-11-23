#pragma once

#include <array>
#include <cstdint>
#include <deque>
#include <functional>
#include <optional>
#include <unordered_map>
#include <vector>

#include <opencv2/core.hpp>

#include "fruitfinder/core/frame.hpp"
#include "fruitfinder/detection/detection.hpp"
#include "fruitfinder/tracking/kalman.hpp"
#include "fruitfinder/tracking/refine.hpp"

namespace fruitfinder {

/// Tracker settings. Every duration is in seconds, never frames, so the same settings
/// work at 30 fps and at 1000 fps.
struct TrackerConfig {
    float high_score = 0.5f;          ///< detections >= this are matched first, may start tracks
    float low_score = 0.1f;           ///< [low, high): only extend existing tracks (ByteTrack)
    float new_track_score = 0.5f;     ///< minimum score to start a new track
    float min_iou = 0.1f;             ///< below this, a match needs the distance gate
    double gate_mahalanobis2 = 16.0;  ///< centre gate, chi-square with 2 dof
    float min_gate_size_frac = 1.0f;  ///< centres closer than this x track size always pass the
                                      ///< gate (keeps small fast fruit at high fps from falling out)
    float class_mismatch_cost = 0.6f; ///< added cost for a class disagreement (< 0 = forbid)
    int confirm_hits = 3;             ///< update(): detections needed to confirm a new track
    double tentative_timeout_s = 0.25;///< unconfirmed tracks die after this long without detection
    double max_coast_s = 1.0;         ///< tracks die after this long unseen

    // High-rate mode (step() + mergeDetections())
    int confirm_detections = 2;       ///< detections needed to confirm a new track
    double redetect_timeout_s = 0.6;  ///< a track must be re-detected at least this often (the
                                      ///< template alone could follow background forever)
    int max_catchup_steps = 24;       ///< new tracks from late detections replay at most this
                                      ///< many (evenly spaced) recent frames, bounding the cost
    RefineConfig refine;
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
    int64_t last_detected_ns = 0;          ///< time of the frame of the latest detection
    int64_t last_merged_ns = 0;            ///< tracker time when that detection arrived (timeouts
                                           ///< count from here, so detector latency is not
                                           ///< mistaken for absence)
    int64_t last_seen_ns = 0;              ///< latest detection or successful template match
    int64_t last_updated_ns = 0;
    float match_score = 0.f;               ///< latest template-match score
    std::array<float, kFruitClassCount + 1> class_votes{};
    BoxKalman kalman;
    Template appearance;                   ///< live template, refreshed every frame
    Template anchor;                       ///< template from the last detection (no drift)

    [[nodiscard]] cv::Point2f center() const {
        return {box.x + box.width / 2.f, box.y + box.height / 2.f};
    }
};

/// Multi-object tracker: Kalman prediction per track, Hungarian assignment with IoU and
/// distance gating, ByteTrack-style use of low-score detections, time-based lifecycle and
/// class voting.
///
/// Two ways to drive it:
///  - update(): detections for every frame (synchronous, detector at frame rate).
///  - step() every frame + mergeDetections() whenever a (slower, asynchronous) detector
///    finishes. step() keeps positions current by template matching; mergeDetections()
///    matches detections against where each track was *at the detection frame's time*,
///    so detector latency does not cause mismatches.
class Tracker {
public:
    explicit Tracker(TrackerConfig config = {}) : cfg_(std::move(config)) {}

    /// Synchronous mode: advance all tracks to @p t_ns and fold in detections from that time.
    /// A timestamp earlier than the previous one (e.g. replay restarted) resets the tracker.
    const std::vector<Track>& update(const std::vector<Detection>& detections, int64_t t_ns);

    /// High-rate mode: advance to @p frame's time and refine every track in it.
    const std::vector<Track>& step(const Frame& frame);

    /// High-rate mode: fold in detections computed on @p det_frame, which must be a frame
    /// previously passed to step() (it may be several frames old).
    /// @param newer_frames  frames after @p det_frame that were already passed to step(), in
    ///   time order. If given, new tracks are "caught up" through them by template matching
    ///   (so they start at the fruit's current position, with a velocity), and matched
    ///   tracks take a fresh template from the newest frame. Without them, new tracks start
    ///   at the (stale) detection position.
    void mergeDetections(const std::vector<Detection>& detections, const Frame& det_frame,
                         const std::vector<const Frame*>& newer_frames = {});

    /// All live tracks (tentative, confirmed and lost).
    [[nodiscard]] const std::vector<Track>& tracks() const { return tracks_; }

    /// Confirmed tracks: the tracker's output for the latest frame.
    [[nodiscard]] std::vector<const Track*> activeTracks() const;

    void reset();

    [[nodiscard]] const TrackerConfig& config() const { return cfg_; }

    /// Smoothed interval between detection batches seen by mergeDetections(), seconds.
    [[nodiscard]] double detectionPeriod() const { return det_period_s_; }

    /// Template matches attempted / succeeded in the latest step().
    [[nodiscard]] int lastRefineAttempts() const { return refine_attempts_; }
    [[nodiscard]] int lastRefineHits() const { return refine_hits_; }

private:
    struct HistoryEntry {
        int64_t t_ns;
        cv::Rect2f box;
    };
    using CostFn = std::function<double(const Track&, const Detection&)>;
    using ApplyFn = std::function<void(Track&, const Detection&)>;

    [[nodiscard]] double gatedCost(const Track& t, const Detection& d, const cv::Rect2f& ref,
                                   bool use_mahalanobis) const;
    void associate(const std::vector<size_t>& track_idx, const std::vector<size_t>& det_idx,
                   const std::vector<Detection>& dets, std::vector<bool>& track_matched,
                   std::vector<bool>& det_used, const CostFn& cost, const ApplyFn& apply);
    /// Shared bookkeeping for an accepted detection (class vote, confidence, confirmation).
    void noteDetection(Track& t, const Detection& d, int64_t det_t_ns, int confirm_needed);
    Track makeTrack(const Detection& d, int64_t t_ns, int confirm_needed);
    /// Predict + refine one track on one frame; records history. Returns true if matched.
    bool refineOn(Track& t, const Frame& frame);
    /// Track box at @p t_ns from its per-frame history (nearest entry, extrapolated).
    [[nodiscard]] std::optional<cv::Rect2f> boxAt(const Track& t, int64_t t_ns) const;

    TrackerConfig cfg_;
    std::vector<Track> tracks_;
    std::unordered_map<uint32_t, std::deque<HistoryEntry>> history_;
    uint32_t next_id_ = 1;
    int64_t last_t_ns_ = 0;
    bool started_ = false;
    int64_t last_merge_t_ns_ = -1;
    double det_period_s_ = 0.0;
    int refine_attempts_ = 0;
    int refine_hits_ = 0;
};

}  // namespace fruitfinder
