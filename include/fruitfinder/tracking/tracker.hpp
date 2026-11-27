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
#include "fruitfinder/tracking/appearance.hpp"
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
    int class_lock_hits = 10;         ///< a track whose class the detector has been consistent
    float class_lock_share = 0.9f;    ///< about (this many detections, this share of the votes)
                                      ///< takes no detections of another class: they are another
                                      ///< fruit (e.g. two passing behind the same occluder)
                                      ///< rather than class flicker. 0 hits = never lock
    int confirm_hits = 3;             ///< update(): detections needed to confirm a new track
    double tentative_timeout_s = 0.25;///< unconfirmed tracks die after this long without detection
    double max_coast_s = 3.0;         ///< lost tracks are kept this long unseen (e.g. behind
                                      ///< something) so the fruit gets its old id back

    // Occlusion: lost tracks and partly hidden fruit
    double reid_after_s = 0.3;        ///< tracks unseen longer than this are re-identified with
                                      ///< the two rules below instead of the normal gate (the
                                      ///< Kalman uncertainty grows far too fast to be a useful
                                      ///< gate after a while)
    bool reid_same_class = true;      ///< ...only by a detection of the same class (unless it
                                      ///< overlaps the track: likely just class flicker)
    float reid_drift_sizes_per_s = 1.5f; ///< ...only by a detection within one track size plus
                                      ///< this many sizes per second unseen of where the track
                                      ///< was predicted,
    float reid_speed_factor = 2.0f;   ///< ...plus this x the distance it was predicted to move
                                      ///< (2: it may have turned back, e.g. bounced)
    bool complete_occluded = true;    ///< a detection that shrank on one side only (its other
                                      ///< edge stayed where the track predicted it), with that
                                      ///< side on another detected object, is a fruit partly
                                      ///< hidden behind it: keep the track's size, anchored on
                                      ///< the edge that is still visible
    float occluded_shrink = 0.05f;    ///< "shrank": by at least this fraction of the track's
                                      ///< size (and 2 px). Small, because a fruit sliding behind
                                      ///< something shrinks a little per frame and the track's
                                      ///< size would otherwise follow it down

    // High-rate mode (step() + mergeDetections())
    int confirm_detections = 2;       ///< detections needed to confirm a new track
    double confirm_single_slow_s = 0.1; ///< with a slow detector (its period or its result's
                                      ///< delay at least this long), one detection scoring at
                                      ///< least confirm_single_score confirms a new track: a
                                      ///< second detection would hold it back by a whole
                                      ///< detector period. 0 = always confirm_detections
    float confirm_single_score = 0.7f;
    double redetect_timeout_s = 0.2;  ///< a track not re-detected for this long (or 3 detector
                                      ///< periods, if longer) is lost: the template alone could
                                      ///< be following background or another fruit. It keeps
                                      ///< its id for max_coast_s in case it is detected again
    float turn_drift_frac = 0.15f;    ///< a late detection this far (x the track's smaller
                                      ///< side) from where the track was at its time means
                                      ///< the fruit changed course (a quick shake or bounce)
                                      ///< and per-frame tracking missed it: the velocity is
                                      ///< re-estimated from that miss and the track replayed
                                      ///< through the frames since, like a new track.
                                      ///< Without it the box trails a reversing fruit by
                                      ///< ~2 x speed x detector delay, and with a slow
                                      ///< detector loses it again at once. 0 = off
    int max_catchup_steps = 24;       ///< new tracks from late detections replay at most this
                                      ///< many (evenly spaced) recent frames, bounding the cost
    RefineConfig refine;
    BoxKalmanParams kalman;
    AppearanceConfig appearance;      ///< colour cue; needs update(dets, frame) in sync mode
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
    cv::Point2f last_fix;                  ///< where the fruit really was at last_fix_ns (a
    int64_t last_fix_ns = 0;               ///< template match or a detection; never a
                                           ///< coasted or carried-forward position)
    int64_t last_updated_ns = 0;
    float match_score = 0.f;               ///< latest template-match score
    std::array<float, kFruitClassCount + 1> class_votes{};
    BoxKalman kalman;
    Template appearance;                   ///< live template, refreshed every frame
    Template anchor;                       ///< template from the last detection (no drift)
    Signature look;                        ///< colour histogram from clean detections
    int look_updates = 0;                  ///< detections blended into `look`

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

    /// Same, with the frame the detections came from, which enables the appearance cue
    /// (TrackerConfig::appearance).
    const std::vector<Track>& update(const std::vector<Detection>& detections,
                                     const Frame& frame);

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
                                   bool use_mahalanobis, int64_t t_ns,
                                   const Signature* det_look) const;
    const std::vector<Track>& updateImpl(const std::vector<Detection>& dets, int64_t t_ns,
                                         const cv::Mat* image);
    /// Appearance of every detection (empty when the cue is off or there is no image;
    /// invalid for detections overlapping another one).
    [[nodiscard]] std::vector<Signature> looksOf(const std::vector<Detection>& dets,
                                                 const cv::Mat* image) const;
    /// Fold detection @p d's appearance into @p t, unless it is mixed with something else.
    void noteLook(Track& t, const Detection& d, const std::vector<Detection>& dets,
                  const std::vector<Signature>& looks, bool partly_hidden) const;
    /// Whether @p t's class is settled (see TrackerConfig::class_lock_hits).
    [[nodiscard]] bool classLocked(const Track& t) const;
    /// Box of detection @p d (an element of @p dets) to apply to a track predicted at @p ref:
    /// completed to the track's size when another detection hides part of it.
    [[nodiscard]] cv::Rect2f visibleToFull(const Detection& d, const cv::Rect2f& ref,
                                           const std::vector<Detection>& dets) const;
    void associate(const std::vector<size_t>& track_idx, const std::vector<size_t>& det_idx,
                   const std::vector<Detection>& dets, std::vector<bool>& track_matched,
                   std::vector<bool>& det_used, const CostFn& cost, const ApplyFn& apply);
    /// Shared bookkeeping for an accepted detection (class vote, confidence, confirmation).
    void noteDetection(Track& t, const Detection& d, int64_t det_t_ns, int confirm_needed);
    Track makeTrack(const Detection& d, int64_t t_ns, int confirm_needed);
    /// Predict + refine one track on one frame; records history. Returns true if matched.
    bool refineOn(Track& t, const Frame& frame);
    /// Refine @p t through the frames in @p newer_frames after @p t_k (evenly spaced, at
    /// most max_catchup_steps, always ending on the newest). Returns whether the template
    /// was found in the last one.
    bool catchUp(Track& t, int64_t t_k, const std::vector<const Frame*>& newer_frames);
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
    double frame_dt_s_ = 0.0;   ///< smoothed interval between step() frames
    int refine_attempts_ = 0;
    int refine_hits_ = 0;
};

}  // namespace fruitfinder
