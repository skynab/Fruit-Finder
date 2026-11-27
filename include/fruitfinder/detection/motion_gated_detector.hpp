#pragma once

#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "fruitfinder/detection/background_detector.hpp"
#include "fruitfinder/detection/detection.hpp"

namespace fruitfinder {

/// For a fixed camera: a learned background (BackgroundDetector) tells where something
/// moved, and the inner detector (usually a YOLOX model) only looks there.
///
///   crop:    each moving blob gets a window crop_scale x its size (at least min_crop_px);
///            overlapping windows merge when that is cheaper. A DNN runs on each window at a
///            network size that fits it: one of a few fixed squares (128-384 px, or the
///            model's own size), at the scale of a full-frame pass, but small windows up to
///            their own resolution. Inference time follows the network area, so a fruit costs
///            a few percent of a full-frame pass, and small fruit keep more of their pixels.
///            When the windows together would cost more than max_crop_cost of one
///            full-frame pass, one full-frame pass runs instead. No motion: no DNN at all.
///   filter:  a detection is kept only when at least min_motion_frac of its box moved, so
///            fruit pictures, look-alikes and other clutter on the static background drop out.
///
/// With keep_blobs (--detector=blobs:SPEC) every moving blob is reported with its own box:
/// with the class of the one confident inner detection on it (score >= min_name_score,
/// after merging boxes that overlap), or as class `unknown` when there is none. A blob with
/// two or more confident detections on it (touching fruit merged into one blob) is replaced
/// by those detections. The
/// background detector then decides *where* fruit are (it does not need colour or a sharp
/// image) and the model *what* they are when it can; the tracker's class vote carries a
/// class over the frames the model misses.
///
/// Until the background exists (first frame, and right after a re-learn when lights change
/// or the camera moves) frames pass to the inner detector whole and unfiltered.
/// Limitation, as for --detector=background: a fruit that lies still from the start is part
/// of the background, and one that stops fades into it after absorb_s (10 s by default).
class MotionGatedDetector final : public IDetector {
public:
    struct Options {
        BackgroundDetector::Options background;
        /// Window side = this x the blob's longer side. Context matters to the model: on
        /// static_clutter (YOLOX-S) 2x lost recall (0.56 vs 0.61 full-frame), 3x did not.
        float crop_scale = 3.0f;
        int min_crop_px = 96;         ///< smallest window side, full-resolution pixels
        int min_net_px = 128;         ///< small windows keep up to their own resolution
                                      ///< until their longer side has this many network
                                      ///< pixels; bigger ones run at the full-pass scale
        float max_crop_cost = 0.6f;   ///< crops above this share of a full pass: full pass
        float min_motion_frac = 0.15f;///< share of a detection's box that must have moved
        bool keep_blobs = false;      ///< also report moving blobs the inner detector did
                                      ///< not name, as class unknown (see the class comment)
        float min_name_score = 0.6f;  ///< keep_blobs: a detection names its blob only at
                                      ///< this score or more (a wrong name costs the tracker
                                      ///< more than no name)
    };

    /// What the last frame cost.
    struct Stats {
        int blobs = 0;          ///< moving blobs found
        int crops = 0;          ///< windows run (0 and full_frame false: nothing moved)
        bool full_frame = false;///< one full-frame pass instead of crops
        int dropped = 0;        ///< detections removed by the motion filter
        int unnamed = 0;        ///< keep_blobs: blobs reported without a class
        float cost = 0.f;       ///< network area used, as a share of one full-frame pass
    };

    /// Counts since the start (for an end-of-run summary).
    struct Totals {
        int64_t frames = 0, idle = 0, cropped = 0, full = 0, dropped = 0, unnamed = 0;
        double cost = 0.0;      ///< summed Stats::cost (frames = full-frame passes worth)
    };

    // Two constructors, not `Options options = {}`: clang rejects a default argument that
    // uses a nested struct's default member initializers inside the enclosing class.
    explicit MotionGatedDetector(DetectorPtr inner);
    MotionGatedDetector(DetectorPtr inner, Options options);

    std::vector<Detection> detect(const Frame& frame) override;
    [[nodiscard]] bool supports(PixelFormat format) const override { return inner_->supports(format); }
    [[nodiscard]] std::string name() const override;

    [[nodiscard]] IDetector& inner() { return *inner_; }
    /// Replace the inner detector (e.g. wrap it in a MonoSwitchDetector).
    void setInner(DetectorPtr inner) { inner_ = std::move(inner); }
    DetectorPtr takeInner() { return std::move(inner_); }
    [[nodiscard]] BackgroundDetector& background() { return bg_; }
    [[nodiscard]] const Options& options() const { return opts_; }
    /// Safe to call from another thread (the async viewer) while detect() runs.
    [[nodiscard]] Stats lastStats() const;
    [[nodiscard]] Totals totals() const;

    /// Windows (full-resolution pixels) around @p blobs inside @p frame: each blob's
    /// window is crop_scale x its longer side (at least min_crop_px), square where the frame
    /// allows; overlapping windows merge when the merged one is no bigger than the two.
    /// Exposed for tests.
    [[nodiscard]] static std::vector<cv::Rect> cropWindows(const std::vector<cv::Rect2f>& blobs,
                                                           cv::Size frame, float crop_scale,
                                                           int min_crop_px);

    /// keep_blobs: whether detection @p d accounts for blob @p blob (they overlap by at least
    /// half of the smaller box). Exposed for tests.
    [[nodiscard]] static bool covers(const cv::Rect2f& d, const cv::Rect2f& blob);

    /// Network input for a window (see the class comment): 128, 192, 256, 384 or @p model.
    /// Exposed for tests.
    [[nodiscard]] static cv::Size netSize(cv::Size window, cv::Size frame, cv::Size model,
                                          int min_net_px);

private:
    std::vector<Detection> runInner(const Frame& frame, const cv::Rect& roi, bool whole);
    [[nodiscard]] IDetector& innerFor(PixelFormat format);
    [[nodiscard]] float motionFraction(const cv::Rect2f& box, cv::Size frame) const;
    void record(const Stats& s);

    DetectorPtr inner_;
    Options opts_;
    BackgroundDetector bg_;
    mutable std::mutex stats_mutex_;
    Stats last_;
    Totals totals_;
};

}  // namespace fruitfinder
