#pragma once

#include <array>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "fruitfinder/detection/detection.hpp"
#include "fruitfinder/sources/synthetic_source.hpp"

namespace fruitfinder {

/// A labelled object to compare detections against.
struct TruthBox {
    cv::Rect2f box;
    FruitClass cls = FruitClass::Unknown;
    bool ignore = false;  ///< mostly hidden or off-image: neither a hit nor a miss
};

/// Convert synthetic ground truth into TruthBoxes: the visible part of each object
/// (clipped to the image, minus what objects in front hide). Objects with less than
/// @p min_visible of their shape visible are marked ignore; labels that are not fruit
/// names are dropped.
[[nodiscard]] std::vector<TruthBox> truthFromSynthetic(const std::vector<GroundTruth>& gt,
                                                       cv::Size image,
                                                       float min_visible = 0.5f);

struct MatchCounts {
    int tp = 0;
    int fp = 0;
    int fn = 0;
    [[nodiscard]] double precision() const { return tp + fp > 0 ? double(tp) / (tp + fp) : 0.0; }
    [[nodiscard]] double recall() const { return tp + fn > 0 ? double(tp) / (tp + fn) : 0.0; }
};

/// Accumulates per-class precision/recall over many frames. A detection is a true
/// positive when it overlaps an unmatched truth box of the same class with IoU >=
/// threshold (greedy, highest score first). An Unknown-class detection may match a truth
/// box of any class and then counts for that class; unmatched, it is a false positive
/// under "unknown".
class DetectionEvaluator {
public:
    explicit DetectionEvaluator(float iou_threshold = 0.5f) : iou_threshold_(iou_threshold) {}

    void add(const std::vector<Detection>& dets, const std::vector<TruthBox>& truth);

    [[nodiscard]] const MatchCounts& counts(FruitClass c) const {
        return per_class_[static_cast<size_t>(c)];
    }
    [[nodiscard]] MatchCounts total() const;
    [[nodiscard]] double meanMatchedIou() const {
        return matched_ > 0 ? iou_sum_ / matched_ : 0.0;
    }
    [[nodiscard]] int frames() const { return frames_; }
    /// True positives made by Unknown-class detections (found, but not named).
    [[nodiscard]] int unnamedHits() const { return unnamed_hits_; }

    /// Multi-line table: class, TP, FP, FN, precision, recall.
    [[nodiscard]] std::string report() const;

private:
    float iou_threshold_;
    std::array<MatchCounts, kFruitClassCount + 1> per_class_{};
    double iou_sum_ = 0.0;
    int matched_ = 0;
    int frames_ = 0;
    int unnamed_hits_ = 0;
};

}  // namespace fruitfinder
