#pragma once

#include <atomic>
#include <optional>
#include <string>
#include <vector>

#include "fruitfinder/detection/detection.hpp"

namespace fruitfinder {

/// Wraps a detector and passes on only the detections the user asked for: one fruit class
/// (or all), a minimum confidence, and at most N fruit (the N most confident). Every
/// setting can change at any time from another thread (the viewer), so it also works when
/// the detector runs on the async pipeline's detector thread.
///
/// It sits in front of everything that consumes detections (tracker, track output, eval).
class DetectionFilter final : public IDetector {
public:
    explicit DetectionFilter(DetectorPtr inner);

    std::vector<Detection> detect(const Frame& frame) override;
    [[nodiscard]] bool supports(PixelFormat format) const override;
    [[nodiscard]] std::string name() const override;

    /// nullopt = all classes.
    void setOnly(std::optional<FruitClass> only);
    [[nodiscard]] std::optional<FruitClass> only() const;

    /// Detections scoring below this (0..1) are dropped.
    void setMinScore(float score);
    [[nodiscard]] float minScore() const;

    /// Keep at most this many detections per frame, highest scores first. 0 = unlimited.
    void setMaxCount(int count);
    [[nodiscard]] int maxCount() const;

    [[nodiscard]] IDetector& inner() { return *inner_; }

private:
    DetectorPtr inner_;
    std::atomic<int> only_{-1};        ///< FruitClass value, or -1 for all
    std::atomic<float> min_score_{0.f};
    std::atomic<int> max_count_{0};
};

/// Slider position <-> class choice: 0 = all, k = FruitClass(k - 1) for k = 1..kFruitClassCount.
[[nodiscard]] std::optional<FruitClass> fruitChoiceFromIndex(int index);
[[nodiscard]] int fruitChoiceToIndex(std::optional<FruitClass> only);

}  // namespace fruitfinder
