#pragma once

#include <atomic>
#include <optional>
#include <string>
#include <vector>

#include "fruitfinder/detection/detection.hpp"

namespace fruitfinder {

/// Wraps a detector and passes on only the detections of one chosen class (or all). The
/// choice can change at any time from another thread (the viewer), so it also works when
/// the detector runs on the async pipeline's detector thread.
class ClassFilterDetector final : public IDetector {
public:
    explicit ClassFilterDetector(DetectorPtr inner, std::optional<FruitClass> only = std::nullopt);

    std::vector<Detection> detect(const Frame& frame) override;
    [[nodiscard]] bool supports(PixelFormat format) const override;
    [[nodiscard]] std::string name() const override;

    /// nullopt = all classes.
    void setOnly(std::optional<FruitClass> only);
    [[nodiscard]] std::optional<FruitClass> only() const;

    [[nodiscard]] IDetector& inner() { return *inner_; }

private:
    DetectorPtr inner_;
    std::atomic<int> only_;  ///< FruitClass value, or -1 for all
};

/// Slider position <-> class choice: 0 = all, k = FruitClass(k - 1) for k = 1..kFruitClassCount.
[[nodiscard]] std::optional<FruitClass> fruitChoiceFromIndex(int index);
[[nodiscard]] int fruitChoiceToIndex(std::optional<FruitClass> only);

}  // namespace fruitfinder
