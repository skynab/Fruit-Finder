#pragma once

#include <string>
#include <vector>

#include "fruitfinder/detection/detection.hpp"
#include "fruitfinder/detection/fruit.hpp"

namespace fruitfinder {

/// Colour + shape detector (no learning). For each fruit with a ClassicalRule:
/// HSV threshold -> morphological clean-up -> external contours -> keep contours whose
/// area, aspect ratio, circularity and solidity match the rule.
///
/// A development stand-in: works on plain backgrounds and synthetic scenes, not in
/// clutter, and needs colour (BGR8) frames.
class ClassicalDetector final : public IDetector {
public:
    struct Options {
        int blur_ksize = 5;         ///< Gaussian blur before thresholding (0 = off)
        int morph_ksize = 5;        ///< open/close kernel size (0 = off)
        float min_area_px = 80.f;   ///< global minimum contour area
        float nms_iou = 0.5f;       ///< class-agnostic overlap suppression
    };

    explicit ClassicalDetector(FruitCatalog catalog);
    ClassicalDetector(FruitCatalog catalog, Options options);

    std::vector<Detection> detect(const Frame& frame) override;
    [[nodiscard]] bool supports(PixelFormat f) const override { return f == PixelFormat::BGR8; }
    [[nodiscard]] std::string name() const override { return "classical"; }

    /// Binary mask of pixels matching @p rule's colour range (for debugging/tuning).
    [[nodiscard]] static cv::Mat colorMask(const cv::Mat& hsv, const ClassicalRule& rule);

private:
    FruitCatalog catalog_;
    Options opts_;
    cv::Mat blurred_, hsv_, mask_, tmp_;
};

}  // namespace fruitfinder
