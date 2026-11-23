#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "fruitfinder/core/frame.hpp"
#include "fruitfinder/detection/fruit.hpp"

namespace fruitfinder {

/// One detected fruit in one frame.
struct Detection {
    cv::Rect2f box;                     ///< pixels, in the frame's coordinates
    FruitClass cls = FruitClass::Unknown;
    float score = 0.f;                  ///< 0..1
    int64_t t_ns = 0;                   ///< timestamp of the frame it came from
    int camera = 0;
};

/// Finds fruit in a single frame. Implementations: ClassicalDetector, DnnDetector.
class IDetector {
public:
    virtual ~IDetector() = default;

    /// Detect fruit in @p frame. Returns an empty list for unsupported formats.
    virtual std::vector<Detection> detect(const Frame& frame) = 0;

    [[nodiscard]] virtual bool supports(PixelFormat format) const = 0;
    [[nodiscard]] virtual std::string name() const = 0;
};

using DetectorPtr = std::unique_ptr<IDetector>;

/// Intersection over union of two boxes (0 when either is empty).
[[nodiscard]] float iou(const cv::Rect2f& a, const cv::Rect2f& b);

/// Greedy non-maximum suppression: keeps the highest-scoring box of every group that
/// overlaps by more than @p iou_threshold. With @p class_agnostic = false only boxes of
/// the same class suppress each other. Output is sorted by descending score.
[[nodiscard]] std::vector<Detection> nonMaxSuppression(std::vector<Detection> dets,
                                                       float iou_threshold,
                                                       bool class_agnostic = false);

}  // namespace fruitfinder
