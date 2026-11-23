#include "fruitfinder/detection/detection.hpp"

#include <algorithm>

namespace fruitfinder {

float iou(const cv::Rect2f& a, const cv::Rect2f& b) {
    const float inter = (a & b).area();
    const float uni = a.area() + b.area() - inter;
    return uni > 0.f ? inter / uni : 0.f;
}

std::vector<Detection> nonMaxSuppression(std::vector<Detection> dets, float iou_threshold,
                                         bool class_agnostic) {
    std::stable_sort(dets.begin(), dets.end(),
                     [](const Detection& x, const Detection& y) { return x.score > y.score; });
    std::vector<Detection> kept;
    kept.reserve(dets.size());
    for (const auto& d : dets) {
        const bool suppressed = std::any_of(kept.begin(), kept.end(), [&](const Detection& k) {
            return (class_agnostic || k.cls == d.cls) && iou(k.box, d.box) > iou_threshold;
        });
        if (!suppressed) {
            kept.push_back(d);
        }
    }
    return kept;
}

}  // namespace fruitfinder
