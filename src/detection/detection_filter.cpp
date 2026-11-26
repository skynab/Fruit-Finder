#include "fruitfinder/detection/detection_filter.hpp"

#include <algorithm>
#include <utility>

namespace fruitfinder {

DetectionFilter::DetectionFilter(DetectorPtr inner) : inner_(std::move(inner)) {}

std::vector<Detection> DetectionFilter::detect(const Frame& frame) {
    std::vector<Detection> dets = inner_->detect(frame);
    const int only = only_.load(std::memory_order_relaxed);
    const float min_score = min_score_.load(std::memory_order_relaxed);
    std::erase_if(dets, [&](const Detection& d) {
        return d.score < min_score || (only >= 0 && static_cast<int>(d.cls) != only);
    });
    const int max_count = max_count_.load(std::memory_order_relaxed);
    if (max_count > 0 && dets.size() > static_cast<size_t>(max_count)) {
        std::partial_sort(dets.begin(), dets.begin() + max_count, dets.end(),
                          [](const Detection& a, const Detection& b) { return a.score > b.score; });
        dets.resize(static_cast<size_t>(max_count));
    }
    return dets;
}

bool DetectionFilter::supports(PixelFormat format) const { return inner_->supports(format); }

std::string DetectionFilter::name() const { return inner_->name(); }

void DetectionFilter::setOnly(std::optional<FruitClass> only) {
    only_.store(only && *only != FruitClass::Unknown ? static_cast<int>(*only) : -1,
                std::memory_order_relaxed);
}

std::optional<FruitClass> DetectionFilter::only() const {
    const int v = only_.load(std::memory_order_relaxed);
    return v < 0 ? std::nullopt : std::optional<FruitClass>(static_cast<FruitClass>(v));
}

void DetectionFilter::setMinScore(float score) {
    min_score_.store(std::clamp(score, 0.f, 1.f), std::memory_order_relaxed);
}

float DetectionFilter::minScore() const { return min_score_.load(std::memory_order_relaxed); }

void DetectionFilter::setMaxCount(int count) {
    max_count_.store(std::max(0, count), std::memory_order_relaxed);
}

int DetectionFilter::maxCount() const { return max_count_.load(std::memory_order_relaxed); }

std::optional<FruitClass> fruitChoiceFromIndex(int index) {
    if (index <= 0 || index > kFruitClassCount) {
        return std::nullopt;
    }
    return static_cast<FruitClass>(index - 1);
}

int fruitChoiceToIndex(std::optional<FruitClass> only) {
    if (!only || *only == FruitClass::Unknown) {
        return 0;
    }
    return static_cast<int>(*only) + 1;
}

}  // namespace fruitfinder
