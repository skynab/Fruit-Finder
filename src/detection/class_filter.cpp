#include "fruitfinder/detection/class_filter.hpp"

#include <algorithm>
#include <utility>

namespace fruitfinder {

ClassFilterDetector::ClassFilterDetector(DetectorPtr inner, std::optional<FruitClass> only)
    : inner_(std::move(inner)), only_(only ? static_cast<int>(*only) : -1) {}

std::vector<Detection> ClassFilterDetector::detect(const Frame& frame) {
    std::vector<Detection> dets = inner_->detect(frame);
    const int only = only_.load(std::memory_order_relaxed);
    if (only >= 0) {
        std::erase_if(dets, [only](const Detection& d) { return static_cast<int>(d.cls) != only; });
    }
    return dets;
}

bool ClassFilterDetector::supports(PixelFormat format) const { return inner_->supports(format); }

std::string ClassFilterDetector::name() const { return inner_->name(); }

void ClassFilterDetector::setOnly(std::optional<FruitClass> only) {
    only_.store(only ? static_cast<int>(*only) : -1, std::memory_order_relaxed);
}

std::optional<FruitClass> ClassFilterDetector::only() const {
    const int v = only_.load(std::memory_order_relaxed);
    return v < 0 ? std::nullopt : std::optional<FruitClass>(static_cast<FruitClass>(v));
}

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
