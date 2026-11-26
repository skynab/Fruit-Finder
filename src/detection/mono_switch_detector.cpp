#include "fruitfinder/detection/mono_switch_detector.hpp"

#include <utility>

namespace fruitfinder {

MonoSwitchDetector::MonoSwitchDetector(DetectorPtr colour, DetectorPtr mono)
    : colour_(std::move(colour)), mono_(std::move(mono)) {}

std::vector<Detection> MonoSwitchDetector::detect(const Frame& frame) {
    const bool is_mono = frame.format == PixelFormat::Mono8;
    last_.store(is_mono ? 1 : 0, std::memory_order_relaxed);
    return (is_mono ? mono_ : colour_)->detect(frame);
}

bool MonoSwitchDetector::supports(PixelFormat format) const {
    return format == PixelFormat::Mono8 ? mono_->supports(format) : colour_->supports(format);
}

std::string MonoSwitchDetector::name() const {
    switch (last_.load(std::memory_order_relaxed)) {
        case 0: return colour_->name();
        case 1: return mono_->name() + " (mono)";
        default: return colour_->name() + " / mono: " + mono_->name();
    }
}

}  // namespace fruitfinder
