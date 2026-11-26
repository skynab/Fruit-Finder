#pragma once

#include <atomic>
#include <string>
#include <vector>

#include "fruitfinder/detection/detection.hpp"

namespace fruitfinder {

/// Sends grayscale (Mono8) frames to one detector and colour frames to another, so the
/// viewer's Mono switch (or a mono camera) can use a grayscale-trained model while colour
/// keeps the colour model. `--mono_detector=SPEC` builds one around `--detector`.
class MonoSwitchDetector final : public IDetector {
public:
    MonoSwitchDetector(DetectorPtr colour, DetectorPtr mono);

    std::vector<Detection> detect(const Frame& frame) override;
    [[nodiscard]] bool supports(PixelFormat format) const override;
    /// Name of the detector that handled the latest frame (both until the first frame).
    [[nodiscard]] std::string name() const override;

    /// The detector for frames of @p format (and remember it for name()); for callers that
    /// run it themselves, such as MotionGatedDetector on crops.
    IDetector& pick(PixelFormat format);

    [[nodiscard]] IDetector& colour() { return *colour_; }
    [[nodiscard]] IDetector& mono() { return *mono_; }

private:
    DetectorPtr colour_, mono_;
    std::atomic<int> last_{-1};  ///< -1 none yet, 0 colour, 1 mono (read by the UI thread)
};

}  // namespace fruitfinder
