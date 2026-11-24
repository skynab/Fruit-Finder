#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "fruitfinder/detection/detection.hpp"
#include "fruitfinder/sources/synthetic_source.hpp"

namespace fruitfinder {

/// "Perfect" detector for synthetic scenes: turns the source's ground truth for the frame
/// just read into detections, optionally degraded with box noise, misses and false
/// positives. Lets the tracker be tested independently of detector quality.
class OracleDetector final : public IDetector {
public:
    struct Options {
        float position_noise_px = 0.f;    ///< std of box centre jitter
        float size_noise_frac = 0.f;      ///< std of relative width/height jitter
        float miss_rate = 0.f;            ///< probability a visible object is not reported
        float false_positives = 0.f;      ///< mean number of random false boxes per frame
        float score = 0.9f;               ///< score of true detections
        float min_visible = 0.5f;         ///< skip objects with less of their shape visible
                                          ///< (behind objects in front, or off-image);
                                          ///< partly hidden ones get their visible box,
                                          ///< like a real detector
        float latency_ms = 0.f;           ///< simulated inference time: detect() busy-waits this
                                          ///< long, like a real network keeping a core busy
                                          ///< (sleeping overshoots badly on some OSes, e.g.
                                          ///< macOS timer coalescing on CI runners)
        uint64_t seed = 1;
    };

    /// @param source  must outlive the detector; detect() uses its latest ground truth.
    OracleDetector(const SyntheticSource& source, Options options)
        : source_(source), opts_(options) {}

    std::vector<Detection> detect(const Frame& frame) override;
    [[nodiscard]] bool supports(PixelFormat) const override { return true; }
    [[nodiscard]] std::string name() const override;

private:
    const SyntheticSource& source_;
    Options opts_;
};

}  // namespace fruitfinder
