#include "fruitfinder/detection/oracle_detector.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <thread>

#include "fruitfinder/detection/eval.hpp"

namespace fruitfinder {

std::vector<Detection> OracleDetector::detect(const Frame& frame) {
    if (opts_.latency_ms > 0.f) {
        // Busy-wait rather than sleep: a sleep of 20 ms took ~50 ms on macOS CI runners
        // (timer coalescing), which silently halved the simulated detector rate.
        const auto deadline = std::chrono::steady_clock::now() +
                              std::chrono::microseconds(static_cast<int64_t>(opts_.latency_ms * 1000.f));
        while (std::chrono::steady_clock::now() < deadline) {
            std::this_thread::yield();
        }
    }
    std::vector<Detection> out;
    const cv::Size size = frame.image.size();
    // Seeded per frame so results are reproducible and independent of call order.
    cv::RNG rng(opts_.seed * 0x9E3779B97F4A7C15ULL + frame.id * 0xBF58476D1CE4E5B9ULL + 17u);
    const cv::Rect2f image(0.f, 0.f, static_cast<float>(size.width),
                           static_cast<float>(size.height));

    // Ground truth at this frame's own time (not "the last frame read"), so the oracle also
    // works when the detector runs behind the source on another thread.
    const auto truth = source_.groundTruthAt(static_cast<double>(frame.t_ns) * 1e-9);
    for (const TruthBox& t : truthFromSynthetic(truth, size, opts_.min_visible)) {
        if (t.ignore || rng.uniform(0.f, 1.f) < opts_.miss_rate) {
            continue;
        }
        cv::Rect2f b = t.box;
        if (opts_.position_noise_px > 0.f) {
            b.x += static_cast<float>(rng.gaussian(opts_.position_noise_px));
            b.y += static_cast<float>(rng.gaussian(opts_.position_noise_px));
        }
        if (opts_.size_noise_frac > 0.f) {
            const float sw = 1.f + static_cast<float>(rng.gaussian(opts_.size_noise_frac));
            const float sh = 1.f + static_cast<float>(rng.gaussian(opts_.size_noise_frac));
            const cv::Point2f c(b.x + b.width / 2.f, b.y + b.height / 2.f);
            b.width = std::max(2.f, b.width * sw);
            b.height = std::max(2.f, b.height * sh);
            b.x = c.x - b.width / 2.f;
            b.y = c.y - b.height / 2.f;
        }
        b &= image;
        if (b.area() <= 0.f) {
            continue;
        }
        out.push_back({b, t.cls, opts_.score, frame.t_ns, frame.camera});
    }

    // Poisson-ish number of false positives: whole part + Bernoulli remainder.
    int fps = static_cast<int>(opts_.false_positives);
    if (rng.uniform(0.f, 1.f) < opts_.false_positives - static_cast<float>(fps)) {
        ++fps;
    }
    for (int i = 0; i < fps; ++i) {
        const float w = rng.uniform(15.f, 80.f);
        const float h = w * rng.uniform(0.7f, 1.4f);
        const cv::Rect2f b(rng.uniform(0.f, std::max(1.f, image.width - w)),
                           rng.uniform(0.f, std::max(1.f, image.height - h)), w, h);
        const auto cls = static_cast<FruitClass>(rng.uniform(0, kFruitClassCount));
        out.push_back({b, cls, rng.uniform(0.2f, 0.6f), frame.t_ns, frame.camera});
    }
    return out;
}

std::string OracleDetector::name() const {
    return cv::format("oracle (noise %.1f px, miss %.0f%%, fp %.1f/frame, latency %.0f ms)",
                      opts_.position_noise_px, opts_.miss_rate * 100.f, opts_.false_positives,
                      opts_.latency_ms);
}

}  // namespace fruitfinder
