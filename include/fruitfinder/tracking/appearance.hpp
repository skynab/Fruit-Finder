#pragma once

#include <array>

#include <opencv2/core.hpp>

namespace fruitfinder {

/// Settings for the appearance cue: a small colour histogram of each fruit (brightness
/// only on grayscale frames), compared when assigning detections to tracks. It tells
/// apart fruit of the same class that look different (a red and a green apple), which
/// position and class alone cannot do when they cross or reappear.
struct AppearanceConfig {
    bool enabled = true;
    float weight = 0.5f;             ///< cost added per unit of appearance distance (0..1)
    float max_distance = 0.4f;       ///< a track never takes a detection more different than
                                     ///< this (0 = identical, 1 = no colour in common) once
                                     ///< its appearance is settled, or once it has been lost
                                     ///< for a while (TrackerConfig::reid_after_s)
    int settle_detections = 5;       ///< clean (unoverlapped) detections that settle it
    bool check_template_matches = true; ///< --async, colour frames: also reject per-frame
                                     ///< template matches whose colours differ (one histogram
                                     ///< per track per frame, ~10 us)
    float update_rate = 0.15f;       ///< how fast a track's histogram follows new detections
    int max_samples = 20;            ///< pixels sampled per side of the box (bounds the cost:
                                     ///< at most max_samples² pixels per detection)
    float inner_frac = 0.6f;         ///< central part of the box that is sampled (the corners
                                     ///< of a round fruit's box are background)
};

/// How a fruit looks: a normalised histogram of hue x saturation plus brightness (colour
/// frames), or of brightness alone (grayscale frames).
struct Signature {
    static constexpr int kHueBins = 8;
    static constexpr int kValBins = 8;
    // Layout: [0] grey (low saturation), [1, 1 + 2 * kHueBins) hue x {medium, high}
    // saturation, then kValBins brightness bins.
    static constexpr int kBins = 1 + 2 * kHueBins + kValBins;

    std::array<float, kBins> h{};
    bool valid = false;
    bool colour = false;  ///< computed from a colour image (only like is compared to like)
};

/// Signature of the central part of @p box in @p image (CV_8UC1 or CV_8UC3 BGR). Invalid
/// when the box is mostly off-image or tiny.
[[nodiscard]] Signature computeSignature(const cv::Mat& image, const cv::Rect2f& box,
                                         const AppearanceConfig& cfg);

/// Hellinger distance between two signatures, 0 (identical) .. 1 (nothing in common).
/// Returns a negative value when they can't be compared (invalid, or colour vs grey).
[[nodiscard]] float signatureDistance(const Signature& a, const Signature& b);

/// Blend @p s into @p into at @p rate (0..1); copies it when @p into is not valid yet.
void blendSignature(Signature& into, const Signature& s, float rate);

}  // namespace fruitfinder
