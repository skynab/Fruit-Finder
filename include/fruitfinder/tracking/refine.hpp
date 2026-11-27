#pragma once

#include <opencv2/core.hpp>

namespace fruitfinder {

/// Settings for per-frame position refinement by template matching.
struct RefineConfig {
    bool enabled = true;
    int max_template_px = 40;     ///< templates are downscaled so their long side is <= this
    float min_score = 0.6f;       ///< normalised cross-correlation needed to accept a match
    float blend_above = 0.7f;     ///< update the template only on matches at least this good
    float template_blend = 0.2f;  ///< how much of the new appearance to blend in (detections
                                  ///< re-anchor the template, which bounds drift)
    int min_radius_px = 4;        ///< search radius around the prediction, full-res pixels
    int max_radius_px = 120;
    double meas_noise_px = 1.0;   ///< position noise assumed for a template match
    double max_miss_s = 0.05;     ///< keep reporting a track on its prediction for this long
                                  ///< when template matching fails (spin, blur, occlusion)
    int min_miss_frames = 3;      ///< ...but for at least this many frames: at 30 fps 0.05 s
                                  ///< is one motion-blurred frame, and the box would vanish
                                  ///< until the (slow) detector finds the fruit again
    float anchor_min_score = 0.75f; ///< drift correction: re-align on the template from the last
                                    ///< detection when it still matches at least this well
    bool coarse_to_fine = true;   ///< large searches: match at 1/2 or 1/4 resolution first,
                                  ///< then refine around the best coarse candidates
    int coarse_candidates = 2;    ///< coarse peaks refined at full template resolution
    int coarse_min_radius = 6;    ///< search radius (template pixels) from which to go coarse
};

/// Grayscale appearance of a tracked fruit, possibly downscaled.
struct Template {
    cv::Mat patch;        ///< CV_32F grayscale (accumulates blended appearance)
    cv::Mat patch8;       ///< CV_8U copy used for matching (faster than float)
    int scale = 1;        ///< full-res pixels per template pixel
    cv::Size full_size;   ///< size in full-resolution pixels

    [[nodiscard]] bool valid() const { return !patch.empty(); }
};

/// Cut a template for @p box out of @p image (Mono8 or BGR8). Returns an invalid template
/// when the box is mostly off-image, tiny, or textureless.
[[nodiscard]] Template makeTemplate(const cv::Mat& image, const cv::Rect2f& box,
                                    const RefineConfig& cfg);

struct TemplateMatch {
    bool found = false;
    cv::Point2f center;   ///< full-res centre of the best match
    float score = 0.f;    ///< normalised cross-correlation, -1..1
};

/// Search for @p templ within @p radius_px of @p predicted (full-res centre) in @p image.
[[nodiscard]] TemplateMatch findTemplate(const cv::Mat& image, const Template& templ,
                                         cv::Point2f predicted, int radius_px,
                                         const RefineConfig& cfg);

/// Zero-mean normalised cross-correlation of @p templ over @p image (both CV_8UC1), the
/// same measure as cv::matchTemplate(TM_CCOEFF_NORMED); flat image windows score 0.
/// Computed directly (no DFT), which is much faster for the small searches used here.
/// @p result is CV_32F of size (image - templ + 1).
void matchNccDirect(const cv::Mat& image, const cv::Mat& templ, cv::Mat& result);

/// Blend the appearance at @p center in @p image into @p templ (rate 0..1).
void blendTemplate(Template& templ, const cv::Mat& image, cv::Point2f center, float rate);

}  // namespace fruitfinder
