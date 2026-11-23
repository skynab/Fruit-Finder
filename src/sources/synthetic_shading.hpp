#pragma once

// Internal helpers for SyntheticSource's shaded rendering. Not part of the public API.

#include <cstdint>

#include <opencv2/core.hpp>

#include "fruitfinder/sources/synthetic_source.hpp"

namespace fruitfinder::detail {

/// Shaded, textured ellipsoid (apple, orange, berry, …), alpha-blended into a BGR image.
/// @param half_axes  semi-axes in pixels (along the object's own x/y before rotation)
void drawShadedEllipsoid(cv::Mat& bgr, cv::Point2f center, cv::Size2f half_axes,
                         float angle_deg, const cv::Scalar& color, SynthTexture texture,
                         uint32_t seed);

/// Shaded banana: curved cylinder along the same arc as the flat renderer (radius of
/// curvature 0.8 x length), with ridges, brown tips and speckles.
void drawShadedBanana(cv::Mat& bgr, cv::Point2f center, float length, float thickness,
                      float angle_deg, const cv::Scalar& color, uint32_t seed);

/// Small stem (apple/pear) or green calyx (strawberry) near the top of an ellipsoid. Stays
/// inside the ellipse so ground-truth boxes are unaffected.
void drawTopDecoration(cv::Mat& bgr, const std::string& label, cv::Point2f center,
                       cv::Size2f half_axes, float angle_deg);

/// Soft elliptical shadow that darkens what is already drawn.
void drawSoftShadow(cv::Mat& bgr, cv::Point2f center, cv::Size2f half_axes, float angle_deg,
                    float strength);

/// Add static low-frequency blotches and fine grain to a background image.
void addBackgroundTexture(cv::Mat& bgr, double amount, uint64_t seed);

}  // namespace fruitfinder::detail
