#pragma once

#include <optional>
#include <vector>

#include <opencv2/core.hpp>

#include "fruitfinder/detection/fruit.hpp"

namespace fruitfinder {

/// Points along an elongated fruit's centre line, tip to tip. A box says little about a
/// curved banana's position and nothing about its orientation; these points do.
struct FruitAxis {
    std::vector<cv::Point2f> points;  ///< image px, ordered from one tip to the other
    float angle_deg = 0.f;            ///< direction first -> last point (x right, y down), -180..180
    float length = 0.f;               ///< along the points, px
};

/// Classes that get an axis (elongated fruit): banana.
[[nodiscard]] bool hasAxis(FruitClass cls);

/// The fruit's centre line inside @p box (slightly enlarged) of @p image (BGR8 or Mono8).
///
/// Fruit pixels: in colour, the class's hue band (banana: yellow to green); in grey, or when
/// the hue test finds too little, an Otsu threshold on the box with the polarity that leaves
/// the added margin (background) mostly empty. The largest blob not spread along the margin
/// is kept (not "the blob at the box centre": a curved banana's box centre is in the hollow
/// of the curve). Its main
/// axis (PCA) gives the direction; @p num_points slices across that axis, evenly spaced from
/// tip to tip, give centroids on the (curved) centre line, the end ones moved out to the
/// tips. nullopt when too few pixels are found or the blob is not elongated (e.g. a banana
/// seen end-on). Points come out in an arbitrary but fixed order (see AxisKeeper).
[[nodiscard]] std::optional<FruitAxis> estimateAxis(const cv::Mat& image, const cv::Rect2f& box,
                                                    FruitClass cls, int num_points = 4);

/// Reverses @p axis if that puts its tips closer to @p previous's (so the first point stays
/// on the same end of the fruit from frame to frame).
void orientLike(FruitAxis& axis, const FruitAxis& previous);

}  // namespace fruitfinder
