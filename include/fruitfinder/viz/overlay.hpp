#pragma once

#include <cstdint>
#include <deque>
#include <string>
#include <unordered_map>
#include <vector>

#include <opencv2/core.hpp>

#include "fruitfinder/detection/detection.hpp"
#include "fruitfinder/sources/synthetic_source.hpp"
#include "fruitfinder/tracking/tracker.hpp"

namespace fruitfinder {

/// Distinct, readable colour for an integer id (BGR).
[[nodiscard]] cv::Scalar idColor(int id);

/// Semi-transparent text panel in the top-left corner of a BGR image.
void drawInfoPanel(cv::Mat& bgr, const std::vector<std::string>& lines);

/// Boxes, centres and labels for synthetic ground truth.
void drawGroundTruth(cv::Mat& bgr, const std::vector<GroundTruth>& truth);

/// Thick class-coloured boxes with "class score" labels.
void drawDetections(cv::Mat& bgr, const std::vector<Detection>& dets);

/// Confirmed tracks (box + "#id class"), lost tracks (thin, grey), and centre trails.
void drawTracks(cv::Mat& bgr, const std::vector<Track>& tracks,
                const std::unordered_map<uint32_t, std::deque<cv::Point2f>>& trails);

}  // namespace fruitfinder
