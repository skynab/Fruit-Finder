#pragma once

#include <cstdint>
#include <deque>
#include <optional>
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

/// Recent centres per track id, for drawing trails.
using TrailMap = std::unordered_map<uint32_t, std::deque<cv::Point2f>>;

/// Appends each confirmed track's centre (at most @p max_len kept) and forgets tracks that
/// are gone. A lost track keeps its trail but adds nothing while it coasts, so its predicted
/// drift never draws a streak across the image.
void updateTrails(TrailMap& trails, const std::vector<Track>& tracks, size_t max_len = 60);

/// Full (debug) view: confirmed tracks (box + "#id class"), lost tracks (thin, grey),
/// velocity arrows and centre trails. With @p only set, tracks of other classes are skipped
/// (they would otherwise linger until they time out after the class choice changed).
void drawTracks(cv::Mat& bgr, const std::vector<Track>& tracks, const TrailMap& trails,
                std::optional<FruitClass> only = std::nullopt);

/// Minimal view: confirmed tracks only — box, centre dot, "#id class" and the last
/// @p trail_len centres. @p only as for drawTracks.
void drawTracksMinimal(cv::Mat& bgr, const std::vector<Track>& tracks, const TrailMap& trails,
                       std::optional<FruitClass> only = std::nullopt, size_t trail_len = 20);

/// One line of text on a dark strip along the top edge.
void drawStatusBar(cv::Mat& bgr, const std::string& text);

}  // namespace fruitfinder
