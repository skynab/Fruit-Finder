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
#include "fruitfinder/tracking/track_axes.hpp"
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

/// Which tracks to show. The detection filter already limits what the tracker sees; this
/// also hides tracks that predate a change of choice (they would linger until timeout).
struct TrackFilter {
    std::optional<FruitClass> only;  ///< nullopt = all classes
    int max_count = 0;               ///< show at most this many (most confident); 0 = unlimited
};

/// The confirmed tracks that pass @p filter, most confident first.
[[nodiscard]] std::vector<const Track*> shownTracks(const std::vector<Track>& tracks,
                                                    const TrackFilter& filter);

/// Full (debug) view: confirmed tracks (box + "#id class confidence"), lost tracks (thin,
/// grey, of the chosen class), velocity arrows and centre trails.
void drawTracks(cv::Mat& bgr, const std::vector<Track>& tracks, const TrailMap& trails,
                const TrackFilter& filter = {});

/// Minimal view: shownTracks() only — box, centre dot, "#id class NN%" (smoothed detector
/// confidence) and the last @p trail_len centres.
void drawTracksMinimal(cv::Mat& bgr, const std::vector<Track>& tracks, const TrailMap& trails,
                       const TrackFilter& filter = {}, size_t trail_len = 20);

/// Centre-line points of the shown tracks (banana): a curve through them in the track's
/// colour, the first point (tip 1) larger.
void drawAxes(cv::Mat& bgr, const std::vector<Track>& tracks, const TrackAxisMap& axes,
              const TrackFilter& filter = {});

/// One line of text on a dark strip along the top edge.
void drawStatusBar(cv::Mat& bgr, const std::string& text);

}  // namespace fruitfinder
