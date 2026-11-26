#pragma once

#include <cstdint>
#include <unordered_map>
#include <vector>

#include <opencv2/core.hpp>

#include "fruitfinder/detection/fruit_shape.hpp"
#include "fruitfinder/tracking/tracker.hpp"

namespace fruitfinder {

using TrackAxisMap = std::unordered_map<uint32_t, FruitAxis>;

/// Centre-line points (estimateAxis) for every confirmed track of an elongated class, with
/// each track's tips kept in the same order from frame to frame. One instance per consumer
/// thread (it remembers the previous points).
class TrackAxes {
public:
    explicit TrackAxes(int num_points = 4) : num_points_(num_points) {}

    /// Axes of @p tracks in @p image (the frame the tracks were updated with). Tracks whose
    /// axis cannot be found this frame are left out. num_points 0 = always empty.
    const TrackAxisMap& update(const cv::Mat& image, const std::vector<Track>& tracks);

    [[nodiscard]] const TrackAxisMap& current() const { return current_; }
    [[nodiscard]] int numPoints() const { return num_points_; }

private:
    int num_points_;
    TrackAxisMap current_;
    TrackAxisMap last_known_;  ///< last axis per live track, for keeping the order
};

}  // namespace fruitfinder
