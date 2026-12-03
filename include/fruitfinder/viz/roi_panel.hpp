#pragma once

#include <cstdint>
#include <vector>

#include <opencv2/core.hpp>

#include "fruitfinder/tracking/tracker.hpp"
#include "fruitfinder/viz/overlay.hpp"

namespace fruitfinder {

/// Square crop window around @p box: the box's longer side plus a margin on every side
/// (at least @p min_side px), centred on the box. It may extend past the image edges.
[[nodiscard]] cv::Rect2f roiWindow(const cv::Rect2f& box, float min_side = 48.f);

/// Zoomed view of the primary fruit, drawn as a square panel to the right of the main view
/// (viewer z key, --roi). The primary fruit is the most confident shown track; the panel
/// keeps following it while it stays shown, so two fruit of similar confidence do not make
/// it flip back and forth. The crop window is smoothed over frames so box jitter does not
/// shake the zoomed picture.
class RoiPanel {
public:
    /// Returns @p view (BGR) with the panel appended on its right (square, view.rows high).
    /// @p image is the frame without overlays (Mono8 or BGR8, same size as @p view): the
    /// panel shows it cropped around the primary fruit and scaled up to fill the panel.
    [[nodiscard]] cv::Mat compose(const cv::Mat& view, const cv::Mat& image,
                                  const std::vector<Track>& tracks, const TrackFilter& filter = {});

    /// Id of the track the panel follows; 0 when none is shown.
    [[nodiscard]] uint32_t primaryId() const { return id_; }

    /// Current (smoothed) crop window in image pixels; empty when there is no primary fruit.
    [[nodiscard]] cv::Rect2f window() const { return window_; }

private:
    const Track* pickPrimary(const std::vector<Track>& tracks, const TrackFilter& filter);

    uint32_t id_ = 0;
    cv::Rect2f window_;
};

}  // namespace fruitfinder
