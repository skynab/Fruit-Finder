#include "fruitfinder/tracking/track_axes.hpp"

namespace fruitfinder {

const TrackAxisMap& TrackAxes::update(const cv::Mat& image, const std::vector<Track>& tracks) {
    current_.clear();
    TrackAxisMap still_known;
    for (const Track& t : tracks) {
        if (t.state == TrackState::Tentative) {
            continue;
        }
        const auto prev = last_known_.find(t.id);
        if (prev != last_known_.end()) {
            still_known.insert(*prev);  // lost tracks keep theirs for when they come back
        }
        if (num_points_ < 2 || t.state != TrackState::Confirmed || !hasAxis(t.cls)) {
            continue;
        }
        auto axis = estimateAxis(image, t.box, t.cls, num_points_);
        if (!axis) {
            continue;
        }
        if (prev != last_known_.end()) {
            orientLike(*axis, prev->second);
        }
        still_known[t.id] = *axis;
        current_.emplace(t.id, std::move(*axis));
    }
    last_known_ = std::move(still_known);
    return current_;
}

}  // namespace fruitfinder
