#pragma once

#include <cstddef>
#include <string>

#include "fruitfinder/detection/detection_filter.hpp"
#include "fruitfinder/tracking/tracker.hpp"
#include "fruitfinder/viz/overlay.hpp"
#include "fruitfinder/viz/viewer.hpp"

namespace fruitfinder {

/// Viewer sliders for the detection filter, shared by the normal and async viewers:
///   Fruit      0 = all, 1..10 = banana .. pear
///   Max fruit  0 = unlimited, else at most this many (the most confident)
///   Min conf % detections below this confidence are ignored
inline constexpr int kMaxFruitSlider = 20;

/// DNN models keep raw outputs down to this score, so the confidence cutoff can go lower
/// than the threshold in their config.
inline constexpr float kDnnScoreFloor = 0.05f;

/// With the filter in front, the confidence cutoff is the one score gate: every detection
/// that passes it may start or extend a track (the tracker's own high/low score bands are
/// switched off).
inline void useFilterCutoff(TrackerConfig& cfg) {
    cfg.high_score = 0.f;
    cfg.low_score = 0.f;
    cfg.new_track_score = 0.f;
}

/// e.g. "all fruit, min conf 30%, no limit".
[[nodiscard]] std::string filterDescription(const DetectionFilter& filter);

void addFilterSliders(Viewer& viewer, const DetectionFilter& filter);

/// Copies slider changes into @p filter (call once per shown frame) and returns what to draw.
TrackFilter syncFilterSliders(Viewer& viewer, DetectionFilter& filter);

/// The c key: next fruit choice (all, banana, apple, ..., pear, all).
void cycleFruit(Viewer& viewer, DetectionFilter& filter);

/// Status-line part, e.g. "2 apple (max 3) | conf >= 30%".
[[nodiscard]] std::string filterStatus(const DetectionFilter& filter, size_t shown);

}  // namespace fruitfinder
