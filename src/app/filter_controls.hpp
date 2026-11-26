#pragma once

#include <cstddef>
#include <optional>
#include <string>

#include "fruitfinder/detection/detection_filter.hpp"
#include "fruitfinder/detection/motion_gated_detector.hpp"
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

/// The motion gate in @p detector (directly or behind a DetectionFilter), or nullptr.
[[nodiscard]] MotionGatedDetector* findMotionGate(IDetector* detector);

/// "3 moving, 2 crops (9%)" / "4 moving, full frame" / "nothing moving" (+ static dropped).
[[nodiscard]] std::string motionStatus(const MotionGatedDetector::Stats& s);

/// End-of-run summary: how often the gate skipped, cropped or ran full frames, and the
/// network work done compared with a full-frame pass on every frame.
[[nodiscard]] std::string motionSummary(const MotionGatedDetector::Totals& t);

// ---- Mono toggle: simulate a grayscale camera (OptiTrack) on a colour source -------------

/// Adds the Mono slider (0 = colour as the source sends it, 1 = 8-bit grayscale).
void addMonoSlider(Viewer& viewer, bool mono);

/// What the user asked for this frame: the m key flips @p mono, moving the slider sets it.
/// nullopt when neither happened.
[[nodiscard]] std::optional<bool> monoRequest(const Viewer& viewer, bool mono, bool key_pressed);

/// Applies @p want to @p mono unless a recording is running (a recording keeps one pixel
/// format), keeps the slider in step, and logs the change, warning when @p detector cannot
/// work on grayscale. Returns true when @p mono changed.
bool applyMonoRequest(Viewer& viewer, bool& mono, std::optional<bool> want, bool recording,
                      const IDetector* detector);

}  // namespace fruitfinder
