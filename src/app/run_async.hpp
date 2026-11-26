#pragma once

#include "app_config.hpp"
#include "fruitfinder/detection/detection.hpp"
#include "fruitfinder/io/frame_stream.hpp"
#include "fruitfinder/io/label_truth.hpp"
#include "fruitfinder/io/recording.hpp"
#include "fruitfinder/output/track_output.hpp"
#include "fruitfinder/sources/frame_source.hpp"
#include "fruitfinder/sources/synthetic_source.hpp"

namespace fruitfinder {

/// Run the threaded high-rate pipeline (--async): capture, tracking with per-frame
/// template refinement, and the detector on its own thread. Shows a viewer (unless
/// headless), writes track output / evaluation like the synchronous mode, and prints
/// pipeline statistics at the end. @p truth (may be empty) feeds --eval and the viewer's
/// ground-truth boxes. Returns the process exit code.
int runAsync(const AppConfig& cfg, IFrameSource& source, const FrameTruth& truth,
             IDetector& detector, TrackOutputs& outputs, Recorder* recorder,
             FrameServer* server);

}  // namespace fruitfinder
