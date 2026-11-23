#pragma once

#include <fstream>

#include "app_config.hpp"
#include "fruitfinder/detection/detection.hpp"
#include "fruitfinder/io/recording.hpp"
#include "fruitfinder/sources/frame_source.hpp"
#include "fruitfinder/sources/synthetic_source.hpp"

namespace fruitfinder {

/// Run the threaded high-rate pipeline (--async): capture, tracking with per-frame
/// template refinement, and the detector on its own thread. Shows a viewer (unless
/// headless), writes tracks CSV / evaluation like the synchronous mode, and prints
/// pipeline statistics at the end. Returns the process exit code.
int runAsync(const AppConfig& cfg, IFrameSource& source, SyntheticSource* synthetic,
             IDetector& detector, std::ofstream& tracks_out, Recorder* recorder);

}  // namespace fruitfinder
