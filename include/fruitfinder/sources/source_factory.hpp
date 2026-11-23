#pragma once

#include <filesystem>
#include <optional>
#include <string>
#include <string_view>

#include "fruitfinder/sources/frame_source.hpp"
#include "fruitfinder/sources/opencv_sources.hpp"
#include "fruitfinder/sources/optitrack_source.hpp"

namespace fruitfinder {

/// Parsed form of a `--source` argument.
///
///   webcam[:N]            live camera N (default 0)
///   video:PATH            video file
///   images:DIR            folder of images
///   replay:DIR            recording made by Recorder
///   synthetic[:SCENE]     synthetic scene (built-in default, or a YAML scene file)
///   optitrack[:SERIAL]    OptiTrack camera (Windows builds with the Camera SDK)
///
/// A bare value is guessed: digits = webcam, a folder with recording.yaml = replay,
/// another folder = images, a .yaml/.yml/.json file = synthetic scene, any other file =
/// video.
struct SourceSpec {
    enum class Kind { Webcam, Video, Images, Replay, Synthetic, OptiTrack };
    Kind kind = Kind::Webcam;
    std::string arg;  ///< camera index, path, or empty
};

[[nodiscard]] std::optional<SourceSpec> parseSourceSpec(std::string_view text);
[[nodiscard]] const char* toString(SourceSpec::Kind kind);

struct SourceOptions {
    CameraOptions camera;                          ///< index is taken from the spec
    double images_fps = 30.0;                      ///< frame rate for image folders
    std::filesystem::path ground_truth_csv;        ///< synthetic only
    OptiTrackOptions optitrack;                    ///< serial is taken from the spec
};

/// Create (but do not open) a source. Returns nullptr and logs on error.
[[nodiscard]] FrameSourcePtr makeSource(const SourceSpec& spec, const SourceOptions& opts);

/// Map a backend name (any, msmf, dshow, v4l2, avfoundation) to cv::CAP_*.
[[nodiscard]] std::optional<int> parseCaptureBackend(std::string_view name);

}  // namespace fruitfinder
