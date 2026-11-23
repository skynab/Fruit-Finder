#pragma once

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>

#include <opencv2/core.hpp>

#include "fruitfinder/core/frame.hpp"

namespace fruitfinder {

/// On-disk recording layout (format version 1):
///
///   <dir>/recording.yaml   metadata: size, pixel format, nominal fps, source, frame count
///   <dir>/frames.csv       index,frame_id,camera,t_ns,file   (one row per frame)
///   <dir>/frames/00000000.png …   lossless 8-bit PNG (Mono8 or BGR8)
///
/// Timestamps are the original capture timestamps, so replay reproduces the exact
/// timing (including dropped frames) on any OS.
inline constexpr int kRecordingFormatVersion = 1;

struct RecordingInfo {
    cv::Size size;
    PixelFormat format = PixelFormat::BGR8;
    double nominal_fps = 0.0;
    std::string source;  ///< description of where the frames came from
};

/// Writes frames to a recording directory. Synchronous for now (Phase 5 moves the
/// writing to a background thread).
class Recorder {
public:
    Recorder() = default;
    ~Recorder() { close(); }
    Recorder(const Recorder&) = delete;
    Recorder& operator=(const Recorder&) = delete;

    /// Create @p dir (and parents). Fails if it already contains a recording.
    bool open(const std::filesystem::path& dir, const RecordingInfo& info);
    bool write(const Frame& frame);
    /// Finalise metadata. Safe to call more than once.
    void close();

    [[nodiscard]] bool isOpen() const { return csv_.is_open(); }
    [[nodiscard]] int64_t framesWritten() const { return count_; }
    [[nodiscard]] const std::filesystem::path& dir() const { return dir_; }

    /// PNG compression 0–9 (default 1: fast, still lossless).
    void setPngCompression(int level) { png_level_ = level; }

private:
    bool writeMetadata() const;

    std::filesystem::path dir_;
    RecordingInfo info_;
    std::ofstream csv_;
    int64_t count_ = 0;
    int png_level_ = 1;
};

/// A new, timestamped folder name under @p base, e.g. base/rec_20261122_183210.
[[nodiscard]] std::filesystem::path timestampedRecordingDir(const std::filesystem::path& base);

}  // namespace fruitfinder
