#pragma once

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <thread>

#include <opencv2/core.hpp>

#include "fruitfinder/core/frame.hpp"
#include "fruitfinder/core/spsc_ring.hpp"

namespace fruitfinder {

/// On-disk recording layout (format version 1):
///
///   <dir>/recording.yaml   metadata: size, pixel format, nominal fps, source, image format,
///                          frame count
///   <dir>/frames.csv       index,frame_id,camera,t_ns,file   (one row per frame)
///
/// and, depending on the image format:
///
///   raw:  <dir>/frames.bin   all frames back to back, fixed size (width x height x
///                            channels bytes, 8-bit, row-major, no padding); frame i starts
///                            at byte i x frame size. Fast enough for high-speed cameras.
///   png:  <dir>/frames/00000000.png …   lossless PNG per frame. Easy to inspect, but slow.
///
/// Timestamps are the original capture timestamps, so replay reproduces the exact timing
/// (including dropped frames) on any OS.
inline constexpr int kRecordingFormatVersion = 1;

enum class RecordingFormat { Raw, Png };

[[nodiscard]] const char* toString(RecordingFormat f);
[[nodiscard]] std::optional<RecordingFormat> parseRecordingFormat(const std::string& s);

struct RecordingInfo {
    cv::Size size;
    PixelFormat format = PixelFormat::BGR8;
    double nominal_fps = 0.0;
    std::string source;  ///< description of where the frames came from
    RecordingFormat image_format = RecordingFormat::Raw;
};

/// Writes frames to a recording directory on a background thread.
///
/// write() only copies the pixels into a recycled buffer and queues them, so it is cheap
/// enough for the capture/tracking thread. If the disk cannot keep up and the queue fills,
/// frames are dropped (and counted) instead of stalling the caller. Call write() from one
/// thread only.
class Recorder {
public:
    Recorder() = default;
    ~Recorder() { close(); }
    Recorder(const Recorder&) = delete;
    Recorder& operator=(const Recorder&) = delete;

    /// Create @p dir (and parents). Fails if it already contains a recording.
    /// @param queue_frames  frames that may wait for the disk before new ones are dropped.
    bool open(const std::filesystem::path& dir, const RecordingInfo& info,
              size_t queue_frames = 256);

    /// Queue a frame. Returns false if not open, the frame is empty or of a different
    /// size/format than the first one (raw), or the queue is full (frame dropped).
    bool write(const Frame& frame);

    /// Write everything still queued, finalise metadata. Safe to call more than once.
    void close();

    [[nodiscard]] bool isOpen() const { return open_; }
    /// Frames accepted by write() (all of them are on disk after close()).
    [[nodiscard]] int64_t framesWritten() const { return accepted_; }
    /// Frames rejected because the writer fell behind.
    [[nodiscard]] int64_t framesDropped() const { return dropped_; }
    [[nodiscard]] const std::filesystem::path& dir() const { return dir_; }
    [[nodiscard]] RecordingFormat imageFormat() const { return info_.image_format; }

    /// PNG compression 0–9 (default 1: fast, still lossless).
    void setPngCompression(int level) { png_level_ = level; }

private:
    void writerLoop();
    bool writeMetadata(int64_t frames) const;

    std::filesystem::path dir_;
    RecordingInfo info_;
    bool open_ = false;
    int png_level_ = 1;
    int64_t accepted_ = 0;
    int64_t dropped_ = 0;
    std::atomic<int64_t> written_{0};
    std::atomic<bool> write_error_{false};

    std::unique_ptr<SpscRing<Frame>> queue_;    // caller -> writer
    std::unique_ptr<SpscRing<cv::Mat>> spare_;  // writer -> caller (recycled buffers)
    std::thread writer_;
};

/// A new, timestamped folder name under @p base, e.g. base/rec_20261122_183210.
[[nodiscard]] std::filesystem::path timestampedRecordingDir(const std::filesystem::path& base);

}  // namespace fruitfinder
