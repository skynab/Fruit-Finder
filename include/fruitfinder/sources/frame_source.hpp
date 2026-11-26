#pragma once

#include <cstdint>
#include <memory>
#include <string>

#include <opencv2/core.hpp>

#include "fruitfinder/core/frame.hpp"

namespace fruitfinder {

/// Anything that produces frames: webcam, video file, image folder, recording,
/// synthetic scene, and later OptiTrack cameras. Detection and tracking only ever see
/// this interface.
class IFrameSource {
public:
    virtual ~IFrameSource() = default;

    /// Prepare the source. Returns false (and logs why) on failure.
    virtual bool open() = 0;

    /// Get the next frame. Blocks for live sources. Returns false at end of stream or on
    /// error.
    virtual bool read(Frame& out) = 0;

    virtual void close() = 0;

    /// Frames per second the source is expected to deliver (0 if unknown).
    [[nodiscard]] virtual double nominalFps() const = 0;
    [[nodiscard]] virtual cv::Size resolution() const = 0;
    [[nodiscard]] virtual PixelFormat format() const = 0;

    /// Live sources (cameras) set their own pace; file-like sources can be played back
    /// in real time or as fast as possible.
    [[nodiscard]] virtual bool isLive() const = 0;

    /// Short human-readable description, e.g. "webcam 0 (MSMF)".
    [[nodiscard]] virtual std::string describe() const = 0;

    /// Live sources: ask the device to deliver @p fps frames per second from now on. Call
    /// it from the thread that calls read(). Returns false if the source cannot change its
    /// rate; a true return means only that the device accepted the request, so check
    /// nominalFps() or measure what actually arrives.
    virtual bool requestFrameRate(double /*fps*/) { return false; }

    // ---- Optional random access (file-like sources) ------------------------------

    /// Total number of frames, or -1 if unknown / unbounded.
    [[nodiscard]] virtual int64_t frameCount() const { return -1; }

    /// Index of the frame the next read() returns.
    [[nodiscard]] virtual int64_t position() const { return -1; }

    [[nodiscard]] virtual bool seekable() const { return false; }

    /// Move so the next read() returns frame @p index. Returns false if unsupported.
    virtual bool seek(int64_t /*index*/) { return false; }
};

using FrameSourcePtr = std::unique_ptr<IFrameSource>;

}  // namespace fruitfinder
