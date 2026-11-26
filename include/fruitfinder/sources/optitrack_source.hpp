#pragma once

// OptiTrack camera source (Windows only, needs the OptiTrack Camera SDK).
// Built only with -DFRUIT_WITH_OPTITRACK=ON; see README "OptiTrack cameras".

#include <cstdint>
#include <memory>
#include <string>

#include "fruitfinder/sources/frame_source.hpp"

namespace fruitfinder {

struct OptiTrackOptions {
    int serial = 0;            ///< camera serial number; 0 = first camera found
    int fps = 0;               ///< frame rate; 0 = camera default
    int exposure = -1;         ///< exposure (camera units, see SDK); -1 = keep
    int threshold = -1;        ///< object-mode threshold; -1 = keep (unused in grayscale)
    int ir_intensity = -1;     ///< IR LED ring intensity 0–15; -1 = keep, 0 = off
    bool ir_filter = false;    ///< true = IR-pass filter (NIR only); false = visible light,
                               ///< on cameras with a filter switch (better fruit contrast)
    bool mjpeg = false;        ///< MJPEG grayscale (less bandwidth) instead of raw grayscale
    double frame_timeout_s = 2.0;  ///< read() fails if no frame arrives for this long
};

/// Live 8-bit grayscale frames from one OptiTrack camera via the Camera SDK, with the
/// camera's hardware frame id and timestamp. Motive must not be running (only one program
/// can own the cameras).
///
/// NOTE: written against the Camera SDK's documented API but not yet compiled or tested
/// against a real SDK/camera; expect small adjustments for the installed SDK version.
class OptiTrackSource final : public IFrameSource {
public:
    explicit OptiTrackSource(OptiTrackOptions options);
    ~OptiTrackSource() override;

    bool open() override;
    bool read(Frame& out) override;
    void close() override;

    [[nodiscard]] double nominalFps() const override { return fps_; }
    [[nodiscard]] cv::Size resolution() const override { return size_; }
    [[nodiscard]] PixelFormat format() const override { return PixelFormat::Mono8; }
    [[nodiscard]] bool isLive() const override { return true; }
    [[nodiscard]] std::string describe() const override;
    bool requestFrameRate(double fps) override;

    /// Frames lost between the camera and us, from gaps in the hardware frame id.
    [[nodiscard]] int64_t droppedFrames() const { return dropped_; }

private:
    struct Impl;  // hides the SDK types from everything else
    std::unique_ptr<Impl> impl_;
    OptiTrackOptions opts_;
    cv::Size size_;
    double fps_ = 0.0;
    int64_t dropped_ = 0;
};

/// True when this build includes OptiTrack support.
[[nodiscard]] bool optiTrackAvailable();

}  // namespace fruitfinder
