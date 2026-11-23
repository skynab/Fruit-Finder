#pragma once

#include <vector>

#include "fruitfinder/sources/frame_source.hpp"

namespace fruitfinder {

/// Reads up to N frames from another source into memory when opened, then serves them
/// with their original timestamps. Gives a clean high-rate input for benchmarks: reading
/// is just a pointer copy, so the pipeline, not the renderer or disk, is what's measured.
///
/// Frames share their pixel buffers; consumers must not modify the images.
class PreloadedSource final : public IFrameSource {
public:
    PreloadedSource(FrameSourcePtr inner, int64_t max_frames)
        : inner_(std::move(inner)), max_frames_(max_frames) {}

    bool open() override;
    bool read(Frame& out) override;
    void close() override {}

    [[nodiscard]] double nominalFps() const override { return fps_; }
    [[nodiscard]] cv::Size resolution() const override { return size_; }
    [[nodiscard]] PixelFormat format() const override { return format_; }
    [[nodiscard]] bool isLive() const override { return false; }
    [[nodiscard]] std::string describe() const override;

    [[nodiscard]] int64_t frameCount() const override {
        return static_cast<int64_t>(frames_.size());
    }
    [[nodiscard]] int64_t position() const override { return index_; }
    [[nodiscard]] bool seekable() const override { return true; }
    bool seek(int64_t index) override;

    /// The wrapped source (still owned by this object).
    [[nodiscard]] IFrameSource& inner() { return *inner_; }

private:
    FrameSourcePtr inner_;
    int64_t max_frames_;
    std::vector<Frame> frames_;
    double fps_ = 0.0;
    cv::Size size_;
    PixelFormat format_ = PixelFormat::BGR8;
    std::string inner_desc_;
    int64_t index_ = 0;
};

}  // namespace fruitfinder
