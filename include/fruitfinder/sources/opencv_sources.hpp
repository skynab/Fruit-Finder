#pragma once

#include <filesystem>
#include <string>
#include <vector>

#include <opencv2/videoio.hpp>

#include "fruitfinder/sources/frame_source.hpp"

namespace fruitfinder {

struct CameraOptions {
    int index = 0;
    int api = cv::CAP_ANY;  ///< cv::CAP_MSMF, cv::CAP_V4L2, cv::CAP_AVFOUNDATION, ...
    int width = 0;          ///< 0 = camera default
    int height = 0;
    double fps = 0.0;       ///< 0 = camera default
};

/// A live camera opened through OpenCV (webcam, USB camera). Timestamps come from the
/// steady clock right after the frame is grabbed.
class CameraSource final : public IFrameSource {
public:
    explicit CameraSource(CameraOptions opts) : opts_(opts) {}

    bool open() override;
    bool read(Frame& out) override;
    void close() override { cap_.release(); }

    [[nodiscard]] double nominalFps() const override { return fps_; }
    [[nodiscard]] cv::Size resolution() const override { return size_; }
    [[nodiscard]] PixelFormat format() const override { return PixelFormat::BGR8; }
    [[nodiscard]] bool isLive() const override { return true; }
    [[nodiscard]] std::string describe() const override;
    bool requestFrameRate(double fps) override;

private:
    CameraOptions opts_;
    cv::VideoCapture cap_;
    cv::Size size_;
    double fps_ = 0.0;
    uint64_t next_id_ = 0;
};

/// A video file read through OpenCV. Timestamps are frame_index / fps, so playback is
/// deterministic.
class VideoFileSource final : public IFrameSource {
public:
    explicit VideoFileSource(std::filesystem::path path) : path_(std::move(path)) {}

    bool open() override;
    bool read(Frame& out) override;
    void close() override { cap_.release(); }

    [[nodiscard]] double nominalFps() const override { return fps_; }
    [[nodiscard]] cv::Size resolution() const override { return size_; }
    [[nodiscard]] PixelFormat format() const override { return PixelFormat::BGR8; }
    [[nodiscard]] bool isLive() const override { return false; }
    [[nodiscard]] std::string describe() const override;

    [[nodiscard]] int64_t frameCount() const override { return count_; }
    [[nodiscard]] int64_t position() const override { return index_; }
    [[nodiscard]] bool seekable() const override { return true; }
    bool seek(int64_t index) override;

private:
    std::filesystem::path path_;
    cv::VideoCapture cap_;
    cv::Size size_;
    double fps_ = 0.0;
    int64_t count_ = -1;
    int64_t index_ = 0;
};

/// A folder of still images (png, jpg, bmp, tif, pgm, ppm), played in natural filename
/// order (frame2 before frame10) at a fixed frame rate.
class ImageSequenceSource final : public IFrameSource {
public:
    ImageSequenceSource(std::filesystem::path dir, double fps) : dir_(std::move(dir)), fps_(fps) {}

    bool open() override;
    bool read(Frame& out) override;
    void close() override {}

    [[nodiscard]] double nominalFps() const override { return fps_; }
    [[nodiscard]] cv::Size resolution() const override { return size_; }
    [[nodiscard]] PixelFormat format() const override { return format_; }
    [[nodiscard]] bool isLive() const override { return false; }
    [[nodiscard]] std::string describe() const override;

    [[nodiscard]] int64_t frameCount() const override {
        return static_cast<int64_t>(files_.size());
    }
    [[nodiscard]] int64_t position() const override { return index_; }
    [[nodiscard]] bool seekable() const override { return true; }
    bool seek(int64_t index) override;

    [[nodiscard]] const std::vector<std::filesystem::path>& files() const { return files_; }

private:
    std::filesystem::path dir_;
    double fps_;
    std::vector<std::filesystem::path> files_;
    cv::Size size_;
    PixelFormat format_ = PixelFormat::BGR8;
    int64_t index_ = 0;
};

/// "frame2" < "frame10": compares runs of digits by numeric value.
[[nodiscard]] bool naturalLess(const std::string& a, const std::string& b);

}  // namespace fruitfinder
