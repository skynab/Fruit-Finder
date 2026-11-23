#pragma once

#include <cstdint>
#include <optional>
#include <string_view>

#include <opencv2/core.hpp>

namespace fruitfinder {

/// Pixel layout of a frame. OptiTrack cameras deliver Mono8; webcams deliver BGR8.
enum class PixelFormat : uint8_t { Mono8, BGR8 };

[[nodiscard]] const char* toString(PixelFormat f);
[[nodiscard]] std::optional<PixelFormat> parsePixelFormat(std::string_view s);
[[nodiscard]] int channels(PixelFormat f);
/// OpenCV Mat type (CV_8UC1 / CV_8UC3) for a pixel format.
[[nodiscard]] int matType(PixelFormat f);

/// One image from one camera, with its capture time.
struct Frame {
    uint64_t id = 0;       ///< Monotonically increasing per camera (gaps = dropped frames).
    int64_t t_ns = 0;      ///< Capture timestamp, nanoseconds (hardware time when available).
    int camera = 0;        ///< Camera index.
    PixelFormat format = PixelFormat::BGR8;
    cv::Mat image;         ///< Pixel data; type matches `format`.
};

/// Convert @p in to @p target format, writing into @p out (may alias the input Mat data
/// only when no conversion is needed). BGRA/other channel counts are normalised too.
void convertImage(const cv::Mat& in, PixelFormat target, cv::Mat& out);

}  // namespace fruitfinder
