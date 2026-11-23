#include "fruitfinder/core/frame.hpp"

#include <stdexcept>

#include <opencv2/imgproc.hpp>

namespace fruitfinder {

const char* toString(PixelFormat f) {
    switch (f) {
        case PixelFormat::Mono8:
            return "Mono8";
        case PixelFormat::BGR8:
            return "BGR8";
    }
    return "?";
}

std::optional<PixelFormat> parsePixelFormat(std::string_view s) {
    if (s == "Mono8" || s == "mono8" || s == "mono" || s == "gray") {
        return PixelFormat::Mono8;
    }
    if (s == "BGR8" || s == "bgr8" || s == "bgr" || s == "color") {
        return PixelFormat::BGR8;
    }
    return std::nullopt;
}

int channels(PixelFormat f) { return f == PixelFormat::Mono8 ? 1 : 3; }

int matType(PixelFormat f) { return f == PixelFormat::Mono8 ? CV_8UC1 : CV_8UC3; }

void convertImage(const cv::Mat& in, PixelFormat target, cv::Mat& out) {
    if (in.depth() != CV_8U) {
        throw std::invalid_argument("convertImage: only 8-bit images are supported");
    }
    const int ch = in.channels();
    if (target == PixelFormat::Mono8) {
        if (ch == 1) {
            out = in;
        } else if (ch == 3) {
            cv::cvtColor(in, out, cv::COLOR_BGR2GRAY);
        } else if (ch == 4) {
            cv::cvtColor(in, out, cv::COLOR_BGRA2GRAY);
        } else {
            throw std::invalid_argument("convertImage: unsupported channel count");
        }
    } else {
        if (ch == 3) {
            out = in;
        } else if (ch == 1) {
            cv::cvtColor(in, out, cv::COLOR_GRAY2BGR);
        } else if (ch == 4) {
            cv::cvtColor(in, out, cv::COLOR_BGRA2BGR);
        } else {
            throw std::invalid_argument("convertImage: unsupported channel count");
        }
    }
}

}  // namespace fruitfinder
