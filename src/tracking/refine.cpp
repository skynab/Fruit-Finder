#include "fruitfinder/tracking/refine.hpp"

#include <algorithm>
#include <cmath>

#include <opencv2/imgproc.hpp>

namespace fruitfinder {

namespace {

/// 8-bit grayscale copy (or view) of @p roi of @p image, downscaled by @p scale.
cv::Mat grayRoi8(const cv::Mat& image, const cv::Rect& roi, int scale) {
    cv::Mat gray;
    const cv::Mat src = image(roi);
    if (src.channels() == 3) {
        cv::cvtColor(src, gray, cv::COLOR_BGR2GRAY);
    } else if (src.channels() == 4) {
        cv::cvtColor(src, gray, cv::COLOR_BGRA2GRAY);
    } else {
        gray = src;
    }
    if (scale > 1) {
        cv::Mat small;
        cv::resize(gray, small, {std::max(1, roi.width / scale), std::max(1, roi.height / scale)},
                   0, 0, cv::INTER_AREA);
        return small;
    }
    return gray;
}

cv::Rect centeredRect(cv::Point2f c, cv::Size size) {
    return {static_cast<int>(std::lround(c.x - static_cast<float>(size.width) / 2.f)),
            static_cast<int>(std::lround(c.y - static_cast<float>(size.height) / 2.f)), size.width,
            size.height};
}

/// Sub-pixel offset of a peak from three samples (parabola fit), in [-0.5, 0.5].
float subpixel(float left, float mid, float right) {
    const float denom = left - 2.f * mid + right;
    if (std::abs(denom) < 1e-6f) {
        return 0.f;
    }
    return std::clamp(0.5f * (left - right) / denom, -0.5f, 0.5f);
}

}  // namespace

Template makeTemplate(const cv::Mat& image, const cv::Rect2f& box, const RefineConfig& cfg) {
    Template t;
    const cv::Rect frame(0, 0, image.cols, image.rows);
    const cv::Rect roi = cv::Rect(box) & frame;
    if (roi.width < 4 || roi.height < 4 || roi.area() < 0.5 * box.area()) {
        return t;
    }
    t.scale = std::max(1, static_cast<int>(std::ceil(static_cast<double>(std::max(roi.width, roi.height)) /
                                                     std::max(4, cfg.max_template_px))));
    grayRoi8(image, roi, t.scale).copyTo(t.patch8);
    t.patch8.convertTo(t.patch, CV_32F);
    t.full_size = {t.patch8.cols * t.scale, t.patch8.rows * t.scale};
    cv::Scalar mean, stddev;
    cv::meanStdDev(t.patch8, mean, stddev);
    if (stddev[0] < 2.0 || t.patch8.cols < 3 || t.patch8.rows < 3) {
        t.patch.release();  // textureless: correlation would be meaningless
        t.patch8.release();
    }
    return t;
}

TemplateMatch findTemplate(const cv::Mat& image, const Template& templ, cv::Point2f predicted,
                           int radius_px, const RefineConfig& cfg) {
    TemplateMatch m;
    if (!templ.valid() || image.empty()) {
        return m;
    }
    const int r = std::clamp(radius_px, cfg.min_radius_px, cfg.max_radius_px);
    const cv::Size win_size(templ.full_size.width + 2 * r, templ.full_size.height + 2 * r);
    const cv::Rect frame(0, 0, image.cols, image.rows);
    const cv::Rect win = centeredRect(predicted, win_size) & frame;
    if (win.width < templ.full_size.width + templ.scale ||
        win.height < templ.full_size.height + templ.scale) {
        return m;  // not enough room left at the image border
    }
    const cv::Mat search = grayRoi8(image, win, templ.scale);
    if (search.cols < templ.patch8.cols || search.rows < templ.patch8.rows) {
        return m;
    }
    cv::Mat result;
    cv::matchTemplate(search, templ.patch8, result, cv::TM_CCOEFF_NORMED);
    double max_val = 0.0;
    cv::Point loc;
    cv::minMaxLoc(result, nullptr, &max_val, nullptr, &loc);
    if (!std::isfinite(max_val)) {
        return m;
    }
    float dx = 0.f;
    float dy = 0.f;
    if (loc.x > 0 && loc.x < result.cols - 1) {
        dx = subpixel(result.at<float>(loc.y, loc.x - 1), result.at<float>(loc.y, loc.x),
                      result.at<float>(loc.y, loc.x + 1));
    }
    if (loc.y > 0 && loc.y < result.rows - 1) {
        dy = subpixel(result.at<float>(loc.y - 1, loc.x), result.at<float>(loc.y, loc.x),
                      result.at<float>(loc.y + 1, loc.x));
    }
    // Map back to full resolution (the window may not divide exactly by the scale).
    const float sx = static_cast<float>(win.width) / static_cast<float>(search.cols);
    const float sy = static_cast<float>(win.height) / static_cast<float>(search.rows);
    m.center = {static_cast<float>(win.x) +
                    (static_cast<float>(loc.x) + dx + static_cast<float>(templ.patch8.cols) / 2.f) * sx,
                static_cast<float>(win.y) +
                    (static_cast<float>(loc.y) + dy + static_cast<float>(templ.patch8.rows) / 2.f) * sy};
    m.score = static_cast<float>(max_val);
    m.found = m.score >= cfg.min_score;
    return m;
}

void blendTemplate(Template& templ, const cv::Mat& image, cv::Point2f center, float rate) {
    if (!templ.valid() || rate <= 0.f) {
        return;
    }
    const cv::Rect frame(0, 0, image.cols, image.rows);
    const cv::Rect roi = centeredRect(center, templ.full_size);
    if ((roi & frame) != roi) {
        return;  // partly off-image: keep the old appearance
    }
    cv::Mat fresh = grayRoi8(image, roi, templ.scale);
    if (fresh.size() != templ.patch.size()) {
        cv::resize(fresh, fresh, templ.patch.size(), 0, 0, cv::INTER_AREA);
    }
    cv::Mat fresh_f;
    fresh.convertTo(fresh_f, CV_32F);
    cv::addWeighted(templ.patch, 1.0 - rate, fresh_f, rate, 0.0, templ.patch);
    templ.patch.convertTo(templ.patch8, CV_8U);
}

}  // namespace fruitfinder
