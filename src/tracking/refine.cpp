#include "fruitfinder/tracking/refine.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>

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

namespace {

/// Above this many multiply-adds, cv::matchTemplate's DFT path beats the direct loop.
constexpr double kDirectMaxOps = 1.5e6;

int dotRow(const uint8_t* a, const uint8_t* b, int n) {
    int s = 0;
    for (int i = 0; i < n; ++i) {
        s += static_cast<int>(a[i]) * static_cast<int>(b[i]);
    }
    return s;
}

void matchNcc(const cv::Mat& image, const cv::Mat& templ, cv::Mat& result) {
    const double ops = static_cast<double>(image.cols - templ.cols + 1) *
                       static_cast<double>(image.rows - templ.rows + 1) *
                       static_cast<double>(templ.total());
    if (ops <= kDirectMaxOps) {
        matchNccDirect(image, templ, result);
    } else {
        cv::matchTemplate(image, templ, result, cv::TM_CCOEFF_NORMED);
    }
}

struct Peak {
    cv::Point2f pos;      ///< in search-result coordinates, with sub-pixel offset
    float score = -2.f;
};

/// Best value of @p result (placed at @p offset in the full result), refined to sub-pixel.
Peak peakOf(const cv::Mat& result, cv::Point offset) {
    Peak p;
    double max_val = 0.0;
    cv::Point loc;
    cv::minMaxLoc(result, nullptr, &max_val, nullptr, &loc);
    if (!std::isfinite(max_val)) {
        return p;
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
    p.pos = {static_cast<float>(offset.x + loc.x) + dx, static_cast<float>(offset.y + loc.y) + dy};
    p.score = static_cast<float>(max_val);
    return p;
}

/// Coarse-to-fine search of @p t8 in @p search: match both at 1/f resolution, then refine
/// the best few coarse peaks at full resolution in small windows.
Peak coarseToFine(const cv::Mat& search, const cv::Mat& t8, int f, const RefineConfig& cfg) {
    const int rx = search.cols - t8.cols;  // largest offset in the full-resolution result
    const int ry = search.rows - t8.rows;
    // Integer factors keep INTER_AREA on its fast path and the coordinates exact.
    const cv::Mat s_crop = search(cv::Rect(0, 0, search.cols - search.cols % f, search.rows - search.rows % f));
    const cv::Mat t_crop = t8(cv::Rect(0, 0, t8.cols - t8.cols % f, t8.rows - t8.rows % f));
    cv::Mat s_small, t_small, coarse;
    cv::resize(s_crop, s_small, {s_crop.cols / f, s_crop.rows / f}, 0, 0, cv::INTER_AREA);
    cv::resize(t_crop, t_small, {t_crop.cols / f, t_crop.rows / f}, 0, 0, cv::INTER_AREA);
    matchNcc(s_small, t_small, coarse);
    if (coarse.empty()) {
        return {};
    }
    const int suppress = std::max(1, std::min(t_small.cols, t_small.rows) / 2);
    const int margin = f + 1;  // covers the coarse quantisation and the template crop
    Peak best;
    double first = 0.0;
    cv::Mat fine;
    for (int k = 0; k < std::max(1, cfg.coarse_candidates); ++k) {
        double v = 0.0;
        cv::Point loc;
        cv::minMaxLoc(coarse, nullptr, &v, nullptr, &loc);
        if (!std::isfinite(v) || v < -1.0) {
            break;
        }
        if (k == 0) {
            first = v;
        } else if (v < first - 0.3) {
            break;  // clearly worse than the best coarse peak: not worth refining
        }
        const int x0 = std::clamp(loc.x * f - margin, 0, rx);
        const int x1 = std::clamp(loc.x * f + margin, 0, rx);
        const int y0 = std::clamp(loc.y * f - margin, 0, ry);
        const int y1 = std::clamp(loc.y * f + margin, 0, ry);
        matchNcc(search(cv::Rect(x0, y0, x1 - x0 + t8.cols, y1 - y0 + t8.rows)), t8, fine);
        const Peak p = peakOf(fine, {x0, y0});
        if (p.score > best.score) {
            best = p;
        }
        const cv::Rect around(loc.x - suppress, loc.y - suppress, 2 * suppress + 1, 2 * suppress + 1);
        coarse(around & cv::Rect(0, 0, coarse.cols, coarse.rows)).setTo(-2.f);
    }
    return best;
}

}  // namespace

void matchNccDirect(const cv::Mat& image, const cv::Mat& templ, cv::Mat& result) {
    CV_Assert(image.type() == CV_8UC1 && templ.type() == CV_8UC1);
    const int tw = templ.cols;
    const int th = templ.rows;
    const int rw = image.cols - tw + 1;
    const int rh = image.rows - th + 1;
    if (tw <= 0 || th <= 0 || rw <= 0 || rh <= 0) {
        result.release();
        return;
    }
    result.create(rh, rw, CV_32F);
    const double n = static_cast<double>(tw) * th;
    int64_t st = 0, st2 = 0;
    for (int r = 0; r < th; ++r) {
        const uint8_t* p = templ.ptr<uint8_t>(r);
        for (int c = 0; c < tw; ++c) {
            st += p[c];
            st2 += static_cast<int64_t>(p[c]) * p[c];
        }
    }
    const double var_t = n * static_cast<double>(st2) - static_cast<double>(st) * static_cast<double>(st);
    if (var_t <= 0.0) {
        result.setTo(0.f);
        return;
    }
    cv::Mat sum, sqsum;
    cv::integral(image, sum, sqsum, CV_32S, CV_64F);
    // Windows with a standard deviation below half a grey level count as flat.
    const double flat = 0.25 * n * n;
    for (int y = 0; y < rh; ++y) {
        const int* s0 = sum.ptr<int>(y);
        const int* s1 = sum.ptr<int>(y + th);
        const double* q0 = sqsum.ptr<double>(y);
        const double* q1 = sqsum.ptr<double>(y + th);
        float* out = result.ptr<float>(y);
        for (int x = 0; x < rw; ++x) {
            const double si = static_cast<double>(s1[x + tw] - s1[x] - s0[x + tw] + s0[x]);
            const double si2 = q1[x + tw] - q1[x] - q0[x + tw] + q0[x];
            const double var_i = n * si2 - si * si;
            if (var_i <= flat) {
                out[x] = 0.f;
                continue;
            }
            int sit = 0;  // <= 40*40*255*255, fits in int
            for (int r = 0; r < th; ++r) {
                sit += dotRow(image.ptr<uint8_t>(y + r) + x, templ.ptr<uint8_t>(r), tw);
            }
            const double num = n * static_cast<double>(sit) - si * static_cast<double>(st);
            out[x] = static_cast<float>(num / std::sqrt(var_i * var_t));
        }
    }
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
    cv::Rect win = centeredRect(predicted, win_size) & frame;
    // A whole number of template pixels: exact coordinates, fast integer-factor downscale.
    win.width -= win.width % templ.scale;
    win.height -= win.height % templ.scale;
    if (win.width < templ.full_size.width + templ.scale ||
        win.height < templ.full_size.height + templ.scale) {
        return m;  // not enough room left at the image border
    }
    const cv::Mat search = grayRoi8(image, win, templ.scale);
    const cv::Mat& t8 = templ.patch8;
    if (search.cols < t8.cols || search.rows < t8.rows) {
        return m;
    }

    // Coarse level: 1/4 for wide searches, 1/2 for medium ones, while the shrunken template
    // keeps enough detail (>= 5 px on its short side).
    int f = 1;
    const int radius_t = std::max(search.cols - t8.cols, search.rows - t8.rows) / 2;
    if (cfg.coarse_to_fine && radius_t >= cfg.coarse_min_radius) {
        f = radius_t >= 3 * cfg.coarse_min_radius ? 4 : 2;
        while (f > 1 && std::min(t8.cols, t8.rows) / f < 5) {
            f /= 2;
        }
    }
    Peak best;
    if (f > 1) {
        best = coarseToFine(search, t8, f, cfg);
    } else {
        cv::Mat result;
        matchNcc(search, t8, result);
        best = peakOf(result, {0, 0});
    }
    if (best.score < -1.f) {
        return m;
    }
    const auto s = static_cast<float>(templ.scale);
    m.center = {static_cast<float>(win.x) + (best.pos.x + static_cast<float>(t8.cols) / 2.f) * s,
                static_cast<float>(win.y) + (best.pos.y + static_cast<float>(t8.rows) / 2.f) * s};
    m.score = best.score;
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
