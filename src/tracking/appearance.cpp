#include "fruitfinder/tracking/appearance.hpp"

#include <algorithm>
#include <cmath>

namespace fruitfinder {

namespace {

constexpr float kGreySat = 0.2f;    // below: hue is meaningless (grey, white, black)
constexpr float kHighSat = 0.55f;   // medium / high saturation split
constexpr float kDarkVal = 0.12f;   // below: too dark for a reliable hue

void normalise(float* h, int n, float total) {
    float sum = 0.f;
    for (int i = 0; i < n; ++i) {
        sum += h[i];
    }
    if (sum > 0.f) {
        const float k = total / sum;
        for (int i = 0; i < n; ++i) {
            h[i] *= k;
        }
    }
}

}  // namespace

Signature computeSignature(const cv::Mat& image, const cv::Rect2f& box,
                           const AppearanceConfig& cfg) {
    Signature s;
    if (image.empty() || (image.type() != CV_8UC1 && image.type() != CV_8UC3)) {
        return s;
    }
    const float f = std::clamp(cfg.inner_frac, 0.1f, 1.f);
    const cv::Point2f c(box.x + box.width / 2.f, box.y + box.height / 2.f);
    const float hw = box.width * f / 2.f;
    const float hh = box.height * f / 2.f;
    const float x0 = std::max(0.f, c.x - hw);
    const float y0 = std::max(0.f, c.y - hh);
    const float x1 = std::min(static_cast<float>(image.cols), c.x + hw);
    const float y1 = std::min(static_cast<float>(image.rows), c.y + hh);
    if (x1 - x0 < 2.f || y1 - y0 < 2.f || (x1 - x0) * (y1 - y0) < 0.25f * (4.f * hw * hh)) {
        return s;  // tiny, or mostly off-image
    }
    const int max_n = std::max(2, cfg.max_samples);
    const int nx = std::min(max_n, static_cast<int>(x1 - x0));
    const int ny = std::min(max_n, static_cast<int>(y1 - y0));
    const float sx = (x1 - x0) / static_cast<float>(nx);
    const float sy = (y1 - y0) / static_cast<float>(ny);
    const bool colour = image.channels() == 3;
    constexpr int kHueStart = 1;
    constexpr int kValStart = 1 + 2 * Signature::kHueBins;

    for (int iy = 0; iy < ny; ++iy) {
        const int y = std::min(image.rows - 1, static_cast<int>(y0 + (static_cast<float>(iy) + 0.5f) * sy));
        const uchar* row = image.ptr<uchar>(y);
        for (int ix = 0; ix < nx; ++ix) {
            const int x = std::min(image.cols - 1, static_cast<int>(x0 + (static_cast<float>(ix) + 0.5f) * sx));
            float v = 0.f;
            if (colour) {
                const float b = row[3 * x] / 255.f;
                const float g = row[3 * x + 1] / 255.f;
                const float r = row[3 * x + 2] / 255.f;
                const float mx = std::max({r, g, b});
                const float mn = std::min({r, g, b});
                v = mx;
                const float sat = mx > 0.f ? (mx - mn) / mx : 0.f;
                if (sat < kGreySat || mx < kDarkVal) {
                    s.h[0] += 1.f;
                } else {
                    // Hue in [0, 6), then soft-binned between the two nearest (circular) bins.
                    const float d = mx - mn;
                    float hue = 0.f;
                    if (mx == r) {
                        hue = (g - b) / d;
                    } else if (mx == g) {
                        hue = 2.f + (b - r) / d;
                    } else {
                        hue = 4.f + (r - g) / d;
                    }
                    if (hue < 0.f) {
                        hue += 6.f;
                    }
                    const float pos = hue / 6.f * Signature::kHueBins - 0.5f;
                    const float fl = std::floor(pos);
                    const float w1 = pos - fl;
                    const int b0 = (static_cast<int>(fl) + Signature::kHueBins) % Signature::kHueBins;
                    const int b1 = (b0 + 1) % Signature::kHueBins;
                    const int base = kHueStart + (sat >= kHighSat ? Signature::kHueBins : 0);
                    s.h[static_cast<size_t>(base + b0)] += 1.f - w1;
                    s.h[static_cast<size_t>(base + b1)] += w1;
                }
            } else {
                v = row[x] / 255.f;
            }
            const int vb = std::min(Signature::kValBins - 1,
                                    static_cast<int>(v * Signature::kValBins));
            s.h[static_cast<size_t>(kValStart + vb)] += 1.f;
        }
    }
    // Colour: hue/saturation and brightness count half each. Grey: brightness only.
    normalise(s.h.data(), kValStart, colour ? 0.5f : 0.f);
    normalise(s.h.data() + kValStart, Signature::kValBins, colour ? 0.5f : 1.f);
    s.valid = true;
    s.colour = colour;
    return s;
}

float signatureDistance(const Signature& a, const Signature& b) {
    if (!a.valid || !b.valid || a.colour != b.colour) {
        return -1.f;
    }
    float bc = 0.f;  // Bhattacharyya coefficient
    for (size_t i = 0; i < a.h.size(); ++i) {
        bc += std::sqrt(a.h[i] * b.h[i]);
    }
    return std::sqrt(std::max(0.f, 1.f - std::min(1.f, bc)));
}

void blendSignature(Signature& into, const Signature& s, float rate) {
    if (!s.valid) {
        return;
    }
    if (!into.valid || into.colour != s.colour) {
        into = s;
        return;
    }
    const float r = std::clamp(rate, 0.f, 1.f);
    for (size_t i = 0; i < into.h.size(); ++i) {
        into.h[i] = (1.f - r) * into.h[i] + r * s.h[i];
    }
}

}  // namespace fruitfinder
