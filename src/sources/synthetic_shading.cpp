#include "synthetic_shading.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <string>

#include <opencv2/imgproc.hpp>

namespace fruitfinder::detail {

namespace {

constexpr float kPi = std::numbers::pi_v<float>;

// Light from the upper left, towards the viewer (x right, y down, z out of the screen).
struct Vec3 {
    float x, y, z;
};
const Vec3 kLight = [] {
    Vec3 l{-0.45f, -0.60f, 0.66f};
    const float n = std::sqrt(l.x * l.x + l.y * l.y + l.z * l.z);
    return Vec3{l.x / n, l.y / n, l.z / n};
}();
const Vec3 kHalf = [] {  // Blinn half vector between light and viewer (0, 0, 1)
    Vec3 h{kLight.x, kLight.y, kLight.z + 1.f};
    const float n = std::sqrt(h.x * h.x + h.y * h.y + h.z * h.z);
    return Vec3{h.x / n, h.y / n, h.z / n};
}();

float hash2(int x, int y, uint32_t seed) {
    uint32_t h = seed ^ (static_cast<uint32_t>(x) * 374761393u) ^
                 (static_cast<uint32_t>(y) * 668265263u);
    h = (h ^ (h >> 13)) * 1274126177u;
    h ^= h >> 16;
    return static_cast<float>(h & 0xFFFFFFu) / static_cast<float>(0xFFFFFFu);
}

float smooth(float t) { return t * t * (3.f - 2.f * t); }

/// Smooth value noise in [0, 1].
float valueNoise(float x, float y, uint32_t seed) {
    const float fx0 = std::floor(x);
    const float fy0 = std::floor(y);
    const int xi = static_cast<int>(fx0);
    const int yi = static_cast<int>(fy0);
    const float u = smooth(x - fx0);
    const float v = smooth(y - fy0);
    const float a = hash2(xi, yi, seed);
    const float b = hash2(xi + 1, yi, seed);
    const float c = hash2(xi, yi + 1, seed);
    const float d = hash2(xi + 1, yi + 1, seed);
    return (a + (b - a) * u) + ((c + (d - c) * u) - (a + (b - a) * u)) * v;
}

float smoothstep(float e0, float e1, float x) {
    const float t = std::clamp((x - e0) / (e1 - e0), 0.f, 1.f);
    return smooth(t);
}

struct Surface {
    float mul = 1.f;            // brightness multiplier
    cv::Vec3f tint{0, 0, 0};    // colour blended in by `amount`
    float amount = 0.f;
};

/// Pattern in the object's own normalised coordinates (nx, ny in [-1, 1], nz >= 0).
Surface surfacePattern(SynthTexture tex, float nx, float ny, float nz, uint32_t seed) {
    Surface s;
    const float coarse = valueNoise(nx * 2.5f + 7.f, ny * 2.5f - 3.f, seed) * 2.f - 1.f;
    switch (tex) {
        case SynthTexture::Auto:
        case SynthTexture::Smooth:
            s.mul = 1.f + 0.07f * coarse;
            break;
        case SynthTexture::Peel: {
            const float fine = valueNoise(nx * 26.f, ny * 26.f, seed ^ 0x51u) * 2.f - 1.f;
            s.mul = 1.f + 0.05f * coarse + 0.08f * fine;
            break;
        }
        case SynthTexture::Stripes: {
            // Bands running pole to pole along the long (x) axis, slightly wavy.
            const float around = std::atan2(ny, std::max(nz, 1e-3f));
            const float wobble = 0.35f * std::sin(nx * 5.f + static_cast<float>(seed % 97u));
            const float band = std::sin(around * 7.f + wobble);
            s.mul = (1.f - 0.45f * smoothstep(0.1f, 0.6f, band)) * (1.f + 0.05f * coarse);
            break;
        }
        case SynthTexture::Seeds: {
            const float u = nx * 6.f;
            const float v = ny * 6.f + (static_cast<int>(std::floor(nx * 6.f)) % 2 ? 0.5f : 0.f);
            const float cu = std::floor(u);
            const float cv_ = std::floor(v);
            const float jx = hash2(static_cast<int>(cu), static_cast<int>(cv_), seed) * 0.4f + 0.3f;
            const float jy = hash2(static_cast<int>(cv_), static_cast<int>(cu), seed) * 0.4f + 0.3f;
            const float d = std::hypot(u - cu - jx, v - cv_ - jy);
            if (d < 0.13f && nz > 0.2f) {
                s.tint = {70, 200, 230};  // yellow seed
                s.amount = 0.85f;
            } else if (d < 0.22f) {
                s.mul = 0.85f;  // small dimple around the seed
            }
            s.mul *= 1.f + 0.05f * coarse;
            break;
        }
        case SynthTexture::Diamond: {
            const float k = 9.f;
            const float p = std::abs(std::sin(k * (nx + ny))) * std::abs(std::sin(k * (nx - ny)));
            s.mul = (0.55f + 0.45f * std::sqrt(p)) * (1.f + 0.06f * coarse);
            s.tint = {20, 70, 110};  // darker brown seams, similar hue to the skin
            s.amount = 0.35f * (1.f - std::sqrt(p));
            break;
        }
    }
    return s;
}

/// Blend a computed colour into a pixel with coverage alpha (0..255).
void blendPixel(cv::Vec3b& px, const cv::Vec3f& color, uint8_t alpha) {
    const float a = static_cast<float>(alpha) / 255.f;
    for (int k = 0; k < 3; ++k) {
        const float v = static_cast<float>(px[k]) * (1.f - a) + color[k] * a;
        px[k] = cv::saturate_cast<uint8_t>(v);
    }
}

cv::Rect clippedRoi(float x0, float y0, float x1, float y1, const cv::Mat& img) {
    const cv::Rect r(static_cast<int>(std::floor(x0)) - 2, static_cast<int>(std::floor(y0)) - 2,
                     static_cast<int>(std::ceil(x1 - x0)) + 5, static_cast<int>(std::ceil(y1 - y0)) + 5);
    return r & cv::Rect(0, 0, img.cols, img.rows);
}

/// Lighting for a unit normal in world space: returns (diffuse factor, specular term).
std::pair<float, float> light(float wx, float wy, float wz) {
    const float diff = std::max(0.f, wx * kLight.x + wy * kLight.y + wz * kLight.z);
    const float nh = std::max(0.f, wx * kHalf.x + wy * kHalf.y + wz * kHalf.z);
    const float spec = std::pow(nh, 40.f) * 0.45f;
    return {0.32f + 0.78f * diff, spec};
}

}  // namespace

void drawShadedEllipsoid(cv::Mat& bgr, cv::Point2f c, cv::Size2f half, float angle_deg,
                         const cv::Scalar& color, SynthTexture texture, uint32_t seed) {
    if (half.width <= 0.f || half.height <= 0.f) {
        return;
    }
    const float th = angle_deg * kPi / 180.f;
    const float cs = std::cos(th);
    const float sn = std::sin(th);
    const float hw = std::hypot(half.width * cs, half.height * sn);
    const float hh = std::hypot(half.width * sn, half.height * cs);
    const cv::Rect roi = clippedRoi(c.x - hw, c.y - hh, c.x + hw, c.y + hh, bgr);
    if (roi.empty()) {
        return;
    }
    cv::Mat mask = cv::Mat::zeros(roi.size(), CV_8UC1);
    cv::ellipse(mask,
                cv::RotatedRect(c - cv::Point2f(static_cast<float>(roi.x), static_cast<float>(roi.y)),
                                {half.width * 2.f, half.height * 2.f}, angle_deg),
                cv::Scalar(255), cv::FILLED, cv::LINE_AA);

    const cv::Vec3f base(static_cast<float>(color[0]), static_cast<float>(color[1]),
                         static_cast<float>(color[2]));
    for (int y = 0; y < roi.height; ++y) {
        const uint8_t* m = mask.ptr<uint8_t>(y);
        auto* row = bgr.ptr<cv::Vec3b>(roi.y + y);
        for (int x = 0; x < roi.width; ++x) {
            if (m[x] == 0) {
                continue;
            }
            const float dx = static_cast<float>(roi.x + x) - c.x;
            const float dy = static_cast<float>(roi.y + y) - c.y;
            const float lx = dx * cs + dy * sn;  // object-local coordinates
            const float ly = -dx * sn + dy * cs;
            const float nx = std::clamp(lx / half.width, -1.f, 1.f);
            const float ny = std::clamp(ly / half.height, -1.f, 1.f);
            const float nz = std::sqrt(std::max(0.f, 1.f - nx * nx - ny * ny));
            const float wx = nx * cs - ny * sn;  // normal back in world space
            const float wy = nx * sn + ny * cs;
            const auto [shade, spec] = light(wx, wy, nz);
            const Surface s = surfacePattern(texture, nx, ny, nz, seed);
            cv::Vec3f col = base * (1.f - s.amount) + s.tint * s.amount;
            col *= shade * s.mul;
            col += cv::Vec3f(255.f, 255.f, 255.f) * spec;
            blendPixel(row[roi.x + x], col, m[x]);
        }
    }
}

void drawShadedBanana(cv::Mat& bgr, cv::Point2f c, float length, float thickness,
                      float angle_deg, const cv::Scalar& color, uint32_t seed) {
    // Same geometry as the flat renderer's bananaSpine().
    const float radius = length * 0.8f;
    const float sweep = length / radius;
    const float sag = radius * (1.f - std::cos(sweep / 2.f));
    const float half_t = thickness / 2.f;
    const float th = angle_deg * kPi / 180.f;
    const float cs = std::cos(th);
    const float sn = std::sin(th);
    const auto toWorld = [&](cv::Point2f l) {
        return cv::Point2f(c.x + l.x * cs - l.y * sn, c.y + l.x * sn + l.y * cs);
    };

    constexpr int kSeg = 24;
    std::vector<cv::Point2f> spine;
    float x0 = 1e9f, y0 = 1e9f, x1 = -1e9f, y1 = -1e9f;
    for (int i = 0; i <= kSeg; ++i) {
        const float a = -sweep / 2.f + sweep * static_cast<float>(i) / kSeg;
        const cv::Point2f p =
            toWorld({radius * std::sin(a), radius * (1.f - std::cos(a)) - sag / 2.f});
        spine.push_back(p);
        x0 = std::min(x0, p.x - half_t);
        y0 = std::min(y0, p.y - half_t);
        x1 = std::max(x1, p.x + half_t);
        y1 = std::max(y1, p.y + half_t);
    }
    const cv::Rect roi = clippedRoi(x0, y0, x1, y1, bgr);
    if (roi.empty()) {
        return;
    }
    cv::Mat mask = cv::Mat::zeros(roi.size(), CV_8UC1);
    std::vector<cv::Point> pts;
    for (const auto& p : spine) {
        pts.emplace_back(static_cast<int>(std::lround((p.x - static_cast<float>(roi.x)) * 16.f)),
                         static_cast<int>(std::lround((p.y - static_cast<float>(roi.y)) * 16.f)));
    }
    cv::polylines(mask, pts, false, cv::Scalar(255),
                  std::max(1, static_cast<int>(std::lround(thickness))), cv::LINE_AA, 4);

    const cv::Point2f arc_center(0.f, radius - sag / 2.f);  // local
    const cv::Vec3f base(static_cast<float>(color[0]), static_cast<float>(color[1]),
                         static_cast<float>(color[2]));
    const cv::Vec3f tip_color(30.f, 50.f, 70.f);
    for (int y = 0; y < roi.height; ++y) {
        const uint8_t* m = mask.ptr<uint8_t>(y);
        auto* row = bgr.ptr<cv::Vec3b>(roi.y + y);
        for (int x = 0; x < roi.width; ++x) {
            if (m[x] == 0) {
                continue;
            }
            const float dx = static_cast<float>(roi.x + x) - c.x;
            const float dy = static_cast<float>(roi.y + y) - c.y;
            const cv::Point2f q(dx * cs + dy * sn, -dx * sn + dy * cs);
            const cv::Point2f r = q - arc_center;
            const float d = std::max(1e-3f, std::hypot(r.x, r.y));
            const float across = std::clamp((d - radius) / half_t, -1.f, 1.f);
            const float along = std::atan2(r.x, -r.y) / sweep + 0.5f;  // 0..1 tip to tip
            // Cylinder normal: radial in the plane, plus z.
            const float nz = std::sqrt(std::max(0.f, 1.f - across * across));
            const float lnx = r.x / d * across;
            const float lny = r.y / d * across;
            const float wx = lnx * cs - lny * sn;
            const float wy = lnx * sn + lny * cs;
            const auto [shade, spec] = light(wx, wy, nz);

            float mul = 1.f - 0.10f * std::abs(std::cos(across * kPi * 1.5f));  // ridges
            const float speck = valueNoise(along * 40.f, across * 6.f, seed);
            if (speck > 0.86f) {
                mul *= 0.65f;  // brown speckles
            }
            const float tip = smoothstep(0.07f, 0.02f, std::min(along, 1.f - along));
            cv::Vec3f col = base * (1.f - tip) + tip_color * tip;
            col *= shade * mul;
            col += cv::Vec3f(255.f, 255.f, 255.f) * (spec * 0.6f);
            blendPixel(row[roi.x + x], col, m[x]);
        }
    }
}

void drawTopDecoration(cv::Mat& bgr, const std::string& label, cv::Point2f c, cv::Size2f half,
                       float angle_deg) {
    const float th = angle_deg * kPi / 180.f;
    const float cs = std::cos(th);
    const float sn = std::sin(th);
    const auto toWorld = [&](float lx, float ly) {
        return cv::Point(static_cast<int>(std::lround((c.x + lx * cs - ly * sn) * 16.f)),
                         static_cast<int>(std::lround((c.y + lx * sn + ly * cs) * 16.f)));
    };
    const float r = std::min(half.width, half.height);
    if (label == "apple" || label == "pear") {
        const int thick = std::max(1, static_cast<int>(std::lround(r * 0.09f)));
        cv::line(bgr, toWorld(0.f, -half.height * 0.62f), toWorld(r * 0.12f, -half.height * 0.92f),
                 cv::Scalar(25, 45, 70), thick, cv::LINE_AA, 4);
    } else if (label == "strawberry") {
        const int thick = std::max(1, static_cast<int>(std::lround(r * 0.12f)));
        for (int k = -2; k <= 2; ++k) {
            const float a = static_cast<float>(k) * 0.45f;
            cv::line(bgr, toWorld(0.f, -half.height * 0.78f),
                     toWorld(std::sin(a) * r * 0.45f, -half.height * 0.78f + std::cos(a) * r * 0.22f),
                     cv::Scalar(40, 150, 50), thick, cv::LINE_AA, 4);
        }
    }
}

void drawSoftShadow(cv::Mat& bgr, cv::Point2f c, cv::Size2f half, float angle_deg,
                    float strength) {
    if (half.width <= 0.f || half.height <= 0.f) {
        return;
    }
    const float th = angle_deg * kPi / 180.f;
    const float cs = std::cos(th);
    const float sn = std::sin(th);
    const float hw = std::hypot(half.width * cs, half.height * sn);
    const float hh = std::hypot(half.width * sn, half.height * cs);
    const cv::Rect roi = clippedRoi(c.x - hw, c.y - hh, c.x + hw, c.y + hh, bgr);
    for (int y = 0; y < roi.height; ++y) {
        auto* row = bgr.ptr<cv::Vec3b>(roi.y + y);
        for (int x = 0; x < roi.width; ++x) {
            const float dx = static_cast<float>(roi.x + x) - c.x;
            const float dy = static_cast<float>(roi.y + y) - c.y;
            const float lx = (dx * cs + dy * sn) / half.width;
            const float ly = (-dx * sn + dy * cs) / half.height;
            const float r2 = lx * lx + ly * ly;
            if (r2 >= 1.f) {
                continue;
            }
            const float f = 1.f - strength * smoothstep(0.f, 0.7f, 1.f - r2);
            cv::Vec3b& px = row[roi.x + x];
            for (int k = 0; k < 3; ++k) {
                px[k] = cv::saturate_cast<uint8_t>(static_cast<float>(px[k]) * f);
            }
        }
    }
}

void addBackgroundTexture(cv::Mat& bgr, double amount, uint64_t seed) {
    if (amount <= 0.0 || bgr.empty()) {
        return;
    }
    cv::RNG rng(seed * 2654435761u + 12345u);
    // Low-frequency blotches (e.g. table surface), upsampled smoothly.
    cv::Mat low(9, 16, CV_32F);
    rng.fill(low, cv::RNG::UNIFORM, -1.0, 1.0);
    cv::Mat blotch;
    cv::resize(low, blotch, bgr.size(), 0, 0, cv::INTER_CUBIC);
    // Fine grain.
    cv::Mat grain(bgr.size(), CV_32F);
    rng.fill(grain, cv::RNG::NORMAL, 0.0, 1.0);
    cv::GaussianBlur(grain, grain, {0, 0}, 1.2);
    cv::Mat delta = blotch * (28.0 * amount) + grain * (10.0 * amount);
    cv::Mat delta3;
    cv::merge(std::vector<cv::Mat>{delta, delta, delta}, delta3);
    cv::Mat f;
    bgr.convertTo(f, CV_32FC3);
    f += delta3;
    f.convertTo(bgr, CV_8UC3);
}

}  // namespace fruitfinder::detail
