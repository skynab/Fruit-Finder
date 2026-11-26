#include "fruitfinder/sources/synthetic_source.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>

#include <opencv2/imgproc.hpp>

#include "fruitfinder/core/config_file.hpp"
#include "fruitfinder/core/log.hpp"
#include "fruitfinder/sources/cutouts.hpp"
#include "synthetic_shading.hpp"

namespace fs = std::filesystem;

namespace fruitfinder {

namespace {

constexpr int kShift = 4;  // sub-pixel bits for OpenCV drawing
constexpr float kShiftScale = 1 << kShift;

cv::Point fixedPt(cv::Point2f p) {
    return {static_cast<int>(std::lround(p.x * kShiftScale)),
            static_cast<int>(std::lround(p.y * kShiftScale))};
}

cv::Point2f rotate(cv::Point2f v, float angle_deg) {
    const float a = angle_deg * std::numbers::pi_v<float> / 180.f;
    const float c = std::cos(a);
    const float s = std::sin(a);
    return {v.x * c - v.y * s, v.x * s + v.y * c};
}

cv::Scalar lighten(const cv::Scalar& c, double amount) {
    return {c[0] + (255 - c[0]) * amount, c[1] + (255 - c[1]) * amount,
            c[2] + (255 - c[2]) * amount};
}

float halfExtent(const SynthObject& o) { return 0.5f * std::max(o.size.width, o.size.height); }

float angleAt(const SynthObject& o, double t_s) {
    return static_cast<float>(o.angle_deg + o.spin_deg_s * t_s);
}

/// Centre line of a banana: a circular arc with its midpoint at @p c.
std::vector<cv::Point2f> bananaSpine(const SynthObject& o, cv::Point2f c, float angle_deg) {
    constexpr int kSegments = 16;
    const float length = o.size.width;
    const float radius = length * 0.8f;     // radius of curvature
    const float sweep = length / radius;     // arc angle, rad
    const float sag = radius * (1.f - std::cos(sweep / 2.f));
    std::vector<cv::Point2f> pts;
    pts.reserve(kSegments + 1);
    for (int i = 0; i <= kSegments; ++i) {
        const float a = -sweep / 2.f + sweep * static_cast<float>(i) / kSegments;
        const cv::Point2f local(radius * std::sin(a), radius * (1.f - std::cos(a)) - sag / 2.f);
        pts.push_back(c + rotate(local, angle_deg));
    }
    return pts;
}

/// Where a sprite of @p size, centred at @p c and rotated by @p angle_deg, lands: its
/// integer bounds, and the affine map from sprite pixels to coordinates relative to them.
struct SpritePlacement {
    cv::Rect bounds;
    cv::Matx23d map;
};

SpritePlacement placeSprite(cv::Size size, cv::Point2f c, float angle_deg) {
    const double a = angle_deg * std::numbers::pi / 180.0;
    const double cs = std::cos(a);
    const double sn = std::sin(a);
    const double hw = 0.5 * size.width;
    const double hh = 0.5 * size.height;
    const double ex = std::abs(hw * cs) + std::abs(hh * sn);
    const double ey = std::abs(hw * sn) + std::abs(hh * cs);
    SpritePlacement p;
    const int x0 = static_cast<int>(std::floor(c.x - ex)) - 1;
    const int y0 = static_cast<int>(std::floor(c.y - ey)) - 1;
    p.bounds = cv::Rect(x0, y0, static_cast<int>(std::ceil(c.x + ex)) + 2 - x0,
                        static_cast<int>(std::ceil(c.y + ey)) + 2 - y0);
    // Sprite pixel (u, v) -> c + R * (u - cu, v - cv), then relative to the bounds.
    const double cu = 0.5 * (size.width - 1);
    const double cv0 = 0.5 * (size.height - 1);
    const double tx = c.x - (cs * cu - sn * cv0) - x0;
    const double ty = c.y - (sn * cu + cs * cv0) - y0;
    p.map = cv::Matx23d(cs, -sn, tx, sn, cs, ty);
    return p;
}

}  // namespace

// ---------------------------------------------------------------------------- motion

double reflectInto(double p, double lo, double hi) {
    const double len = hi - lo;
    if (len <= 0.0) {
        return 0.5 * (lo + hi);
    }
    double u = std::fmod(p - lo, 2.0 * len);
    if (u < 0.0) {
        u += 2.0 * len;
    }
    return lo + (u <= len ? u : 2.0 * len - u);
}

cv::Point2f objectPosition(const SynthObject& o, double t, cv::Size frame) {
    const double half = halfExtent(o);
    const double xlo = half;
    const double xhi = frame.width - half;
    const double ylo = half;
    const double yhi = frame.height - half;

    switch (o.motion) {
        case SynthMotion::Linear:
            return {static_cast<float>(reflectInto(o.position.x + o.velocity.x * t, xlo, xhi)),
                    static_cast<float>(reflectInto(o.position.y + o.velocity.y * t, ylo, yhi))};

        case SynthMotion::Circle: {
            const double a = o.phase + o.angular_speed * t;
            return {static_cast<float>(o.position.x + o.radius * std::cos(a)),
                    static_cast<float>(o.position.y + o.radius * std::sin(a))};
        }

        case SynthMotion::Ballistic: {
            const auto x =
                static_cast<float>(reflectInto(o.position.x + o.velocity.x * t, xlo, xhi));
            const double g = o.gravity;
            const double floor_y = yhi;
            const double y0 = std::min<double>(o.position.y, floor_y);
            const double vy0 = o.velocity.y;
            if (g <= 0.0) {
                return {x, static_cast<float>(reflectInto(y0 + vy0 * t, ylo, yhi))};
            }
            // First floor contact: y0 + vy0 t + g t²/2 = floor (y grows downward).
            const double disc = vy0 * vy0 + 2.0 * g * (floor_y - y0);
            const double vf = std::sqrt(std::max(0.0, disc));  // speed at the floor
            const double t1 = (-vy0 + vf) / g;
            double y;
            if (t <= t1) {
                y = y0 + vy0 * t + 0.5 * g * t * t;
            } else if (vf < 1e-6) {
                y = floor_y;
            } else {
                const double period = 2.0 * vf / g;  // elastic bounces repeat forever
                const double tau = std::fmod(t - t1, period);
                y = floor_y - vf * tau + 0.5 * g * tau * tau;
            }
            return {x, static_cast<float>(y)};
        }
    }
    return o.position;
}

// ---------------------------------------------------------------------------- scenes

SynthTexture textureForLabel(const std::string& label) {
    if (label == "watermelon") return SynthTexture::Stripes;
    if (label == "orange" || label == "lemon") return SynthTexture::Peel;
    if (label == "strawberry") return SynthTexture::Seeds;
    if (label == "pineapple") return SynthTexture::Diamond;
    return SynthTexture::Smooth;
}

SynthScene defaultScene() {
    SynthScene s;
    s.width = 640;
    s.height = 480;
    s.fps = 30.0;
    s.noise_sigma = 2.0;

    SynthObject apple;
    apple.label = "apple";
    apple.size = {64, 60};
    apple.color = {40, 40, 190};
    apple.position = {120, 120};
    apple.velocity = {140, 90};
    s.objects.push_back(apple);

    SynthObject orange;
    orange.label = "orange";
    orange.size = {62, 62};
    orange.color = {20, 140, 250};
    orange.motion = SynthMotion::Circle;
    orange.position = {420, 240};
    orange.radius = 120;
    orange.angular_speed = 1.2f;
    s.objects.push_back(orange);

    SynthObject banana;
    banana.label = "banana";
    banana.shape = SynthShape::Banana;
    banana.size = {150, 34};
    banana.color = {40, 220, 240};
    banana.position = {300, 380};
    banana.velocity = {-110, -60};
    banana.spin_deg_s = 45;
    s.objects.push_back(banana);

    SynthObject grapes;
    grapes.label = "grape";
    grapes.shape = SynthShape::Cluster;
    grapes.size = {90, 110};
    grapes.color = {110, 40, 100};
    grapes.cluster_count = 18;
    grapes.position = {520, 100};
    grapes.velocity = {-60, 50};
    s.objects.push_back(grapes);

    SynthObject blueberry;
    blueberry.label = "blueberry";
    blueberry.size = {16, 16};
    blueberry.color = {120, 50, 40};
    blueberry.motion = SynthMotion::Ballistic;
    blueberry.position = {60, 200};
    blueberry.velocity = {180, -350};
    blueberry.gravity = 900;
    s.objects.push_back(blueberry);

    SynthObject watermelon;
    watermelon.label = "watermelon";
    watermelon.size = {170, 130};
    watermelon.color = {50, 120, 40};
    watermelon.angle_deg = 15;
    watermelon.position = {200, 300};
    watermelon.velocity = {25, -15};
    s.objects.insert(s.objects.begin(), watermelon);  // drawn first = furthest back
    return s;
}

namespace {

double readDouble(const cv::FileNode& n, const char* key, double def) {
    const cv::FileNode v = n[key];
    return v.empty() ? def : static_cast<double>(v);
}

std::string readString(const cv::FileNode& n, const char* key, const std::string& def) {
    const cv::FileNode v = n[key];
    return v.empty() ? def : static_cast<std::string>(v);
}

cv::Point2f readPoint(const cv::FileNode& n, const char* key, cv::Point2f def) {
    const cv::FileNode v = n[key];
    if (v.empty() || !v.isSeq() || v.size() < 2) {
        return def;
    }
    return {static_cast<float>(v[0]), static_cast<float>(v[1])};
}

cv::Scalar readColor(const cv::FileNode& n, const char* key, cv::Scalar def) {
    const cv::FileNode v = n[key];
    if (v.empty()) {
        return def;
    }
    if (v.isSeq() && v.size() >= 3) {
        return {static_cast<double>(v[0]), static_cast<double>(v[1]), static_cast<double>(v[2])};
    }
    const double g = static_cast<double>(v);
    return {g, g, g};
}

}  // namespace

std::optional<SynthScene> loadScene(const fs::path& path) {
    cv::FileStorage file;
    try {
        if (!openConfigFile(file, path)) {
            logError("Could not open scene file " + path.string());
            return std::nullopt;
        }
    } catch (const cv::Exception& e) {
        logError("Could not parse scene file " + path.string() + ": " + e.what());
        return std::nullopt;
    }
    const cv::FileNode root = file.root();
    SynthScene s;
    s.objects.clear();
    s.width = static_cast<int>(readDouble(root, "width", s.width));
    s.height = static_cast<int>(readDouble(root, "height", s.height));
    s.fps = readDouble(root, "fps", s.fps);
    s.frames = static_cast<int64_t>(readDouble(root, "frames", 0));
    const double duration = readDouble(root, "duration_s", 0);
    if (duration > 0) {
        s.frames = static_cast<int64_t>(std::llround(duration * s.fps));
    }
    const std::string fmt = readString(root, "format", "BGR8");
    if (auto f = parsePixelFormat(fmt)) {
        s.format = *f;
    } else {
        logError("Unknown format '" + fmt + "' in " + path.string());
        return std::nullopt;
    }
    s.background = readColor(root, "background", s.background);
    s.background_texture = readDouble(root, "background_texture", s.background_texture);
    s.shaded = readDouble(root, "shaded", s.shaded ? 1 : 0) != 0;
    s.shadows = readDouble(root, "shadows", s.shadows ? 1 : 0) != 0;
    s.noise_sigma = readDouble(root, "noise_sigma", s.noise_sigma);
    s.exposure_s = readDouble(root, "exposure_s", s.exposure_s);
    s.blur_samples = static_cast<int>(readDouble(root, "blur_samples", s.blur_samples));
    s.seed = static_cast<uint64_t>(readDouble(root, "seed", static_cast<double>(s.seed)));

    if (s.width <= 0 || s.height <= 0 || s.fps <= 0) {
        logError("Scene needs positive width, height and fps: " + path.string());
        return std::nullopt;
    }

    const cv::FileNode objs = root["objects"];
    if (!objs.empty() && objs.isSeq()) {
        for (const auto& n : objs) {
            SynthObject o;
            o.label = readString(n, "label", o.label);
            const std::string shape = readString(n, "shape", "ellipse");
            if (shape == "ellipse") {
                o.shape = SynthShape::Ellipse;
            } else if (shape == "banana") {
                o.shape = SynthShape::Banana;
            } else if (shape == "cluster") {
                o.shape = SynthShape::Cluster;
            } else {
                logError("Unknown shape '" + shape + "' (use ellipse, banana, cluster)");
                return std::nullopt;
            }
            const cv::Point2f size =
                readPoint(n, "size", {o.size.width, o.size.height});
            o.size = {size.x, size.y};
            o.color = readColor(n, "color", o.color);
            o.angle_deg = static_cast<float>(readDouble(n, "angle_deg", o.angle_deg));
            o.spin_deg_s = static_cast<float>(readDouble(n, "spin_deg_s", o.spin_deg_s));
            o.cluster_count = static_cast<int>(readDouble(n, "cluster_count", o.cluster_count));
            const std::string tex = readString(n, "texture", "auto");
            if (tex == "auto") o.texture = SynthTexture::Auto;
            else if (tex == "smooth") o.texture = SynthTexture::Smooth;
            else if (tex == "peel") o.texture = SynthTexture::Peel;
            else if (tex == "stripes") o.texture = SynthTexture::Stripes;
            else if (tex == "seeds") o.texture = SynthTexture::Seeds;
            else if (tex == "diamond") o.texture = SynthTexture::Diamond;
            else {
                logError("Unknown texture '" + tex +
                         "' (use auto, smooth, peel, stripes, seeds, diamond)");
                return std::nullopt;
            }

            const std::string motion = readString(n, "motion", "linear");
            if (motion == "linear") {
                o.motion = SynthMotion::Linear;
            } else if (motion == "circle") {
                o.motion = SynthMotion::Circle;
            } else if (motion == "ballistic") {
                o.motion = SynthMotion::Ballistic;
            } else {
                logError("Unknown motion '" + motion + "' (use linear, circle, ballistic)");
                return std::nullopt;
            }
            o.position = readPoint(n, "position", o.position);
            o.velocity = readPoint(n, "velocity", o.velocity);
            o.radius = static_cast<float>(readDouble(n, "radius", o.radius));
            o.angular_speed = static_cast<float>(readDouble(n, "angular_speed", o.angular_speed));
            o.phase = static_cast<float>(readDouble(n, "phase", o.phase));
            o.gravity = static_cast<float>(readDouble(n, "gravity", o.gravity));
            s.objects.push_back(o);
        }
    }
    const std::string cutouts = readString(root, "cutouts", "");
    if (!cutouts.empty()) {
        std::error_code ec;
        fs::path dir(cutouts);
        if (!fs::is_directory(dir, ec) && fs::is_directory(path.parent_path() / dir, ec)) {
            dir = path.parent_path() / dir;  // relative to the scene file
        }
        if (fs::is_directory(dir, ec)) {
            if (auto lib = CutoutLibrary::load(dir)) {
                applyCutouts(s, *lib);
            }
        } else {
            logWarn("Scene " + path.string() + ": cutout folder '" + cutouts +
                    "' not found, drawing fruit shapes instead");
        }
    }
    return s;
}

// ---------------------------------------------------------------------------- source

SyntheticSource::SyntheticSource(SynthScene scene, fs::path ground_truth_csv)
    : scene_(std::move(scene)), gt_path_(std::move(ground_truth_csv)) {}

bool SyntheticSource::open() {
    if (scene_.width <= 0 || scene_.height <= 0 || scene_.fps <= 0) {
        logError("Synthetic scene needs positive width, height and fps");
        return false;
    }
    clusters_.assign(scene_.objects.size(), {});
    for (size_t i = 0; i < scene_.objects.size(); ++i) {
        const SynthObject& o = scene_.objects[i];
        if (o.shape != SynthShape::Cluster) {
            continue;
        }
        cv::RNG rng(scene_.seed * 7919u + i);
        const int n = std::max(1, o.cluster_count);
        const float berry_r = 0.55f * std::min(o.size.width, o.size.height) /
                              std::sqrt(static_cast<float>(n));
        for (int k = 0; k < n; ++k) {
            // Uniform in an ellipse that keeps every berry inside `size`.
            const float r = std::sqrt(rng.uniform(0.f, 1.f));
            const float a = rng.uniform(0.f, 2.f * std::numbers::pi_v<float>);
            const float ax = std::max(0.f, o.size.width / 2.f - berry_r);
            const float ay = std::max(0.f, o.size.height / 2.f - berry_r);
            const double shade = rng.uniform(-18.0, 18.0);
            clusters_[i].push_back(
                {{ax * r * std::cos(a), ay * r * std::sin(a)},
                 berry_r * rng.uniform(0.85f, 1.1f),
                 o.color + cv::Scalar(shade, shade, shade)});
        }
    }
    sprites_.assign(scene_.objects.size(), {});
    for (size_t i = 0; i < scene_.objects.size(); ++i) {
        const SynthObject& o = scene_.objects[i];
        if (o.shape != SynthShape::Sprite || o.sprite.empty() || o.sprite.type() != CV_8UC4) {
            continue;
        }
        // Scale once to the drawn size; frames then only rotate and blend.
        const cv::Size sz(std::max(1, static_cast<int>(std::lround(o.size.width))),
                          std::max(1, static_cast<int>(std::lround(o.size.height))));
        cv::Mat scaled;
        const bool shrink = sz.area() < o.sprite.size().area();
        cv::resize(o.sprite, scaled, sz, 0, 0, shrink ? cv::INTER_AREA : cv::INTER_LINEAR);
        SpriteCache& sc = sprites_[i];
        std::vector<cv::Mat> ch;
        cv::split(scaled, ch);
        sc.alpha = ch[3];
        cv::Mat bgr;
        cv::merge(std::vector<cv::Mat>{ch[0], ch[1], ch[2]}, bgr);
        cv::Mat a3;
        cv::merge(std::vector<cv::Mat>{sc.alpha, sc.alpha, sc.alpha}, a3);
        cv::multiply(bgr, a3, sc.premul, 1.0 / 255.0);  // premultiplied: no dark fringe
        cv::Mat solid;
        cv::threshold(sc.alpha, solid, 127, 255, cv::THRESH_BINARY);
        std::vector<std::vector<cv::Point>> contours;
        cv::findContours(solid, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
        std::vector<cv::Point> all;
        for (const auto& ct : contours) {
            all.insert(all.end(), ct.begin(), ct.end());
        }
        if (!all.empty()) {
            std::vector<cv::Point> hull;
            cv::convexHull(all, hull);
            const cv::Point2f centre(0.5f * static_cast<float>(sz.width - 1),
                                     0.5f * static_cast<float>(sz.height - 1));
            // Pixel corners, not centres: a pixel spans +-0.5 around its coordinate.
            for (const auto& p : hull) {
                for (const cv::Point2f d : {cv::Point2f(-0.5f, -0.5f), cv::Point2f(0.5f, -0.5f),
                                            cv::Point2f(0.5f, 0.5f), cv::Point2f(-0.5f, 0.5f)}) {
                    sc.hull.push_back(cv::Point2f(p) + d - centre);
                }
            }
        }
    }
    if (!scene_.background_image.empty()) {
        cv::Mat bg;
        convertImage(scene_.background_image, PixelFormat::BGR8, bg);
        cv::resize(bg, background_, {scene_.width, scene_.height}, 0, 0, cv::INTER_AREA);
    } else {
        background_.create(scene_.height, scene_.width, CV_8UC3);
        background_.setTo(scene_.background);
    }
    detail::addBackgroundTexture(background_, scene_.background_texture, scene_.seed);

    if (!gt_path_.empty()) {
        gt_file_.open(gt_path_, std::ios::out | std::ios::trunc);
        if (!gt_file_) {
            logError("Could not write ground truth to " + gt_path_.string());
            return false;
        }
        gt_file_ << "frame,t_ns,object_id,label,cx,cy,x,y,w,h,angle_deg,visible\n";
    }
    index_ = 0;
    return true;
}

void SyntheticSource::close() {
    if (gt_file_.is_open()) {
        gt_file_.close();
    }
}

bool SyntheticSource::seek(int64_t index) {
    if (index < 0 || (scene_.frames > 0 && index >= scene_.frames)) {
        return false;
    }
    index_ = index;
    return true;
}

std::string SyntheticSource::describe() const {
    return cv::format("synthetic %dx%d @ %.0f fps, %zu objects", scene_.width, scene_.height,
                      scene_.fps, scene_.objects.size());
}

std::vector<GroundTruth> SyntheticSource::groundTruthAt(double t) const {
    std::vector<GroundTruth> out;
    out.reserve(scene_.objects.size());
    const cv::Size frame(scene_.width, scene_.height);
    for (size_t i = 0; i < scene_.objects.size(); ++i) {
        const SynthObject& o = scene_.objects[i];
        GroundTruth gt;
        gt.object_id = static_cast<int>(i);
        gt.label = o.label;
        gt.center = objectPosition(o, t, frame);
        gt.angle_deg = angleAt(o, t);

        float x0 = gt.center.x;
        float y0 = gt.center.y;
        float x1 = x0;
        float y1 = y0;
        switch (o.shape) {
            case SynthShape::Ellipse: {
                const float a = o.size.width / 2.f;
                const float b = o.size.height / 2.f;
                const float th = gt.angle_deg * std::numbers::pi_v<float> / 180.f;
                const float hw = std::hypot(a * std::cos(th), b * std::sin(th));
                const float hh = std::hypot(a * std::sin(th), b * std::cos(th));
                x0 -= hw;
                x1 += hw;
                y0 -= hh;
                y1 += hh;
                break;
            }
            case SynthShape::Banana: {
                const float r = o.size.height / 2.f;
                const auto spine = bananaSpine(o, gt.center, gt.angle_deg);
                x0 = y0 = 1e9f;
                x1 = y1 = -1e9f;
                for (const auto& p : spine) {
                    x0 = std::min(x0, p.x - r);
                    x1 = std::max(x1, p.x + r);
                    y0 = std::min(y0, p.y - r);
                    y1 = std::max(y1, p.y + r);
                }
                break;
            }
            case SynthShape::Cluster: {
                x0 = y0 = 1e9f;
                x1 = y1 = -1e9f;
                if (i < clusters_.size()) {
                    for (const auto& berry : clusters_[i]) {
                        const cv::Point2f p = gt.center + rotate(berry.offset, gt.angle_deg);
                        x0 = std::min(x0, p.x - berry.radius);
                        x1 = std::max(x1, p.x + berry.radius);
                        y0 = std::min(y0, p.y - berry.radius);
                        y1 = std::max(y1, p.y + berry.radius);
                    }
                }
                if (x1 < x0) {  // not opened yet: fall back to the nominal extent
                    x0 = gt.center.x - o.size.width / 2.f;
                    x1 = gt.center.x + o.size.width / 2.f;
                    y0 = gt.center.y - o.size.height / 2.f;
                    y1 = gt.center.y + o.size.height / 2.f;
                }
                break;
            }
            case SynthShape::Sprite: {
                std::vector<cv::Point2f> corners;
                const std::vector<cv::Point2f>* pts = nullptr;
                if (i < sprites_.size() && !sprites_[i].hull.empty()) {
                    pts = &sprites_[i].hull;  // the fruit's outline, not the image corners
                } else {
                    const float hw = o.size.width / 2.f;
                    const float hh = o.size.height / 2.f;
                    corners = {{-hw, -hh}, {hw, -hh}, {hw, hh}, {-hw, hh}};
                    pts = &corners;
                }
                x0 = y0 = 1e9f;
                x1 = y1 = -1e9f;
                for (const auto& d : *pts) {
                    const cv::Point2f p = gt.center + rotate(d, gt.angle_deg);
                    x0 = std::min(x0, p.x);
                    x1 = std::max(x1, p.x);
                    y0 = std::min(y0, p.y);
                    y1 = std::max(y1, p.y);
                }
                break;
            }
        }
        gt.box = cv::Rect2f(x0, y0, x1 - x0, y1 - y0);
        out.push_back(gt);
    }
    computeVisibility(out);
    return out;
}

void SyntheticSource::computeVisibility(std::vector<GroundTruth>& gt) const {
    const cv::Rect2f frame(0.f, 0.f, static_cast<float>(scene_.width),
                           static_cast<float>(scene_.height));
    for (size_t i = 0; i < gt.size(); ++i) {
        GroundTruth& g = gt[i];
        const cv::Rect2f& b = g.box;
        bool covered = false;  // could anything drawn later be in front of it?
        for (size_t j = i + 1; j < gt.size() && !covered; ++j) {
            covered = (gt[j].box & b).area() > 0.f;
        }
        if (!covered && (b & frame) == b) {
            g.visible = 1.f;  // the common case, no rasterising needed
            g.visible_box = b;
            continue;
        }
        // Rasterise the shape in a mask covering its whole box (also the off-image part),
        // then erase what is off-image or under objects drawn later.
        const int rx = static_cast<int>(std::floor(b.x)) - 1;
        const int ry = static_cast<int>(std::floor(b.y)) - 1;
        const cv::Rect roi(rx, ry, static_cast<int>(std::ceil(b.x + b.width)) + 1 - rx,
                           static_cast<int>(std::ceil(b.y + b.height)) + 1 - ry);
        if (roi.width <= 0 || roi.height <= 0) {
            g.visible = 0.f;
            g.visible_box = {};
            continue;
        }
        const cv::Point2f off(static_cast<float>(roi.x), static_cast<float>(roi.y));
        cv::Mat shape = cv::Mat::zeros(roi.size(), CV_8U);
        drawObjectMask(shape, i, g.center - off, g.angle_deg, 255);
        const int full = cv::countNonZero(shape);
        cv::Mat mask = cv::Mat::zeros(roi.size(), CV_8U);
        const cv::Rect on_image =
            cv::Rect(-roi.x, -roi.y, scene_.width, scene_.height) & cv::Rect(cv::Point(), roi.size());
        if (full > 0 && on_image.area() > 0) {
            shape(on_image).copyTo(mask(on_image));
        }
        for (size_t j = i + 1; j < gt.size(); ++j) {
            if ((gt[j].box & b).area() > 0.f) {
                drawObjectMask(mask, j, gt[j].center - off, gt[j].angle_deg, 0);
            }
        }
        const int vis = full > 0 ? cv::countNonZero(mask) : 0;
        g.visible = full > 0 ? static_cast<float>(vis) / static_cast<float>(full) : 0.f;
        if (vis > 0) {
            const cv::Rect r = cv::boundingRect(mask);
            // Pixel bounds overshoot the exact shape by up to half a pixel; clip to the box.
            g.visible_box = b & cv::Rect2f(static_cast<float>(r.x + roi.x),
                                           static_cast<float>(r.y + roi.y),
                                           static_cast<float>(r.width),
                                           static_cast<float>(r.height));
        } else {
            g.visible_box = {};
        }
    }
}

void SyntheticSource::drawObjectMask(cv::Mat& mask, size_t i, cv::Point2f c, float ang,
                                     uchar value) const {
    const SynthObject& o = scene_.objects[i];
    const cv::Scalar v(value);
    switch (o.shape) {
        case SynthShape::Ellipse:
            cv::ellipse(mask, cv::RotatedRect(c, o.size, ang), v, cv::FILLED, cv::LINE_8);
            break;
        case SynthShape::Banana: {
            const auto spine = bananaSpine(o, c, ang);
            std::vector<cv::Point> pts;
            pts.reserve(spine.size());
            for (const auto& p : spine) {
                pts.push_back(fixedPt(p));
            }
            const int thick = std::max(1, static_cast<int>(std::lround(o.size.height)));
            cv::polylines(mask, pts, false, v, thick, cv::LINE_8, kShift);
            break;
        }
        case SynthShape::Cluster:
            if (i < clusters_.size()) {
                for (const auto& berry : clusters_[i]) {
                    cv::circle(mask, fixedPt(c + rotate(berry.offset, ang)),
                               static_cast<int>(berry.radius * kShiftScale), v, cv::FILLED,
                               cv::LINE_8, kShift);
                }
            } else {
                cv::ellipse(mask, cv::RotatedRect(c, o.size, ang), v, cv::FILLED, cv::LINE_8);
            }
            break;
        case SynthShape::Sprite: {
            if (i >= sprites_.size() || sprites_[i].alpha.empty()) {
                cv::ellipse(mask, cv::RotatedRect(c, o.size, ang), v, cv::FILLED, cv::LINE_8);
                break;
            }
            const SpritePlacement p = placeSprite(sprites_[i].alpha.size(), c, ang);
            const cv::Rect r = p.bounds & cv::Rect(cv::Point(), mask.size());
            if (r.area() <= 0) {
                break;
            }
            cv::Matx23d m = p.map;
            m(0, 2) -= r.x - p.bounds.x;
            m(1, 2) -= r.y - p.bounds.y;
            cv::Mat a;
            cv::warpAffine(sprites_[i].alpha, a, m, r.size(), cv::INTER_LINEAR,
                           cv::BORDER_CONSTANT, cv::Scalar(0));
            mask(r).setTo(v, a > 127);
            break;
        }
    }
}

void SyntheticSource::drawObjectFlat(cv::Mat& img, size_t i, double t) const {
    const SynthObject& o = scene_.objects[i];
    const cv::Point2f c = objectPosition(o, t, img.size());
    const float ang = angleAt(o, t);

    switch (o.shape) {
        case SynthShape::Ellipse: {
            cv::ellipse(img, cv::RotatedRect(c, o.size, ang), o.color, cv::FILLED, cv::LINE_AA);
            // Specular highlight: gives the surface some texture for later trackers.
            const cv::Point2f hl =
                c + rotate({-0.18f * o.size.width, -0.22f * o.size.height}, ang);
            cv::ellipse(img,
                        cv::RotatedRect(hl, {0.28f * o.size.width, 0.18f * o.size.height}, ang),
                        lighten(o.color, 0.45), cv::FILLED, cv::LINE_AA);
            break;
        }
        case SynthShape::Banana: {
            const auto spine = bananaSpine(o, c, ang);
            std::vector<cv::Point> pts;
            pts.reserve(spine.size());
            for (const auto& p : spine) {
                pts.push_back(fixedPt(p));
            }
            const int thick = std::max(1, static_cast<int>(std::lround(o.size.height)));
            cv::polylines(img, pts, false, o.color, thick, cv::LINE_AA, kShift);
            const int tip_r = static_cast<int>(std::lround(o.size.height * 0.3f * kShiftScale));
            const cv::Scalar tip(30, 50, 70);
            cv::circle(img, pts.front(), tip_r, tip, cv::FILLED, cv::LINE_AA, kShift);
            cv::circle(img, pts.back(), tip_r, tip, cv::FILLED, cv::LINE_AA, kShift);
            break;
        }
        case SynthShape::Cluster: {
            if (i >= clusters_.size()) {
                break;  // not opened yet
            }
            for (const auto& berry : clusters_[i]) {
                const cv::Point2f p = c + rotate(berry.offset, ang);
                cv::circle(img, fixedPt(p), static_cast<int>(berry.radius * kShiftScale),
                           berry.color, cv::FILLED, cv::LINE_AA, kShift);
                const cv::Point2f hl = p + cv::Point2f(-0.35f, -0.35f) * berry.radius;
                cv::circle(img, fixedPt(hl), static_cast<int>(berry.radius * 0.3f * kShiftScale),
                           lighten(berry.color, 0.4), cv::FILLED, cv::LINE_AA, kShift);
            }
            break;
        }
        case SynthShape::Sprite:
            drawSprite(img, i, c, ang);
            break;
    }
}

void SyntheticSource::drawObjectShaded(cv::Mat& img, size_t i, double t) const {
    const SynthObject& o = scene_.objects[i];
    const cv::Point2f c = objectPosition(o, t, img.size());
    const float ang = angleAt(o, t);
    const SynthTexture tex = o.texture == SynthTexture::Auto ? textureForLabel(o.label) : o.texture;
    const auto seed = static_cast<uint32_t>(scene_.seed * 131u + i * 7919u);

    switch (o.shape) {
        case SynthShape::Ellipse: {
            const cv::Size2f half(o.size.width / 2.f, o.size.height / 2.f);
            detail::drawShadedEllipsoid(img, c, half, ang, o.color, tex, seed);
            detail::drawTopDecoration(img, o.label, c, half, ang);
            break;
        }
        case SynthShape::Banana:
            detail::drawShadedBanana(img, c, o.size.width, o.size.height, ang, o.color, seed);
            break;
        case SynthShape::Cluster: {
            if (i >= clusters_.size()) {
                break;  // not opened yet
            }
            uint32_t k = 0;
            for (const auto& berry : clusters_[i]) {
                const cv::Point2f p = c + rotate(berry.offset, ang);
                detail::drawShadedEllipsoid(img, p, {berry.radius, berry.radius}, ang, berry.color,
                                            SynthTexture::Smooth, seed + (++k));
            }
            break;
        }
        case SynthShape::Sprite:
            drawSprite(img, i, c, ang);  // a photo already has its own shading
            break;
    }
}

void SyntheticSource::drawSprite(cv::Mat& img, size_t i, cv::Point2f c, float ang) const {
    const SynthObject& o = scene_.objects[i];
    if (i >= sprites_.size() || sprites_[i].premul.empty()) {
        // Not opened yet or no image: a plain ellipse keeps the object visible.
        cv::ellipse(img, cv::RotatedRect(c, o.size, ang), o.color, cv::FILLED, cv::LINE_AA);
        return;
    }
    const SpriteCache& sc = sprites_[i];
    const SpritePlacement p = placeSprite(sc.alpha.size(), c, ang);
    const cv::Rect r = p.bounds & cv::Rect(cv::Point(), img.size());
    if (r.area() <= 0) {
        return;
    }
    cv::Matx23d m = p.map;
    m(0, 2) -= r.x - p.bounds.x;
    m(1, 2) -= r.y - p.bounds.y;
    cv::Mat col;
    cv::Mat a;
    cv::warpAffine(sc.premul, col, m, r.size(), cv::INTER_LINEAR, cv::BORDER_CONSTANT,
                   cv::Scalar::all(0));
    cv::warpAffine(sc.alpha, a, m, r.size(), cv::INTER_LINEAR, cv::BORDER_CONSTANT,
                   cv::Scalar(0));
    for (int y = 0; y < r.height; ++y) {
        auto* d = img.ptr<cv::Vec3b>(r.y + y) + r.x;
        const auto* s = col.ptr<cv::Vec3b>(y);
        const uchar* al = a.ptr<uchar>(y);
        for (int x = 0; x < r.width; ++x) {
            const int k = 255 - al[x];
            if (k == 255) {
                continue;
            }
            for (int ch = 0; ch < 3; ++ch) {
                d[x][ch] = cv::saturate_cast<uchar>((d[x][ch] * k + 127) / 255 + s[x][ch]);
            }
        }
    }
}

void SyntheticSource::drawShadow(cv::Mat& img, size_t i, double t) const {
    const SynthObject& o = scene_.objects[i];
    const cv::Point2f c = objectPosition(o, t, img.size());
    const float ang = angleAt(o, t);
    const float h = std::max(o.size.width, o.size.height);
    const cv::Point2f offset(3.f + 0.06f * h, 3.f + 0.14f * h);
    if (o.shape == SynthShape::Banana) {
        detail::drawSoftShadow(img, c + offset, {o.size.width * 0.5f, o.size.height * 0.9f}, ang,
                               0.35f);
    } else {
        detail::drawSoftShadow(img, c + offset, {o.size.width * 0.52f, o.size.height * 0.45f},
                               ang, 0.35f);
    }
}

void SyntheticSource::renderAt(double t, cv::Mat& bgr) const {
    if (background_.size() == cv::Size(scene_.width, scene_.height)) {
        background_.copyTo(bgr);
    } else {  // not opened yet
        bgr.create(scene_.height, scene_.width, CV_8UC3);
        bgr.setTo(scene_.background);
    }
    if (scene_.shaded) {
        if (scene_.shadows) {
            for (size_t i = 0; i < scene_.objects.size(); ++i) {
                drawShadow(bgr, i, t);
            }
        }
        for (size_t i = 0; i < scene_.objects.size(); ++i) {
            drawObjectShaded(bgr, i, t);
        }
    } else {
        for (size_t i = 0; i < scene_.objects.size(); ++i) {
            drawObjectFlat(bgr, i, t);
        }
    }
}

bool SyntheticSource::read(Frame& out) {
    if (scene_.frames > 0 && index_ >= scene_.frames) {
        return false;
    }
    const double t = static_cast<double>(index_) / scene_.fps;

    const int samples = std::max(1, scene_.blur_samples);
    if (scene_.exposure_s > 0.0 && samples > 1) {
        accum_.create(scene_.height, scene_.width, CV_32FC3);
        accum_.setTo(cv::Scalar::all(0));
        for (int k = 0; k < samples; ++k) {
            const double tk =
                t + (static_cast<double>(k) / (samples - 1) - 0.5) * scene_.exposure_s;
            renderAt(tk, render_);
            cv::accumulate(render_, accum_);
        }
        accum_.convertTo(render_, CV_8UC3, 1.0 / samples);
    } else {
        renderAt(t, render_);
    }

    // Fresh buffer per frame so callers may keep frames without them being overwritten.
    cv::Mat img;
    if (scene_.format == PixelFormat::Mono8) {
        cv::cvtColor(render_, img, cv::COLOR_BGR2GRAY);
    } else {
        img = render_.clone();
    }

    if (scene_.noise_sigma > 0.0) {
        // Seeded per frame: identical output for a given frame index, even after seeking.
        cv::RNG rng(scene_.seed * 0x9E3779B97F4A7C15ULL ^ static_cast<uint64_t>(index_ + 1));
        cv::Mat noise(img.size(), CV_16SC(img.channels()));
        rng.fill(noise, cv::RNG::NORMAL, 0.0, scene_.noise_sigma);
        cv::add(img, noise, img, cv::noArray(), CV_8U);
    }

    out.image = img;
    out.format = scene_.format;
    out.id = static_cast<uint64_t>(index_);
    out.t_ns = static_cast<int64_t>(std::llround(static_cast<double>(index_) * 1e9 / scene_.fps));
    out.camera = 0;

    last_gt_ = groundTruthAt(t);
    if (gt_file_.is_open()) {
        for (const auto& g : last_gt_) {
            gt_file_ << cv::format("%lld,%lld,%d,%s,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.2f,%.3f\n",
                                   static_cast<long long>(index_),
                                   static_cast<long long>(out.t_ns), g.object_id, g.label.c_str(),
                                   g.center.x, g.center.y, g.box.x, g.box.y, g.box.width,
                                   g.box.height, g.angle_deg, g.visible);
        }
    }
    ++index_;
    return true;
}

}  // namespace fruitfinder
