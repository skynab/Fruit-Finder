#include "fruitfinder/detection/synthetic_dataset.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <fstream>
#include <numbers>
#include <sstream>
#include <system_error>
#include <vector>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "fruitfinder/core/log.hpp"

namespace fs = std::filesystem;

namespace fruitfinder {

namespace {

/// How to draw one fruit class: physical size (mm, width x height for ellipses, length x
/// thickness for bananas, bunch extent for clusters) and a few typical colours (BGR).
struct ClassLook {
    FruitClass cls;
    SynthShape shape;
    cv::Size2f size_mm;
    std::vector<cv::Scalar> colors;
};

const std::vector<ClassLook>& looks() {
    static const std::vector<ClassLook> k = {
        {FruitClass::Banana, SynthShape::Banana, {190, 38}, {{40, 215, 235}, {60, 200, 185}, {35, 175, 215}}},
        {FruitClass::Apple, SynthShape::Ellipse, {80, 76}, {{40, 40, 190}, {60, 170, 120}, {40, 110, 195}, {50, 50, 150}}},
        {FruitClass::Orange, SynthShape::Ellipse, {76, 76}, {{20, 140, 250}, {30, 120, 235}, {25, 155, 245}}},
        {FruitClass::Lemon, SynthShape::Ellipse, {72, 54}, {{60, 230, 245}, {70, 215, 230}, {80, 235, 220}}},
        {FruitClass::Grape, SynthShape::Cluster, {100, 130}, {{110, 40, 100}, {100, 190, 150}, {80, 30, 70}}},
        {FruitClass::Blueberry, SynthShape::Ellipse, {12, 12}, {{120, 50, 40}, {110, 60, 55}, {130, 70, 50}}},
        {FruitClass::Strawberry, SynthShape::Ellipse, {36, 44}, {{40, 30, 210}, {45, 40, 190}}},
        {FruitClass::Pineapple, SynthShape::Ellipse, {120, 220}, {{30, 140, 200}, {40, 120, 170}, {35, 150, 190}}},
        {FruitClass::Watermelon, SynthShape::Ellipse, {280, 220}, {{50, 120, 40}, {60, 140, 50}, {45, 100, 35}}},
        {FruitClass::Pear, SynthShape::Ellipse, {70, 95}, {{60, 190, 170}, {50, 170, 190}, {70, 200, 150}}},
    };
    return k;
}

cv::Scalar jitterColor(cv::Scalar c, cv::RNG& rng, double amount) {
    for (int k = 0; k < 3; ++k) {
        c[k] = std::clamp(c[k] + rng.uniform(-amount, amount), 0.0, 255.0);
    }
    return c;
}

/// Axis-aligned extent of a placed object (approximate, used only for placement).
cv::Rect2f approxBox(const SynthObject& o) {
    const float a = o.angle_deg * std::numbers::pi_v<float> / 180.f;
    float w = o.size.width;
    float h = o.size.height;
    if (o.shape == SynthShape::Banana) {
        h = std::max(h, w * 0.35f);  // the curve adds height
    }
    const float bw = std::abs(w * std::cos(a)) + std::abs(h * std::sin(a));
    const float bh = std::abs(w * std::sin(a)) + std::abs(h * std::cos(a));
    return {o.position.x - bw / 2.f, o.position.y - bh / 2.f, bw, bh};
}

float coveredFraction(const cv::Rect2f& box, const cv::Rect2f& by) {
    const float a = box.area();
    return a > 0.f ? (box & by).area() / a : 0.f;
}

cv::Mat randomBackground(cv::RNG& rng, cv::Size size, double clutter) {
    cv::Mat bg(size, CV_8UC3);
    // Muted base colour (table, floor, wall, conveyor...)
    const cv::Scalar base(rng.uniform(20, 200), rng.uniform(20, 200), rng.uniform(20, 200));
    bg.setTo(base);
    // Large soft gradient (uneven lighting)
    cv::Mat grad(size, CV_32F);
    const float gx = rng.uniform(-1.f, 1.f), gy = rng.uniform(-1.f, 1.f);
    for (int y = 0; y < size.height; ++y) {
        auto* row = grad.ptr<float>(y);
        for (int x = 0; x < size.width; ++x) {
            row[x] = 40.f * (gx * (static_cast<float>(x) / static_cast<float>(size.width) - 0.5f) +
                             gy * (static_cast<float>(y) / static_cast<float>(size.height) - 0.5f));
        }
    }
    cv::Mat g3;
    cv::merge(std::vector<cv::Mat>{grad, grad, grad}, g3);
    cv::Mat f;
    bg.convertTo(f, CV_32FC3);
    f += g3;
    f.convertTo(bg, CV_8UC3);

    if (rng.uniform(0.0, 1.0) < clutter) {
        // Non-fruit distractors: boxes, bars, lines, tiles.
        const int n = rng.uniform(2, 14);
        for (int i = 0; i < n; ++i) {
            const cv::Scalar c(rng.uniform(0, 256), rng.uniform(0, 256), rng.uniform(0, 256));
            const cv::Point p1(rng.uniform(0, size.width), rng.uniform(0, size.height));
            const cv::Point p2(rng.uniform(0, size.width), rng.uniform(0, size.height));
            switch (rng.uniform(0, 3)) {
                case 0:
                    cv::rectangle(bg, p1, p1 + cv::Point(rng.uniform(10, 200), rng.uniform(10, 200)), c,
                                  cv::FILLED, cv::LINE_AA);
                    break;
                case 1:
                    cv::line(bg, p1, p2, c, rng.uniform(1, 12), cv::LINE_AA);
                    break;
                default: {
                    std::vector<cv::Point> poly;
                    const int corners = 3 + rng.uniform(0, 3);
                    for (int k = 0; k < corners; ++k) {
                        poly.push_back(p1 + cv::Point(rng.uniform(-80, 80), rng.uniform(-80, 80)));
                    }
                    cv::fillPoly(bg, std::vector<std::vector<cv::Point>>{poly}, c, cv::LINE_AA);
                    break;
                }
            }
        }
    }
    return bg;
}

/// A random crop of a random background photo, flipped at random, at @p size.
cv::Mat photoBackground(cv::RNG& rng, cv::Size size, const std::vector<fs::path>& files) {
    for (int attempt = 0; attempt < 4; ++attempt) {
        const fs::path& f = files[static_cast<size_t>(rng.uniform(0, static_cast<int>(files.size())))];
        cv::Mat img = cv::imread(f.string(), cv::IMREAD_COLOR);
        if (img.empty()) {
            logWarn("Could not read background " + f.string());
            continue;
        }
        // Largest crop with the output's aspect ratio, then 50-100 % of it.
        const double aspect = static_cast<double>(size.width) / size.height;
        double cw = img.cols;
        double ch = cw / aspect;
        if (ch > img.rows) {
            ch = img.rows;
            cw = ch * aspect;
        }
        const double s = rng.uniform(0.5, 1.0);
        const int w = std::max(1, static_cast<int>(cw * s));
        const int h = std::max(1, static_cast<int>(ch * s));
        const int x = rng.uniform(0, img.cols - w + 1);
        const int y = rng.uniform(0, img.rows - h + 1);
        cv::Mat out;
        cv::resize(img(cv::Rect(x, y, w, h)), out, size, 0, 0,
                   w > size.width ? cv::INTER_AREA : cv::INTER_LINEAR);
        if (rng.uniform(0, 2) == 1) {
            cv::flip(out, out, 1);
        }
        return out;
    }
    return {};
}

/// A cutout of @p cls, flipped and colour-jittered at random (BGRA), or empty.
cv::Mat randomCutout(cv::RNG& rng, const CutoutLibrary& lib, const std::string& label) {
    const auto& files = lib.files(label);
    if (files.empty()) {
        return {};
    }
    for (int attempt = 0; attempt < 4; ++attempt) {
        cv::Mat img = loadCutout(files[static_cast<size_t>(rng.uniform(0, static_cast<int>(files.size())))]);
        if (img.empty()) {
            continue;
        }
        if (rng.uniform(0, 2) == 1) {
            cv::flip(img, img, 1);
        }
        // Brightness and a slight colour cast per fruit (alpha untouched); the whole image
        // gets more lighting jitter later.
        const double gain = rng.uniform(0.8, 1.2);
        const cv::Scalar g(gain * rng.uniform(0.92, 1.08), gain * rng.uniform(0.92, 1.08),
                           gain * rng.uniform(0.92, 1.08), 1.0);
        cv::multiply(img, g, img);
        return img;
    }
    return {};
}

std::string jsonEscape(const std::string& s) {
    std::string out;
    for (char ch : s) {
        if (ch == '"' || ch == '\\') out += '\\';
        out += ch;
    }
    return out;
}

}  // namespace

std::optional<DatasetAssets> loadDatasetAssets(const DatasetOptions& opts) {
    DatasetAssets a;
    if (!opts.cutouts.empty()) {
        a.cutouts = CutoutLibrary::load(opts.cutouts);
        if (!a.cutouts) {
            return std::nullopt;
        }
    }
    if (!opts.backgrounds.empty()) {
        std::error_code ec;
        for (const auto& f : fs::recursive_directory_iterator(opts.backgrounds, ec)) {
            std::string ext = f.path().extension().string();
            std::transform(ext.begin(), ext.end(), ext.begin(),
                           [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
            if (f.is_regular_file() && (ext == ".jpg" || ext == ".jpeg" || ext == ".png" || ext == ".bmp")) {
                a.backgrounds.push_back(f.path());
            }
        }
        std::sort(a.backgrounds.begin(), a.backgrounds.end());
        if (a.backgrounds.empty()) {
            logError("No background images (*.jpg, *.png, *.bmp) in " + opts.backgrounds.string());
            return std::nullopt;
        }
    }
    return a;
}

SynthScene randomTrainingScene(cv::RNG& rng, const DatasetOptions& opts, bool mono,
                               const DatasetAssets* assets) {
    SynthScene s;
    s.width = opts.size.width;
    s.height = opts.size.height;
    s.fps = 30.0;
    s.frames = 1;
    s.format = mono ? PixelFormat::Mono8 : PixelFormat::BGR8;
    s.seed = static_cast<uint64_t>(rng.next());
    s.shaded = true;
    s.shadows = rng.uniform(0.0, 1.0) < 0.7;
    s.noise_sigma = rng.uniform(0.0, 4.0);
    s.background_texture = rng.uniform(0.0, 0.8);
    if (assets && !assets->backgrounds.empty() && rng.uniform(0.0, 1.0) < opts.background_prob) {
        s.background_image = photoBackground(rng, opts.size, assets->backgrounds);
        s.background_texture = 0.0;  // a photo has its own texture
    }
    if (s.background_image.empty()) {
        s.background_image = randomBackground(rng, opts.size, opts.clutter);
    }

    // Scale: pixels per millimetre, log-uniform, so some images are close-ups and some
    // show many small fruit. Per-object jitter mimics depth differences.
    const double px_per_mm = std::exp(rng.uniform(std::log(0.45), std::log(3.0)));
    const float min_side = static_cast<float>(std::min(s.width, s.height));
    const int wanted = rng.uniform(opts.min_fruit, opts.max_fruit + 1);
    std::vector<cv::Rect2f> placed;
    for (int i = 0; i < wanted; ++i) {
        const ClassLook& look = looks()[static_cast<size_t>(rng.uniform(0, static_cast<int>(looks().size())))];
        SynthObject o;
        o.label = toString(look.cls);
        o.shape = look.shape;
        const float scale = static_cast<float>(px_per_mm * rng.uniform(0.75, 1.3));
        cv::Mat sprite;
        if (assets && assets->cutouts && assets->cutouts->has(o.label) &&
            rng.uniform(0.0, 1.0) < opts.cutout_prob) {
            sprite = randomCutout(rng, *assets->cutouts, o.label);
        }
        if (!sprite.empty()) {
            // Real fruit: longest side = the class's length; never more than 2x the photo's
            // own resolution (blurry), keeping the photo's aspect ratio.
            const float native = static_cast<float>(std::max(sprite.cols, sprite.rows));
            const float length = std::min(std::max(look.size_mm.width, look.size_mm.height) * scale,
                                          2.f * native);
            const float k = length / native;
            o.shape = SynthShape::Sprite;
            o.sprite = sprite;
            o.size = {static_cast<float>(sprite.cols) * k, static_cast<float>(sprite.rows) * k};
        } else {
            o.size = {look.size_mm.width * scale * rng.uniform(0.9f, 1.1f),
                      look.size_mm.height * scale * rng.uniform(0.9f, 1.1f)};
        }
        if (std::max(o.size.width, o.size.height) > 0.9f * min_side ||
            std::min(o.size.width, o.size.height) < 7.f) {
            continue;  // too big for the frame or too small to label honestly
        }
        o.color = jitterColor(look.colors[static_cast<size_t>(rng.uniform(0, static_cast<int>(look.colors.size())))],
                              rng, 18.0);
        o.angle_deg = rng.uniform(0.f, 360.f);
        if (o.shape == SynthShape::Cluster) {
            o.cluster_count = rng.uniform(10, 25);
        }
        o.motion = SynthMotion::Linear;
        o.velocity = {0.f, 0.f};
        // Rejection-sample a position with limited overlap.
        bool ok = false;
        for (int attempt = 0; attempt < 30 && !ok; ++attempt) {
            o.position = {rng.uniform(0.f, static_cast<float>(s.width)),
                          rng.uniform(0.f, static_cast<float>(s.height))};
            const cv::Rect2f box = approxBox(o);
            const cv::Rect2f frame(0.f, 0.f, static_cast<float>(s.width), static_cast<float>(s.height));
            if (coveredFraction(box, frame) < 0.85f) {
                continue;
            }
            ok = std::all_of(placed.begin(), placed.end(), [&](const cv::Rect2f& p) {
                return coveredFraction(p, box) <= 0.35f && coveredFraction(box, p) <= 0.35f;
            });
        }
        if (!ok) {
            continue;
        }
        placed.push_back(approxBox(o));
        s.objects.push_back(o);
    }
    return s;
}

TrainingSample renderTrainingSample(const SynthScene& scene_in, cv::RNG& rng,
                                    const DatasetOptions& opts) {
    TrainingSample out;
    SynthScene scene = scene_in;
    const bool mono = scene.format == PixelFormat::Mono8;
    scene.format = PixelFormat::BGR8;  // jitter in colour, convert at the end
    SyntheticSource src(scene);
    Frame f;
    if (!src.open() || !src.read(f)) {
        return out;
    }
    cv::Mat img = f.image;

    // Lighting and colour jitter.
    cv::Mat fimg;
    img.convertTo(fimg, CV_32FC3);
    const double gain = rng.uniform(0.7, 1.3);
    const double bias = rng.uniform(-25.0, 25.0);
    const cv::Scalar channel_gain(rng.uniform(0.88, 1.12), rng.uniform(0.88, 1.12), rng.uniform(0.88, 1.12));
    cv::multiply(fimg, cv::Scalar(gain * channel_gain[0], gain * channel_gain[1], gain * channel_gain[2]), fimg);
    cv::add(fimg, cv::Scalar::all(bias), fimg);
    fimg.convertTo(img, CV_8UC3);

    // Occasional motion blur in a random direction.
    if (rng.uniform(0.0, 1.0) < opts.blur) {
        const int len = rng.uniform(3, 15);
        cv::Mat k = cv::Mat::zeros(len, len, CV_32F);
        const double a = rng.uniform(0.0, std::numbers::pi);
        const cv::Point2f c(static_cast<float>(len - 1) / 2.f, static_cast<float>(len - 1) / 2.f);
        const cv::Point2f d(static_cast<float>(std::cos(a)) * c.x, static_cast<float>(std::sin(a)) * c.y);
        cv::line(k, c - d, c + d, cv::Scalar(1.0), 1, cv::LINE_AA);
        k /= std::max(1e-6, cv::sum(k)[0]);
        cv::filter2D(img, img, -1, k);
    }
    if (mono) {
        cv::cvtColor(img, img, cv::COLOR_BGR2GRAY);
    }
    out.image = img;

    const cv::Rect2f frame(0.f, 0.f, static_cast<float>(img.cols), static_cast<float>(img.rows));
    for (const auto& g : src.groundTruth()) {
        const auto cls = parseFruitClass(g.label);
        if (!cls || *cls == FruitClass::Unknown) {
            continue;
        }
        const cv::Rect2f clipped = g.box & frame;
        if (clipped.area() < 0.6f * g.box.area() || clipped.width < 4.f || clipped.height < 4.f) {
            continue;
        }
        out.boxes.emplace_back(*cls, clipped);
    }
    return out;
}

std::optional<DatasetStats> generateSyntheticDataset(const fs::path& out, const DatasetOptions& opts) {
    std::error_code ec;
    for (const char* sub : {"train2017", "val2017", "annotations"}) {
        fs::create_directories(out / sub, ec);
        if (ec) {
            logError("Could not create " + (out / sub).string() + ": " + ec.message());
            return std::nullopt;
        }
    }
    const auto assets = loadDatasetAssets(opts);
    if (!assets) {
        return std::nullopt;
    }
    if (assets->cutouts) {
        logInfo(cv::format("Cutouts: %zu photos of %zu classes from %s", assets->cutouts->size(),
                           assets->cutouts->labels().size(), opts.cutouts.string().c_str()));
    }
    if (!assets->backgrounds.empty()) {
        logInfo(cv::format("Backgrounds: %zu photos from %s", assets->backgrounds.size(),
                           opts.backgrounds.string().c_str()));
    }
    cv::RNG rng(opts.seed * 0x9E3779B97F4A7C15ULL + 12345u);
    DatasetStats stats;
    const int n_val = static_cast<int>(std::lround(opts.count * std::clamp(opts.val_fraction, 0.0, 1.0)));

    struct Split {
        std::ostringstream images, annotations;
        bool first_image = true, first_ann = true;
        int ann_id = 1;
    } splits[2];  // 0 = train, 1 = val

    const std::vector<int> jpeg = {cv::IMWRITE_JPEG_QUALITY, opts.jpeg_quality};
    for (int i = 0; i < opts.count; ++i) {
        const bool val = i >= opts.count - n_val;
        const bool mono = rng.uniform(0.0, 1.0) < opts.mono_fraction;
        const SynthScene scene = randomTrainingScene(rng, opts, mono, &*assets);
        const TrainingSample sample = renderTrainingSample(scene, rng, opts);
        if (sample.image.empty()) {
            logError("Rendering failed for image " + std::to_string(i));
            return std::nullopt;
        }
        const int image_id = i + 1;
        const std::string name = cv::format("%06d.jpg", image_id);
        const fs::path file = out / (val ? "val2017" : "train2017") / name;
        if (!cv::imwrite(file.string(), sample.image, jpeg)) {
            logError("Could not write " + file.string());
            return std::nullopt;
        }
        if (i < opts.preview) {
            cv::Mat vis;
            if (sample.image.channels() == 1) {
                cv::cvtColor(sample.image, vis, cv::COLOR_GRAY2BGR);
            } else {
                vis = sample.image.clone();
            }
            for (const auto& [cls, b] : sample.boxes) {
                cv::rectangle(vis, cv::Rect(b), fruitColor(cls), 1, cv::LINE_AA);
                cv::putText(vis, toString(cls), {static_cast<int>(b.x), std::max(10, static_cast<int>(b.y) - 3)},
                            cv::FONT_HERSHEY_SIMPLEX, 0.4, fruitColor(cls), 1, cv::LINE_AA);
            }
            fs::create_directories(out / "preview", ec);
            cv::imwrite((out / "preview" / name).string(), vis, jpeg);
        }
        Split& sp = splits[val ? 1 : 0];
        sp.images << (sp.first_image ? "" : ",\n") << "    {\"id\": " << image_id << ", \"file_name\": \""
                  << name << "\", \"width\": " << sample.image.cols << ", \"height\": " << sample.image.rows
                  << "}";
        sp.first_image = false;
        for (const auto& [cls, b] : sample.boxes) {
            sp.annotations << (sp.first_ann ? "" : ",\n") << "    {\"id\": " << sp.ann_id++
                           << ", \"image_id\": " << image_id
                           << ", \"category_id\": " << static_cast<int>(cls) + 1
                           << cv::format(", \"bbox\": [%.2f, %.2f, %.2f, %.2f], \"area\": %.2f",
                                         b.x, b.y, b.width, b.height, b.area())
                           << ", \"iscrowd\": 0}";
            sp.first_ann = false;
            ++stats.objects;
            ++stats.per_class[static_cast<size_t>(cls)];
        }
        (val ? stats.val_images : stats.train_images)++;
        if ((i + 1) % 200 == 0) {
            logInfo(cv::format("  %d / %d images", i + 1, opts.count));
        }
    }

    std::ostringstream categories;
    for (int c = 0; c < kFruitClassCount; ++c) {
        categories << (c ? ",\n" : "") << "    {\"id\": " << c + 1 << ", \"name\": \""
                   << jsonEscape(toString(static_cast<FruitClass>(c)))
                   << "\", \"supercategory\": \"fruit\"}";
    }
    const char* ann_names[2] = {"instances_train2017.json", "instances_val2017.json"};
    for (int k = 0; k < 2; ++k) {
        std::ofstream js(out / "annotations" / ann_names[k], std::ios::out | std::ios::trunc);
        if (!js) {
            logError("Could not write annotations");
            return std::nullopt;
        }
        js << "{\n  \"info\": {\"description\": \"Fruit-Finder synthetic fruit dataset\", "
              "\"version\": \"1\"},\n  \"licenses\": [],\n  \"images\": [\n"
           << splits[k].images.str() << "\n  ],\n  \"annotations\": [\n"
           << splits[k].annotations.str() << "\n  ],\n  \"categories\": [\n" << categories.str()
           << "\n  ]\n}\n";
    }

    // Human-readable summary (also documents the class order for the model config).
    cv::FileStorage fsw((out / "dataset.yaml").string(), cv::FileStorage::WRITE);
    fsw << "generator" << "fruitfinder_dataset";
    fsw << "count" << opts.count << "train_images" << stats.train_images
        << "val_images" << stats.val_images << "objects" << stats.objects;
    fsw << "width" << opts.size.width << "height" << opts.size.height;
    fsw << "mono_fraction" << opts.mono_fraction << "seed" << static_cast<int>(opts.seed);
    fsw << "cutouts" << opts.cutouts.generic_string() << "cutout_prob" << opts.cutout_prob;
    fsw << "backgrounds" << opts.backgrounds.generic_string() << "background_prob" << opts.background_prob;
    fsw << "class_names" << "[";
    for (int c = 0; c < kFruitClassCount; ++c) {
        fsw << toString(static_cast<FruitClass>(c));
    }
    fsw << "]";
    fsw << "objects_per_class" << "{";
    for (int c = 0; c < kFruitClassCount; ++c) {
        fsw << toString(static_cast<FruitClass>(c)) << stats.per_class[static_cast<size_t>(c)];
    }
    fsw << "}";
    return stats;
}

}  // namespace fruitfinder
