#include "fruitfinder/sources/cutouts.hpp"

#include <algorithm>
#include <cctype>
#include <system_error>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "fruitfinder/core/log.hpp"
#include "fruitfinder/sources/synthetic_source.hpp"

namespace fs = std::filesystem;

namespace fruitfinder {

std::optional<CutoutLibrary> CutoutLibrary::load(const fs::path& dir) {
    std::error_code ec;
    if (!fs::is_directory(dir, ec)) {
        logError("Cutout folder not found: " + dir.string());
        return std::nullopt;
    }
    CutoutLibrary lib;
    lib.dir_ = dir;
    for (const auto& sub : fs::directory_iterator(dir, ec)) {
        if (!sub.is_directory()) {
            continue;
        }
        std::vector<fs::path> files;
        for (const auto& f : fs::directory_iterator(sub.path(), ec)) {
            std::string ext = f.path().extension().string();
            std::transform(ext.begin(), ext.end(), ext.begin(),
                           [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
            if (f.is_regular_file() && ext == ".png") {
                files.push_back(f.path());
            }
        }
        if (!files.empty()) {
            std::sort(files.begin(), files.end());  // same order on every OS
            lib.files_[sub.path().filename().string()] = std::move(files);
        }
    }
    if (lib.files_.empty()) {
        logError("No cutouts (<label>/*.png) in " + dir.string());
        return std::nullopt;
    }
    return lib;
}

const std::vector<fs::path>& CutoutLibrary::files(const std::string& label) const {
    static const std::vector<fs::path> kNone;
    const auto it = files_.find(label);
    return it == files_.end() ? kNone : it->second;
}

std::vector<std::string> CutoutLibrary::labels() const {
    std::vector<std::string> out;
    for (const auto& [label, _] : files_) {
        out.push_back(label);
    }
    return out;
}

size_t CutoutLibrary::size() const {
    size_t n = 0;
    for (const auto& [_, f] : files_) {
        n += f.size();
    }
    return n;
}

cv::Mat loadCutout(const fs::path& file) {
    cv::Mat img = cv::imread(file.string(), cv::IMREAD_UNCHANGED);
    if (img.empty()) {
        return {};
    }
    if (img.depth() != CV_8U) {
        cv::Mat c;
        img.convertTo(c, CV_8U, img.depth() == CV_16U ? 1.0 / 257.0 : 1.0);
        img = c;
    }
    cv::Mat out;
    switch (img.channels()) {
        case 1: cv::cvtColor(img, out, cv::COLOR_GRAY2BGRA); break;
        case 2: {  // grey + alpha
            std::vector<cv::Mat> ch;
            cv::split(img, ch);
            cv::merge(std::vector<cv::Mat>{ch[0], ch[0], ch[0], ch[1]}, out);
            break;
        }
        case 3: cv::cvtColor(img, out, cv::COLOR_BGR2BGRA); break;
        case 4: out = img; break;
        default: return {};
    }
    return out;
}

int applyCutouts(SynthScene& scene, const CutoutLibrary& lib) {
    int changed = 0;
    for (size_t i = 0; i < scene.objects.size(); ++i) {
        SynthObject& o = scene.objects[i];
        const auto& files = lib.files(o.label);
        if (files.empty()) {
            continue;
        }
        // Deterministic choice: same scene + seed = same fruit.
        cv::RNG rng(scene.seed * 0x9E3779B97F4A7C15ULL + 31u * i + 7u);
        cv::Mat sprite;
        for (int attempt = 0; attempt < 4 && sprite.empty(); ++attempt) {
            sprite = loadCutout(files[static_cast<size_t>(rng.uniform(0, static_cast<int>(files.size())))]);
        }
        if (sprite.empty()) {
            logWarn("Could not read a cutout for '" + o.label + "' in " + lib.dir().string());
            continue;
        }
        float length = std::max(o.size.width, o.size.height);
        if (o.shape == SynthShape::Banana) {
            length = o.size.width;
        }
        const float s = length / static_cast<float>(std::max(sprite.cols, sprite.rows));
        o.size = {static_cast<float>(sprite.cols) * s, static_cast<float>(sprite.rows) * s};
        o.shape = SynthShape::Sprite;
        o.sprite = sprite;
        ++changed;
    }
    return changed;
}

}  // namespace fruitfinder
