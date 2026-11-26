#include "filter_controls.hpp"

#include <algorithm>
#include <cmath>

#include <opencv2/core.hpp>

#include "fruitfinder/core/log.hpp"

namespace fruitfinder {

namespace {

constexpr const char* kFruit = "Fruit";
constexpr const char* kMax = "Max fruit";
constexpr const char* kConf = "Min conf %";
constexpr const char* kMono = "Mono";

int confPercent(float score) { return static_cast<int>(std::lround(score * 100.f)); }

}  // namespace

void addFilterSliders(Viewer& viewer, const DetectionFilter& filter) {
    viewer.addSlider(kFruit, kFruitClassCount, fruitChoiceToIndex(filter.only()));
    viewer.addSlider(kMax, kMaxFruitSlider, std::min(filter.maxCount(), kMaxFruitSlider));
    viewer.addSlider(kConf, 100, confPercent(filter.minScore()));
}

TrackFilter syncFilterSliders(Viewer& viewer, DetectionFilter& filter) {
    if (const int fruit = viewer.slider(kFruit); fruit >= 0) {
        const auto only = fruitChoiceFromIndex(fruit);
        if (only != filter.only()) {
            filter.setOnly(only);
        }
    }
    // A --max_fruit above the slider's range stays as given until the slider is moved.
    if (const int max = viewer.slider(kMax);
        max >= 0 && max != std::min(filter.maxCount(), kMaxFruitSlider)) {
        filter.setMaxCount(max);
    }
    if (const int conf = viewer.slider(kConf); conf >= 0 && conf != confPercent(filter.minScore())) {
        filter.setMinScore(static_cast<float>(conf) / 100.f);
    }
    return {filter.only(), filter.maxCount()};
}

void cycleFruit(Viewer& viewer, DetectionFilter& filter) {
    const int next = (fruitChoiceToIndex(filter.only()) + 1) % (kFruitClassCount + 1);
    filter.setOnly(fruitChoiceFromIndex(next));
    viewer.setSlider(kFruit, next);
    logInfo(std::string("Tracking ") +
            (next == 0 ? "all fruit" : toString(*fruitChoiceFromIndex(next))));
}

std::string filterDescription(const DetectionFilter& filter) {
    const auto only = filter.only();
    return cv::format("%s, min conf %d%%, ", only ? toString(*only) : "all fruit",
                      confPercent(filter.minScore())) +
           (filter.maxCount() > 0 ? cv::format("at most %d", filter.maxCount())
                                  : std::string("no limit"));
}

void addMonoSlider(Viewer& viewer, bool mono) { viewer.addSlider(kMono, 1, mono ? 1 : 0); }

std::optional<bool> monoRequest(const Viewer& viewer, bool mono, bool key_pressed) {
    if (key_pressed) {
        return !mono;
    }
    if (const int v = viewer.slider(kMono); v >= 0 && (v == 1) != mono) {
        return v == 1;
    }
    return std::nullopt;
}

bool applyMonoRequest(Viewer& viewer, bool& mono, std::optional<bool> want, bool recording,
                      const IDetector* detector) {
    if (!want || *want == mono) {
        return false;
    }
    if (recording) {
        logWarn("Stop recording before switching mono: a recording keeps one pixel format");
        viewer.setSlider(kMono, mono ? 1 : 0);
        return false;
    }
    mono = *want;
    viewer.setSlider(kMono, mono ? 1 : 0);
    logInfo(mono ? "Mono on: detecting and tracking on 8-bit grayscale, like an OptiTrack camera"
                 : "Mono off: back to the source's colour frames");
    if (mono && detector && !detector->supports(PixelFormat::Mono8)) {
        logWarn(detector->name() + " needs colour frames and finds nothing on grayscale; add "
                "--mono_detector=dnn:config/models/fruit_yolox_tiny.yaml (grayscale-trained, "
                "see training/README.md)");
    }
    return true;
}

MotionGatedDetector* findMotionGate(IDetector* detector) {
    if (auto* f = dynamic_cast<DetectionFilter*>(detector)) {
        detector = &f->inner();
    }
    return dynamic_cast<MotionGatedDetector*>(detector);
}

std::string motionStatus(const MotionGatedDetector::Stats& s) {
    std::string out = s.full_frame ? cv::format("%d moving, full frame", s.blobs)
                      : s.crops > 0 ? cv::format("%d moving, %d crop%s (%.0f%%)", s.blobs,
                                                 s.crops, s.crops == 1 ? "" : "s",
                                                 100.0 * s.cost)
                                    : std::string("nothing moving");
    if (s.dropped > 0) {
        out += cv::format(", %d static dropped", s.dropped);
    }
    if (s.unnamed > 0) {
        out += cv::format(", %d unnamed", s.unnamed);
    }
    return out;
}

std::string motionSummary(const MotionGatedDetector::Totals& t) {
    if (t.frames == 0) {
        return "Motion gate: no frames";
    }
    const auto pct = [&](int64_t n) { return 100.0 * static_cast<double>(n) / static_cast<double>(t.frames); };
    return cv::format("Motion gate: %lld frames: %.0f%% crops, %.0f%% full frame, %.0f%% nothing "
                      "moving; network work %.0f%% of a full-frame pass per frame; %lld "
                      "detections on static things dropped",
                      static_cast<long long>(t.frames), pct(t.cropped), pct(t.full), pct(t.idle),
                      100.0 * t.cost / static_cast<double>(t.frames),
                      static_cast<long long>(t.dropped)) +
           (t.unnamed > 0 ? cv::format("; %lld blobs reported without a class",
                                       static_cast<long long>(t.unnamed))
                          : std::string());
}

std::string filterStatus(const DetectionFilter& filter, size_t shown) {
    const auto only = filter.only();
    std::string s = cv::format("%zu %s", shown, only ? toString(*only) : "fruit");
    if (filter.maxCount() > 0) {
        s += cv::format(" (max %d)", filter.maxCount());
    }
    return s + cv::format(" | conf >= %d%%", confPercent(filter.minScore()));
}

}  // namespace fruitfinder
