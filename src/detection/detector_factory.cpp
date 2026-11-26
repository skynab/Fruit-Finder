#include "fruitfinder/detection/detector_factory.hpp"

#include <filesystem>
#include <string>

#include "fruitfinder/core/log.hpp"
#include "fruitfinder/detection/background_detector.hpp"
#include "fruitfinder/detection/classical_detector.hpp"
#include "fruitfinder/detection/dnn_detector.hpp"
#include "fruitfinder/detection/motion_gated_detector.hpp"

namespace fs = std::filesystem;

namespace fruitfinder {

namespace {

bool endsWith(std::string_view s, std::string_view suffix) {
    return s.size() >= suffix.size() && s.substr(s.size() - suffix.size()) == suffix;
}

DetectorPtr makeDnn(DnnConfig cfg, bool& ok) {
    auto det = std::make_unique<DnnDetector>(std::move(cfg));
    if (!det->load()) {
        ok = false;
        return nullptr;
    }
    ok = true;
    return det;
}

}  // namespace

DetectorPtr makeDetector(std::string_view spec, const FruitCatalog& catalog, bool& ok) {
    ok = true;
    if (spec.empty() || spec == "none") {
        return nullptr;
    }
    if (spec == "classical") {
        return std::make_unique<ClassicalDetector>(catalog);
    }
    if (spec.rfind("motion:", 0) == 0) {
        DetectorPtr inner = makeDetector(spec.substr(7), catalog, ok);
        if (!ok) {
            return nullptr;
        }
        if (!inner) {
            logError("--detector=motion:SPEC needs a detector after 'motion:' (e.g. "
                     "motion:dnn:config/models/yolox_s_coco.yaml)");
            ok = false;
            return nullptr;
        }
        return std::make_unique<MotionGatedDetector>(std::move(inner));
    }
    if (spec == "background") {
        return std::make_unique<BackgroundDetector>(BackgroundDetector::Options{}, catalog);
    }
    std::string_view path = spec;
    if (spec.rfind("dnn:", 0) == 0) {
        path = spec.substr(4);
    }
    if (endsWith(path, ".onnx")) {
        DnnConfig cfg;
        cfg.model = fs::path(std::string(path));
        cfg.class_names = cocoClassNames();
        return makeDnn(std::move(cfg), ok);
    }
    if (endsWith(path, ".yaml") || endsWith(path, ".yml") || endsWith(path, ".json")) {
        auto cfg = loadDnnConfig(fs::path(std::string(path)));
        if (!cfg) {
            ok = false;
            return nullptr;
        }
        return makeDnn(std::move(*cfg), ok);
    }
    logError("Unknown detector '" + std::string(spec) +
             "' (use none, classical, background, dnn:MODEL.yaml, MODEL.onnx or motion:SPEC)");
    ok = false;
    return nullptr;
}

}  // namespace fruitfinder
