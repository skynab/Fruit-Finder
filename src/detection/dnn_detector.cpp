#include "fruitfinder/detection/dnn_detector.hpp"

#include <algorithm>
#include <cmath>
#include <system_error>

#include <opencv2/imgproc.hpp>

#include "fruitfinder/core/config_file.hpp"
#include "fruitfinder/core/log.hpp"

namespace fs = std::filesystem;

namespace fruitfinder {

const std::vector<std::string>& cocoClassNames() {
    static const std::vector<std::string> kNames = {
        "person",        "bicycle",      "car",           "motorcycle",    "airplane",
        "bus",           "train",        "truck",         "boat",          "traffic light",
        "fire hydrant",  "stop sign",    "parking meter", "bench",         "bird",
        "cat",           "dog",          "horse",         "sheep",         "cow",
        "elephant",      "bear",         "zebra",         "giraffe",       "backpack",
        "umbrella",      "handbag",      "tie",           "suitcase",      "frisbee",
        "skis",          "snowboard",    "sports ball",   "kite",          "baseball bat",
        "baseball glove", "skateboard",  "surfboard",     "tennis racket", "bottle",
        "wine glass",    "cup",          "fork",          "knife",         "spoon",
        "bowl",          "banana",       "apple",         "sandwich",      "orange",
        "broccoli",      "carrot",       "hot dog",       "pizza",         "donut",
        "cake",          "chair",        "couch",         "potted plant",  "bed",
        "dining table",  "toilet",       "tv",            "laptop",        "mouse",
        "remote",        "keyboard",     "cell phone",    "microwave",     "oven",
        "toaster",       "sink",         "refrigerator",  "book",          "clock",
        "vase",          "scissors",     "teddy bear",    "hair drier",    "toothbrush",
    };
    return kNames;
}

std::optional<DnnConfig> loadDnnConfig(const fs::path& path) {
    cv::FileStorage file;
    try {
        if (!openConfigFile(file, path)) {
            logError("Could not open model config " + path.string());
            return std::nullopt;
        }
    } catch (const cv::Exception& e) {
        logError("Could not parse model config " + path.string() + ": " + e.what());
        return std::nullopt;
    }
    const cv::FileNode root = file.root();
    const auto num = [&](const char* key, double def) {
        const cv::FileNode v = root[key];
        return v.empty() ? def : static_cast<double>(v);
    };
    const auto str = [&](const char* key, const std::string& def) {
        const cv::FileNode v = root[key];
        return v.empty() ? def : static_cast<std::string>(v);
    };

    DnnConfig cfg;
    const std::string model = str("model", "");
    if (model.empty()) {
        logError("Model config needs a 'model' path: " + path.string());
        return std::nullopt;
    }
    cfg.model = fs::path(model);
    if (cfg.model.is_relative()) {
        cfg.model = path.parent_path() / cfg.model;
    }
    cfg.model = cfg.model.lexically_normal();

    cfg.arch = str("arch", cfg.arch);
    if (cfg.arch != "yolox") {
        logError("Unsupported model arch '" + cfg.arch + "' (supported: yolox)");
        return std::nullopt;
    }
    cfg.input_size = {static_cast<int>(num("input_width", cfg.input_size.width)),
                      static_cast<int>(num("input_height", cfg.input_size.height))};
    cfg.score_threshold = static_cast<float>(num("score_threshold", cfg.score_threshold));
    cfg.nms_threshold = static_cast<float>(num("nms_threshold", cfg.nms_threshold));
    cfg.fruit_only = num("fruit_only", 1) != 0;
    cfg.backend = str("backend", cfg.backend);
    cfg.letterbox_center = num("letterbox_center", cfg.letterbox_center) != 0;
    cfg.pad_value = num("pad_value", cfg.pad_value);
    cfg.input_scale = num("input_scale", cfg.input_scale);
    cfg.swap_rb = num("swap_rb", cfg.swap_rb) != 0;
    cfg.outputs_decoded = num("outputs_decoded", cfg.outputs_decoded) != 0;

    const cv::FileNode names = root["class_names"];
    if (names.empty() || (names.isString() && static_cast<std::string>(names) == "coco")) {
        cfg.class_names = cocoClassNames();
    } else if (names.isSeq()) {
        for (const auto& n : names) {
            cfg.class_names.push_back(static_cast<std::string>(n));
        }
    } else {
        logError("class_names must be 'coco' or a list: " + path.string());
        return std::nullopt;
    }
    return cfg;
}

LetterboxInfo letterbox(const cv::Mat& src, cv::Size target, bool center, double pad,
                        cv::Mat& dst) {
    LetterboxInfo info;
    info.scale = std::min(static_cast<float>(target.width) / static_cast<float>(src.cols),
                          static_cast<float>(target.height) / static_cast<float>(src.rows));
    const cv::Size scaled(
        std::max(1, static_cast<int>(std::lround(static_cast<float>(src.cols) * info.scale))),
        std::max(1, static_cast<int>(std::lround(static_cast<float>(src.rows) * info.scale))));
    const int dx = center ? (target.width - scaled.width) / 2 : 0;
    const int dy = center ? (target.height - scaled.height) / 2 : 0;
    info.offset = {static_cast<float>(dx), static_cast<float>(dy)};

    dst.create(target, src.type());
    dst.setTo(cv::Scalar::all(pad));
    cv::Mat roi = dst(cv::Rect(dx, dy, scaled.width, scaled.height));
    if (scaled == src.size()) {
        src.copyTo(roi);
    } else {
        cv::resize(src, roi, scaled, 0, 0, cv::INTER_LINEAR);
    }
    return info;
}

cv::Rect2f unletterbox(const cv::Rect2f& box, const LetterboxInfo& info) {
    return {(box.x - info.offset.x) / info.scale, (box.y - info.offset.y) / info.scale,
            box.width / info.scale, box.height / info.scale};
}

std::vector<RawDetection> decodeYoloX(const cv::Mat& pred, cv::Size input, bool decoded,
                                      float score_threshold) {
    std::vector<RawDetection> out;
    if (pred.empty() || pred.type() != CV_32F || pred.cols < 6) {
        return out;
    }
    const int num_classes = pred.cols - 5;

    const auto emit = [&](const float* p, float cx, float cy, float w, float h) {
        const float obj = p[4];
        if (obj < score_threshold) {
            return;  // score = obj * cls <= obj
        }
        int best = 0;
        float best_score = p[5];
        for (int c = 1; c < num_classes; ++c) {
            if (p[5 + c] > best_score) {
                best_score = p[5 + c];
                best = c;
            }
        }
        const float score = obj * best_score;
        if (score < score_threshold) {
            return;
        }
        out.push_back({{cx - w / 2.f, cy - h / 2.f, w, h}, best, score});
    };

    if (decoded) {
        for (int r = 0; r < pred.rows; ++r) {
            const float* p = pred.ptr<float>(r);
            emit(p, p[0], p[1], p[2], p[3]);
        }
        return out;
    }

    // Raw outputs: anchors are laid out stride by stride, row-major within each grid.
    static constexpr int kStrides[] = {8, 16, 32};
    int expected = 0;
    for (int s : kStrides) {
        expected += (input.width / s) * (input.height / s);
    }
    if (expected != pred.rows) {
        logError(cv::format("YOLOX output has %d anchors but a %dx%d input implies %d; "
                            "check input_width/input_height or set outputs_decoded",
                            pred.rows, input.width, input.height, expected));
        return out;
    }
    int r = 0;
    for (int s : kStrides) {
        const int gw = input.width / s;
        const int gh = input.height / s;
        const auto fs_ = static_cast<float>(s);
        for (int gy = 0; gy < gh; ++gy) {
            for (int gx = 0; gx < gw; ++gx, ++r) {
                const float* p = pred.ptr<float>(r);
                if (p[4] < score_threshold) {
                    continue;
                }
                emit(p, (p[0] + static_cast<float>(gx)) * fs_,
                     (p[1] + static_cast<float>(gy)) * fs_, std::exp(p[2]) * fs_,
                     std::exp(p[3]) * fs_);
            }
        }
    }
    return out;
}

bool DnnDetector::load() {
    std::error_code ec;
    if (!fs::is_regular_file(cfg_.model, ec)) {
        logError("Model file not found: " + cfg_.model.string() +
                 " (download with: cmake -P tools/download_models.cmake)");
        return false;
    }
    if (cfg_.backend != "cpu" && cfg_.backend != "cuda") {
        logWarn("Unknown DNN backend '" + cfg_.backend + "', using cpu");
    }
    try {
        net_ = readNet();
    } catch (const cv::Exception& e) {
        logError("Could not load model " + cfg_.model.string() + ": " + e.what());
        return false;
    }
    if (net_.empty()) {
        logError("Could not load model " + cfg_.model.string());
        return false;
    }
    return true;
}

cv::dnn::Net DnnDetector::readNet() const {
    cv::dnn::Net net = cv::dnn::readNetFromONNX(cfg_.model.string());
    if (cfg_.backend == "cuda") {
        net.setPreferableBackend(cv::dnn::DNN_BACKEND_CUDA);
        net.setPreferableTarget(cv::dnn::DNN_TARGET_CUDA);
    } else {
        net.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
        net.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
    }
    return net;
}

cv::dnn::Net* DnnDetector::netFor(cv::Size input) {
    if (input == cfg_.input_size) {
        return &net_;
    }
    for (auto& [size, net] : sized_nets_) {
        if (size == input) {
            return &net;
        }
    }
    try {
        sized_nets_.emplace_back(input, readNet());
    } catch (const cv::Exception& e) {
        logError("Could not load model " + cfg_.model.string() + ": " + e.what());
        return nullptr;
    }
    return &sized_nets_.back().second;
}

std::string DnnDetector::name() const {
    return cv::format("dnn %s %dx%d", cfg_.model.filename().string().c_str(),
                      cfg_.input_size.width, cfg_.input_size.height);
}

std::vector<Detection> DnnDetector::detect(const Frame& frame) {
    return detect(frame, cfg_.input_size);
}

std::vector<Detection> DnnDetector::detect(const Frame& frame, cv::Size input) {
    std::vector<Detection> out;
    if (frame.image.empty() || net_.empty() || input.width <= 0 || input.height <= 0) {
        return out;
    }
    cv::dnn::Net* net = netFor(input);
    if (!net) {
        return out;
    }
    const cv::Mat* img = &frame.image;
    if (frame.image.channels() == 1) {
        cv::cvtColor(frame.image, bgr_, cv::COLOR_GRAY2BGR);
        img = &bgr_;
    }
    const LetterboxInfo lb =
        letterbox(*img, input, cfg_.letterbox_center, cfg_.pad_value, input_);
    cv::dnn::blobFromImage(input_, blob_, cfg_.input_scale, cv::Size(), cv::Scalar(),
                           cfg_.swap_rb, false, CV_32F);
    net->setInput(blob_);
    cv::Mat raw = net->forward();

    // Expect [1, anchors, 5 + classes].
    cv::Mat pred;
    if (raw.dims == 3 && raw.size[0] == 1) {
        pred = cv::Mat(raw.size[1], raw.size[2], CV_32F, raw.ptr<float>());
    } else if (raw.dims == 2) {
        pred = raw;
    }
    if (pred.empty() || pred.cols != 5 + static_cast<int>(cfg_.class_names.size())) {
        if (!shape_warned_) {
            logError(cv::format("Unexpected model output shape (dims=%d); expected "
                                "[1, N, %zu] for %zu classes",
                                raw.dims, 5 + cfg_.class_names.size(),
                                cfg_.class_names.size()));
            shape_warned_ = true;
        }
        return out;
    }

    const cv::Rect2f image_rect(0.f, 0.f, static_cast<float>(frame.image.cols),
                                static_cast<float>(frame.image.rows));
    for (const RawDetection& r :
         decodeYoloX(pred, input, cfg_.outputs_decoded, cfg_.score_threshold)) {
        const auto idx = static_cast<size_t>(r.class_id);
        const auto cls = idx < cfg_.class_names.size() ? parseFruitClass(cfg_.class_names[idx])
                                                       : std::nullopt;
        if (!cls && cfg_.fruit_only) {
            continue;
        }
        Detection d;
        d.box = unletterbox(r.box, lb) & image_rect;
        if (d.box.area() <= 0.f) {
            continue;
        }
        d.cls = cls.value_or(FruitClass::Unknown);
        d.score = r.score;
        d.t_ns = frame.t_ns;
        d.camera = frame.camera;
        out.push_back(d);
    }
    return nonMaxSuppression(std::move(out), cfg_.nms_threshold, /*class_agnostic=*/false);
}

}  // namespace fruitfinder
