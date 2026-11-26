#pragma once

#include <filesystem>
#include <optional>
#include <string>
#include <vector>

#include <opencv2/dnn.hpp>

#include "fruitfinder/detection/detection.hpp"

namespace fruitfinder {

/// Settings for a neural-network detector (ONNX model run through OpenCV DNN).
///
/// Only permissively licensed models belong here (the project ships commercially). The
/// defaults match the official YOLOX releases (Apache-2.0).
struct DnnConfig {
    std::filesystem::path model;          ///< .onnx file
    std::string arch = "yolox";           ///< output layout; only "yolox" for now
    cv::Size input_size{640, 640};
    std::vector<std::string> class_names; ///< model class index -> name (default: COCO-80)
    float score_threshold = 0.3f;
    float nms_threshold = 0.45f;
    bool fruit_only = true;               ///< drop classes that are not fruit
    std::string backend = "cpu";          ///< cpu | cuda (needs an OpenCV build with CUDA)

    // Pre/post-processing (YOLOX defaults)
    bool letterbox_center = false;        ///< YOLOX pads at the bottom/right
    double pad_value = 114.0;
    double input_scale = 1.0;             ///< pixel scale (YOLOX: raw 0..255)
    bool swap_rb = false;                 ///< YOLOX expects BGR
    bool outputs_decoded = false;         ///< official YOLOX exports output raw grid offsets
};

/// Load a model description from YAML. Relative model paths are resolved against the
/// YAML file's folder. Returns nullopt (and logs) on error.
[[nodiscard]] std::optional<DnnConfig> loadDnnConfig(const std::filesystem::path& path);

/// The 80 COCO class names in model index order.
[[nodiscard]] const std::vector<std::string>& cocoClassNames();

/// How an image was fitted into the network input.
struct LetterboxInfo {
    float scale = 1.f;       ///< input pixels per source pixel
    cv::Point2f offset;      ///< top-left padding, input pixels
};

/// Resize @p src to fit @p target keeping aspect ratio, padding with @p pad.
LetterboxInfo letterbox(const cv::Mat& src, cv::Size target, bool center, double pad,
                        cv::Mat& dst);

/// Map a box from network-input coordinates back to source-image coordinates.
[[nodiscard]] cv::Rect2f unletterbox(const cv::Rect2f& box, const LetterboxInfo& info);

/// A detection in network-input pixels, before class mapping.
struct RawDetection {
    cv::Rect2f box;
    int class_id = -1;
    float score = 0.f;
};

/// Decode a YOLOX output matrix (rows = anchors, cols = 4 box + 1 objectness + classes).
/// With @p decoded = false, box values are grid offsets (official exports) and are mapped
/// with strides 8/16/32 over @p input; otherwise they are already pixels.
[[nodiscard]] std::vector<RawDetection> decodeYoloX(const cv::Mat& pred, cv::Size input,
                                                    bool decoded, float score_threshold);

class DnnDetector final : public IDetector {
public:
    explicit DnnDetector(DnnConfig config) : cfg_(std::move(config)) {}

    /// Load the network. Must succeed before detect().
    bool load();

    std::vector<Detection> detect(const Frame& frame) override;
    /// Same at network input size @p input (multiples of 32; YOLOX exports run at any size),
    /// e.g. small crops at a small size, which costs roughly in proportion to its area. Each
    /// size gets its own loaded copy of the network: OpenCV re-plans a network whenever its
    /// input shape changes, which costs more than a small inference, so use a few fixed sizes.
    std::vector<Detection> detect(const Frame& frame, cv::Size input);
    /// Grayscale frames are expanded to 3 channels, so every format is accepted (COCO
    /// models are trained on colour, so expect lower accuracy on grayscale).
    [[nodiscard]] bool supports(PixelFormat) const override { return true; }
    [[nodiscard]] std::string name() const override;

    [[nodiscard]] const DnnConfig& config() const { return cfg_; }

    /// Score below which raw outputs are discarded (the config's score_threshold).
    void setScoreThreshold(float score) { cfg_.score_threshold = score; }

private:
    DnnConfig cfg_;
    cv::dnn::Net net_;
    std::vector<std::pair<cv::Size, cv::dnn::Net>> sized_nets_;  ///< other input sizes
    [[nodiscard]] cv::dnn::Net* netFor(cv::Size input);
    [[nodiscard]] cv::dnn::Net readNet() const;
    cv::Mat bgr_, input_, blob_;
    bool shape_warned_ = false;
};

}  // namespace fruitfinder
