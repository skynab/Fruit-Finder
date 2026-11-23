#include <gtest/gtest.h>

#include <cmath>
#include <filesystem>
#include <system_error>

#include <opencv2/core.hpp>

#include "fruitfinder/detection/dnn_detector.hpp"
#include "fruitfinder/sources/synthetic_source.hpp"

using namespace fruitfinder;
namespace fs = std::filesystem;

namespace {
const fs::path kSourceDir = FRUIT_SOURCE_DIR;
}  // namespace

TEST(Letterbox, TopLeftAndCentered) {
    const cv::Mat src(100, 200, CV_8UC3, cv::Scalar(10, 20, 30));
    cv::Mat dst;
    LetterboxInfo info = letterbox(src, {64, 64}, false, 114, dst);
    EXPECT_EQ(dst.size(), cv::Size(64, 64));
    EXPECT_FLOAT_EQ(info.scale, 0.32f);
    EXPECT_EQ(info.offset, cv::Point2f(0, 0));
    EXPECT_EQ(dst.at<cv::Vec3b>(10, 10), cv::Vec3b(10, 20, 30));   // image
    EXPECT_EQ(dst.at<cv::Vec3b>(60, 10), cv::Vec3b(114, 114, 114)); // padding below

    info = letterbox(src, {64, 64}, true, 114, dst);
    EXPECT_EQ(info.offset, cv::Point2f(0, 16));
    EXPECT_EQ(dst.at<cv::Vec3b>(5, 10), cv::Vec3b(114, 114, 114));  // padding above

    const cv::Rect2f original(50, 20, 40, 30);
    const cv::Rect2f in_input(original.x * info.scale + info.offset.x,
                              original.y * info.scale + info.offset.y,
                              original.width * info.scale, original.height * info.scale);
    const cv::Rect2f back = unletterbox(in_input, info);
    EXPECT_NEAR(back.x, original.x, 1e-3);
    EXPECT_NEAR(back.y, original.y, 1e-3);
    EXPECT_NEAR(back.width, original.width, 1e-3);
    EXPECT_NEAR(back.height, original.height, 1e-3);
}

TEST(DecodeYoloX, AlreadyDecodedOutputs) {
    // 3 classes: rows = [cx, cy, w, h, obj, c0, c1, c2]
    float data[] = {100, 50, 20, 10, 0.9f, 0.1f, 0.8f, 0.2f,  //
                    10,  10, 5,  5,  0.1f, 0.9f, 0.0f, 0.0f};
    const cv::Mat pred(2, 8, CV_32F, data);
    const auto out = decodeYoloX(pred, {640, 640}, true, 0.3f);
    ASSERT_EQ(out.size(), 1u);
    EXPECT_EQ(out[0].class_id, 1);
    EXPECT_NEAR(out[0].score, 0.72f, 1e-5);
    EXPECT_NEAR(out[0].box.x, 90.f, 1e-4);
    EXPECT_NEAR(out[0].box.y, 45.f, 1e-4);
    EXPECT_NEAR(out[0].box.width, 20.f, 1e-4);
}

TEST(DecodeYoloX, RawGridOutputs) {
    // 64x64 input: 8x8 (stride 8) + 4x4 (stride 16) + 2x2 (stride 32) = 84 anchors.
    cv::Mat pred = cv::Mat::zeros(84, 6, CV_32F);  // 1 class
    const int row = 64 + 1 * 4 + 2;                // stride 16, gy = 1, gx = 2
    float* p = pred.ptr<float>(row);
    p[0] = 0.5f;
    p[1] = 0.5f;
    p[2] = std::log(2.f);
    p[3] = 0.f;
    p[4] = 0.9f;
    p[5] = 1.0f;
    const auto out = decodeYoloX(pred, {64, 64}, false, 0.5f);
    ASSERT_EQ(out.size(), 1u);
    EXPECT_NEAR(out[0].box.x, 24.f, 1e-4);   // cx 40 - w/2 16
    EXPECT_NEAR(out[0].box.y, 16.f, 1e-4);   // cy 24 - h/2 8
    EXPECT_NEAR(out[0].box.width, 32.f, 1e-4);
    EXPECT_NEAR(out[0].box.height, 16.f, 1e-4);
}

TEST(DecodeYoloX, RejectsWrongAnchorCount) {
    const cv::Mat pred = cv::Mat::ones(50, 6, CV_32F);
    EXPECT_TRUE(decodeYoloX(pred, {64, 64}, false, 0.1f).empty());
}

TEST(DnnConfig, LoadsShippedModelConfigs) {
    for (const char* name : {"yolox_s_coco.yaml", "yolox_nano_coco.yaml"}) {
        SCOPED_TRACE(name);
        const auto cfg = loadDnnConfig(kSourceDir / "config" / "models" / name);
        ASSERT_TRUE(cfg.has_value());
        EXPECT_EQ(cfg->arch, "yolox");
        EXPECT_EQ(cfg->class_names.size(), 80u);
        EXPECT_EQ(cfg->class_names[46], "banana");
        EXPECT_EQ(cfg->class_names[47], "apple");
        EXPECT_EQ(cfg->class_names[49], "orange");
        EXPECT_EQ(cfg->model.parent_path().filename(), "models");
    }
}

TEST(DnnConfig, LoadsCustomFruitModelConfigs) {
    for (const char* name : {"fruit_yolox_s.yaml", "fruit_yolox_tiny.yaml"}) {
        SCOPED_TRACE(name);
        const auto cfg = loadDnnConfig(kSourceDir / "config" / "models" / name);
        ASSERT_TRUE(cfg.has_value());
        ASSERT_EQ(cfg->class_names.size(), static_cast<size_t>(kFruitClassCount));
        // Model class index i must be FruitClass i (matches the training category ids).
        for (int i = 0; i < kFruitClassCount; ++i) {
            EXPECT_EQ(parseFruitClass(cfg->class_names[static_cast<size_t>(i)]),
                      static_cast<FruitClass>(i));
        }
    }
}

// Runs only when the model has been downloaded (cmake -P tools/download_models.cmake).
TEST(DnnDetector, RunsYoloXNanoIfPresent) {
    auto cfg = loadDnnConfig(kSourceDir / "config" / "models" / "yolox_nano_coco.yaml");
    ASSERT_TRUE(cfg.has_value());
    std::error_code ec;
    if (!fs::exists(cfg->model, ec)) {
        GTEST_SKIP() << "Model not downloaded: " << cfg->model;
    }
    DnnDetector detector(*cfg);
    ASSERT_TRUE(detector.load());

    SyntheticSource src(defaultScene());
    ASSERT_TRUE(src.open());
    Frame f;
    ASSERT_TRUE(src.read(f));
    const auto dets = detector.detect(f);
    const cv::Rect2f image(0, 0, static_cast<float>(f.image.cols),
                           static_cast<float>(f.image.rows));
    for (const auto& d : dets) {
        EXPECT_NE(d.cls, FruitClass::Unknown);  // fruit_only
        EXPECT_GE(d.score, cfg->score_threshold);
        EXPECT_FLOAT_EQ((d.box & image).area(), d.box.area());
    }

    // Grayscale input is accepted too.
    Frame mono = f;
    convertImage(f.image, PixelFormat::Mono8, mono.image);
    mono.format = PixelFormat::Mono8;
    (void)detector.detect(mono);
}
