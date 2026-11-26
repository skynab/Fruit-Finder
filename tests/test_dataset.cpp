#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <sstream>

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "fruitfinder/detection/synthetic_dataset.hpp"
#include "test_utils.hpp"

using namespace fruitfinder;
namespace fs = std::filesystem;

namespace {

DatasetOptions smallOptions() {
    DatasetOptions o;
    o.count = 12;
    o.val_fraction = 0.25;
    o.size = {192, 160};
    o.max_fruit = 6;
    o.seed = 7;
    return o;
}

std::string readFile(const fs::path& p) {
    std::ifstream in(p);
    std::stringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

}  // namespace

TEST(SyntheticDataset, ScenesAreDeterministicAndReasonable) {
    const DatasetOptions o = smallOptions();
    cv::RNG a(42), b(42);
    for (int i = 0; i < 20; ++i) {
        const SynthScene sa = randomTrainingScene(a, o, i % 2 == 0);
        const SynthScene sb = randomTrainingScene(b, o, i % 2 == 0);
        ASSERT_EQ(sa.objects.size(), sb.objects.size());
        EXPECT_LE(static_cast<int>(sa.objects.size()), o.max_fruit);
        EXPECT_EQ(sa.format, i % 2 == 0 ? PixelFormat::Mono8 : PixelFormat::BGR8);
        for (size_t k = 0; k < sa.objects.size(); ++k) {
            const SynthObject& obj = sa.objects[k];
            EXPECT_EQ(obj.label, sb.objects[k].label);
            EXPECT_EQ(obj.position, sb.objects[k].position);
            EXPECT_TRUE(parseFruitClass(obj.label).has_value()) << obj.label;
            EXPECT_GE(std::min(obj.size.width, obj.size.height), 7.f);
            EXPECT_LE(std::max(obj.size.width, obj.size.height), 0.9f * 160.f);
        }
    }
}

TEST(SyntheticDataset, SamplesHaveLabelsInsideTheImage) {
    const DatasetOptions o = smallOptions();
    cv::RNG rng(3);
    int labelled = 0;
    for (int i = 0; i < 10; ++i) {
        const bool mono = i % 2 == 0;
        const SynthScene scene = randomTrainingScene(rng, o, mono);
        const TrainingSample s = renderTrainingSample(scene, rng, o);
        ASSERT_FALSE(s.image.empty());
        EXPECT_EQ(s.image.size(), o.size);
        EXPECT_EQ(s.image.channels(), mono ? 1 : 3);
        EXPECT_LE(s.boxes.size(), scene.objects.size());
        const cv::Rect2f frame(0, 0, static_cast<float>(o.size.width), static_cast<float>(o.size.height));
        for (const auto& [cls, box] : s.boxes) {
            EXPECT_NE(cls, FruitClass::Unknown);
            EXPECT_FLOAT_EQ((box & frame).area(), box.area());
            EXPECT_GE(box.width, 4.f);
        }
        labelled += static_cast<int>(s.boxes.size());
    }
    EXPECT_GT(labelled, 10);
}

TEST(SyntheticDataset, WritesCocoLayoutDeterministically) {
    test::TempDir tmp;
    const DatasetOptions o = smallOptions();
    const auto stats = generateSyntheticDataset(tmp.path() / "a", o);
    ASSERT_TRUE(stats.has_value());
    EXPECT_EQ(stats->train_images, 9);
    EXPECT_EQ(stats->val_images, 3);
    EXPECT_GT(stats->objects, 0);

    const fs::path ann = tmp.path() / "a" / "annotations" / "instances_train2017.json";
    ASSERT_TRUE(fs::exists(ann));
    ASSERT_TRUE(fs::exists(tmp.path() / "a" / "annotations" / "instances_val2017.json"));
    ASSERT_TRUE(fs::exists(tmp.path() / "a" / "dataset.yaml"));

    // Valid JSON with the expected structure (OpenCV's FileStorage reads JSON too).
    cv::FileStorage fsr(ann.string(), cv::FileStorage::READ | cv::FileStorage::FORMAT_JSON);
    ASSERT_TRUE(fsr.isOpened());
    const cv::FileNode images = fsr["images"];
    const cv::FileNode annotations = fsr["annotations"];
    const cv::FileNode categories = fsr["categories"];
    ASSERT_EQ(images.size(), 9u);
    ASSERT_EQ(categories.size(), 10u);
    EXPECT_EQ(static_cast<std::string>(categories[0]["name"]), "banana");
    EXPECT_EQ(static_cast<std::string>(categories[9]["name"]), "pear");
    for (const auto& img : images) {
        const fs::path file = tmp.path() / "a" / "train2017" / static_cast<std::string>(img["file_name"]);
        EXPECT_TRUE(fs::exists(file)) << file;
    }
    const cv::Mat first = cv::imread((tmp.path() / "a" / "train2017" / "000001.jpg").string());
    EXPECT_EQ(first.size(), o.size);
    for (const auto& a : annotations) {
        const int cat = static_cast<int>(a["category_id"]);
        EXPECT_GE(cat, 1);
        EXPECT_LE(cat, 10);
        const cv::FileNode b = a["bbox"];
        ASSERT_EQ(b.size(), 4u);
        EXPECT_GE(static_cast<double>(b[0]), 0.0);
        EXPECT_GE(static_cast<double>(b[1]), 0.0);
        EXPECT_LE(static_cast<double>(b[0]) + static_cast<double>(b[2]), o.size.width + 0.01);
        EXPECT_LE(static_cast<double>(b[1]) + static_cast<double>(b[3]), o.size.height + 0.01);
    }

    // Same seed, same dataset.
    ASSERT_TRUE(generateSyntheticDataset(tmp.path() / "b", o).has_value());
    EXPECT_EQ(readFile(ann), readFile(tmp.path() / "b" / "annotations" / "instances_train2017.json"));
}

TEST(SyntheticDataset, PastesCutoutsOnBackgroundPhotos) {
    test::TempDir tmp;
    // One apple cutout and one background photo.
    fs::create_directories(tmp.path() / "cut" / "apple");
    cv::Mat cut(30, 30, CV_8UC4, cv::Scalar(0, 0, 0, 0));
    cv::circle(cut, {15, 15}, 13, cv::Scalar(20, 30, 200, 255), cv::FILLED);
    ASSERT_TRUE(cv::imwrite((tmp.path() / "cut" / "apple" / "a.png").string(), cut));
    fs::create_directories(tmp.path() / "bg");
    cv::Mat bg(300, 400, CV_8UC3, cv::Scalar(10, 140, 60));
    ASSERT_TRUE(cv::imwrite((tmp.path() / "bg" / "table.jpg").string(), bg));

    DatasetOptions o = smallOptions();
    o.cutouts = tmp.path() / "cut";
    o.backgrounds = tmp.path() / "bg";
    const auto assets = loadDatasetAssets(o);
    ASSERT_TRUE(assets.has_value());
    ASSERT_TRUE(assets->cutouts.has_value());
    EXPECT_EQ(assets->backgrounds.size(), 1u);

    cv::RNG rng(5);
    int sprites = 0, apples = 0;
    for (int i = 0; i < 20; ++i) {
        const SynthScene s = randomTrainingScene(rng, o, false, &*assets);
        ASSERT_EQ(s.background_image.size(), o.size);
        // The background is the photo (green), not a drawn one.
        const cv::Vec3b px = s.background_image.at<cv::Vec3b>(5, 5);
        EXPECT_NEAR(px[1], 140, 10);
        for (const auto& obj : s.objects) {
            if (obj.label == "apple") {
                ++apples;
                EXPECT_EQ(obj.shape, SynthShape::Sprite);
                EXPECT_FALSE(obj.sprite.empty());
                EXPECT_NEAR(obj.size.width, obj.size.height, 0.01);  // photo's aspect kept
                EXPECT_LE(obj.size.width, 2.f * 30.f + 0.01f);       // at most 2x upscaled
                sprites += obj.shape == SynthShape::Sprite;
            } else {
                EXPECT_NE(obj.shape, SynthShape::Sprite);  // no cutouts for other classes
            }
        }
        const TrainingSample t = renderTrainingSample(s, rng, o);
        EXPECT_FALSE(t.image.empty());
    }
    EXPECT_GT(apples, 0);
    EXPECT_EQ(sprites, apples);

    DatasetOptions bad = o;
    bad.cutouts = tmp.path() / "nowhere";  // a named but missing folder is an error
    EXPECT_FALSE(loadDatasetAssets(bad).has_value());
    EXPECT_FALSE(generateSyntheticDataset(tmp.path() / "out", bad).has_value());
}
