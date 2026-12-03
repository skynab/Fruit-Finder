#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <sstream>

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "fruitfinder/detection/footage_dataset.hpp"
#include "fruitfinder/detection/synthetic_dataset.hpp"
#include "fruitfinder/io/label_truth.hpp"
#include "fruitfinder/io/recording.hpp"
#include "fruitfinder/sources/opencv_sources.hpp"
#include "fruitfinder/sources/replay_source.hpp"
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

void writeText(const fs::path& p, const std::string& text) {
    fs::create_directories(p.parent_path());
    std::ofstream f(p, std::ios::binary);
    f << text;
}

/// A raw Mono8 recording, 160x120, of 10 frames with ids 500-504 and 506-510 (505 was
/// dropped). Frame k (0-based position) is filled with grey level 10 * (k + 1).
fs::path writeMonoRecording(const fs::path& dir) {
    Recorder rec;
    RecordingInfo info{{160, 120}, PixelFormat::Mono8, 240.0, "test camera"};
    EXPECT_TRUE(rec.open(dir, info));
    const uint64_t ids[] = {500, 501, 502, 503, 504, 506, 507, 508, 509, 510};
    for (int k = 0; k < 10; ++k) {
        Frame f;
        f.id = ids[k];
        f.t_ns = static_cast<int64_t>(ids[k]) * 4'166'667;
        f.format = PixelFormat::Mono8;
        f.image = cv::Mat(120, 160, CV_8UC1, cv::Scalar(10 * (k + 1)));
        EXPECT_TRUE(rec.write(f));
    }
    rec.close();
    return dir;
}

/// CVAT MOT 1.1 labels for writeMonoRecording: labelled frames 2-9 (ids 501-509).
fs::path writeMotLabels(const fs::path& dir) {
    writeText(dir / "gt" / "labels.txt", "apple\nbanana\norange\nlemon\nperson\n");
    writeText(dir / "gt" / "gt.txt",
              "2,1,10,10,30,30,1,1,1.0\n"     // id 501: apple
              "2,9,50,50,20,20,1,5,1.0\n"     // id 501: a person, not a fruit
              "4,2,100,80,80,60,1,2,0.0\n"    // id 503: occluded banana, partly off-image
              "5,3,20,30,25,25,1,3,1.0\n"     // id 504: orange
              "7,3,24,30,25,25,1,3,1.0\n"     // id 507: orange
              "9,4,60,40,20,15,1,4,1.0\n");   // id 509: lemon (ids 502, 506, 508: no fruit)
    return dir;
}

struct Coco {
    std::vector<std::string> files;
    std::vector<int> image_ids, ann_image_ids, categories;
    std::vector<cv::Rect2f> boxes;
};

Coco readCoco(const fs::path& json) {
    Coco c;
    cv::FileStorage fsr(json.string(), cv::FileStorage::READ | cv::FileStorage::FORMAT_JSON);
    EXPECT_TRUE(fsr.isOpened()) << json;
    for (const auto& img : fsr["images"]) {
        c.files.push_back(static_cast<std::string>(img["file_name"]));
        c.image_ids.push_back(static_cast<int>(img["id"]));
    }
    for (const auto& a : fsr["annotations"]) {
        c.ann_image_ids.push_back(static_cast<int>(a["image_id"]));
        c.categories.push_back(static_cast<int>(a["category_id"]));
        const cv::FileNode b = a["bbox"];
        c.boxes.emplace_back(static_cast<float>(b[0]), static_cast<float>(b[1]),
                             static_cast<float>(b[2]), static_cast<float>(b[3]));
    }
    EXPECT_EQ(fsr["categories"].size(), 10u);
    return c;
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

TEST(FootageDataset, WritesLabelledGreyFramesAsCoco) {
    test::TempDir tmp;
    ReplaySource replay(writeMonoRecording(tmp.path() / "rec"));
    ASSERT_TRUE(replay.open());
    const auto labels = LabelTruth::load(writeMotLabels(tmp.path() / "labels"), replay.frameIds());
    ASSERT_TRUE(labels.has_value());

    FootageDatasetOptions o;
    o.val_fraction = 0.25;  // 8 labelled frames: the last 2 go to val
    o.preview = 1;
    const fs::path out = tmp.path() / "out";
    const auto stats = writeFootageDataset(replay, *labels, replay.frameIds(), out, o);
    ASSERT_TRUE(stats.has_value());
    EXPECT_EQ(stats->train_images, 6);
    EXPECT_EQ(stats->val_images, 2);
    EXPECT_EQ(stats->empty_images, 3);  // ids 502, 506, 508: the scene without fruit
    EXPECT_EQ(stats->objects, 5);
    EXPECT_EQ(stats->skipped_boxes, 1);  // the person
    EXPECT_EQ(stats->per_class[static_cast<size_t>(FruitClass::Orange)], 2);

    const Coco train = readCoco(out / "annotations" / "instances_train2017.json");
    const Coco val = readCoco(out / "annotations" / "instances_val2017.json");
    EXPECT_EQ(train.files, (std::vector<std::string>{"00000501.png", "00000502.png", "00000503.png",
                                                     "00000504.png", "00000506.png", "00000507.png"}));
    EXPECT_EQ(val.files, (std::vector<std::string>{"00000508.png", "00000509.png"}));
    EXPECT_EQ(val.image_ids, (std::vector<int>{7, 8}));  // unique across both splits
    // apple, banana, orange, orange in train; lemon in val.
    EXPECT_EQ(train.categories, (std::vector<int>{2, 1, 3, 3}));
    EXPECT_EQ(train.ann_image_ids, (std::vector<int>{1, 3, 4, 6}));
    EXPECT_EQ(train.boxes[0], cv::Rect2f(10, 10, 30, 30));
    EXPECT_EQ(train.boxes[1], cv::Rect2f(100, 80, 60, 40));  // clipped; kept though occluded
    EXPECT_EQ(val.categories, (std::vector<int>{4}));

    // Grey frames stay one-channel, pixel for pixel (PNG), and are the right frames.
    const cv::Mat img = cv::imread((out / "train2017" / "00000503.png").string(), cv::IMREAD_UNCHANGED);
    ASSERT_FALSE(img.empty());
    EXPECT_EQ(img.type(), CV_8UC1);
    EXPECT_EQ(img.size(), cv::Size(160, 120));
    EXPECT_EQ(img.at<uint8_t>(5, 5), 40);  // position 3
    EXPECT_FALSE(fs::exists(out / "train2017" / "00000500.png"));  // before the labels
    EXPECT_FALSE(fs::exists(out / "val2017" / "00000510.png"));    // after them
    EXPECT_TRUE(fs::exists(out / "preview" / "00000501.png"));
    EXPECT_TRUE(fs::exists(out / "dataset.yaml"));
}

TEST(FootageDataset, ThinsFramesAndDropsEmptyOnes) {
    test::TempDir tmp;
    ReplaySource replay(writeMonoRecording(tmp.path() / "rec"));
    ASSERT_TRUE(replay.open());
    const auto labels = LabelTruth::load(writeMotLabels(tmp.path() / "labels"), replay.frameIds());
    ASSERT_TRUE(labels.has_value());

    FootageDatasetOptions o;
    o.every = 2;  // labelled frames 0, 2, 4, 6: ids 501, 503, 506, 508
    o.keep_empty = false;  // 506 and 508 have no fruit
    o.name_prefix = "clip1_";
    const fs::path out = tmp.path() / "out";
    const auto stats = writeFootageDataset(replay, *labels, replay.frameIds(), out, o);
    ASSERT_TRUE(stats.has_value());
    EXPECT_EQ(stats->train_images, 2);
    EXPECT_EQ(stats->val_images, 0);
    EXPECT_EQ(stats->empty_images, 0);
    const Coco train = readCoco(out / "annotations" / "instances_train2017.json");
    EXPECT_EQ(train.files, (std::vector<std::string>{"clip1_00000501.png", "clip1_00000503.png"}));
    EXPECT_TRUE(readCoco(out / "annotations" / "instances_val2017.json").files.empty());
}

TEST(FootageDataset, ConvertsColourImageFoldersToGrey) {
    test::TempDir tmp;
    fs::create_directories(tmp.path() / "frames");
    for (int i = 0; i < 4; ++i) {
        const cv::Mat img(60, 80, CV_8UC3, cv::Scalar(0, 0, 200));  // red
        ASSERT_TRUE(cv::imwrite((tmp.path() / "frames" / cv::format("f%d.png", i)).string(), img));
    }
    // Ground-truth CSV: frame = position in the folder (0-based).
    writeText(tmp.path() / "truth.csv", "frame,label,x,y,w,h\n1,Strawberry,5,5,10,12\n2,pear,30,20,10,15\n");
    ImageSequenceSource src(tmp.path() / "frames", 30.0);
    ASSERT_TRUE(src.open());
    const auto labels = LabelTruth::load(tmp.path() / "truth.csv");
    ASSERT_TRUE(labels.has_value());

    FootageDatasetOptions o;
    o.mono = true;
    const fs::path out = tmp.path() / "out";
    const auto stats = writeFootageDataset(src, *labels, {}, out, o);
    ASSERT_TRUE(stats.has_value());
    EXPECT_EQ(stats->train_images, 2);
    EXPECT_EQ(stats->per_class[static_cast<size_t>(FruitClass::Strawberry)], 1);
    EXPECT_EQ(stats->per_class[static_cast<size_t>(FruitClass::Pear)], 1);
    const cv::Mat img = cv::imread((out / "train2017" / "00000001.png").string(), cv::IMREAD_UNCHANGED);
    ASSERT_FALSE(img.empty());
    EXPECT_EQ(img.type(), CV_8UC1);
}

TEST(FootageDataset, FailsWhenLabelsDoNotMatchTheFootage) {
    test::TempDir tmp;
    ReplaySource replay(writeMonoRecording(tmp.path() / "rec"));
    ASSERT_TRUE(replay.open());
    writeText(tmp.path() / "truth.csv", "frame,label,x,y,w,h\n9000,apple,5,5,10,10\n");
    const auto labels = LabelTruth::load(tmp.path() / "truth.csv");
    ASSERT_TRUE(labels.has_value());
    EXPECT_FALSE(writeFootageDataset(replay, *labels, replay.frameIds(), tmp.path() / "out", {})
                     .has_value());
}
