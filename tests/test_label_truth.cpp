#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>

#include "fruitfinder/detection/eval.hpp"
#include "fruitfinder/io/label_truth.hpp"
#include "fruitfinder/sources/synthetic_source.hpp"
#include "fruitfinder/tracking/track_eval.hpp"
#include "test_utils.hpp"

using namespace fruitfinder;
namespace fs = std::filesystem;

namespace {

void writeFile(const fs::path& p, const std::string& text) {
    fs::create_directories(p.parent_path());
    std::ofstream f(p, std::ios::binary);
    f << text;
}

}  // namespace

TEST(LabelTruth, ReadsCvatMotExport) {
    test::TempDir tmp;
    // CVAT "MOT 1.1": frame (1-based), track, x, y, w, h, not_ignored, class, visibility.
    writeFile(tmp.path() / "gt" / "labels.txt", "Apple\nbanana\nperson\n");
    writeFile(tmp.path() / "gt" / "gt.txt",
              "2,1,10,20,30,40,1,1,1.0\n"
              "2,2,100,20,60,20,1,2,1.0\n"
              "3,1,12,20,30,40,1,1,1.0\n"
              "3,3,200,50,40,90,1,3,1.0\n"   // person: not a fruit, skipped by the evaluators
              "5,1,16,20,30,40,1,1,0.0\n"    // occluded
              "5,2,108,20,60,20,0,2,1.0\n"); // not_ignored = 0
    const auto t = LabelTruth::load(tmp.path());  // the unzipped export folder
    ASSERT_TRUE(t.has_value());
    EXPECT_EQ(t->boxes(), 6u);
    // Without a frame-id table, frame n of the labels is position (= id) n - 1.
    EXPECT_EQ(t->firstId(), 1u);
    EXPECT_EQ(t->lastId(), 4u);
    EXPECT_FALSE(t->at(0).has_value());  // before the labelled range: not scored
    EXPECT_FALSE(t->at(5).has_value());  // after it
    const auto f1 = t->at(1);
    ASSERT_TRUE(f1.has_value());
    ASSERT_EQ(f1->size(), 2u);
    EXPECT_EQ((*f1)[0].label, "apple");  // names are lower-cased
    EXPECT_EQ((*f1)[0].object_id, 1);
    EXPECT_EQ((*f1)[0].box, cv::Rect2f(10, 20, 30, 40));
    EXPECT_EQ((*f1)[1].label, "banana");
    const auto f3 = t->at(3);  // inside the range, no rows: a frame without fruit
    ASSERT_TRUE(f3.has_value());
    EXPECT_TRUE(f3->empty());

    const auto truth4 = truthFromSynthetic(*t->at(4), {640, 480});
    ASSERT_EQ(truth4.size(), 2u);
    EXPECT_TRUE(truth4[0].ignore);  // occluded
    EXPECT_TRUE(truth4[1].ignore);  // not_ignored = 0
    EXPECT_EQ(truthFromSynthetic(*t->at(2), {640, 480}).size(), 1u);  // person dropped
}

TEST(LabelTruth, MapsLabelledFramesToRecordedIds) {
    test::TempDir tmp;
    writeFile(tmp.path() / "labels.txt", "orange\n");
    writeFile(tmp.path() / "gt.txt", "1,7,0,0,10,10,1,1,1\n3,7,4,0,10,10,1,1,1\n");
    // A recording started mid-stream: positions 0, 1, 2 hold frame ids 500, 501, 503.
    const auto t = LabelTruth::load(tmp.path() / "gt.txt", {500, 501, 503});
    ASSERT_TRUE(t.has_value());
    EXPECT_EQ(t->at(500)->size(), 1u);
    EXPECT_TRUE(t->at(501)->empty());
    EXPECT_FLOAT_EQ((*t->at(503))[0].box.x, 4.f);
    EXPECT_FALSE(t->at(0).has_value());
}

TEST(LabelTruth, RejectsBadFiles) {
    test::TempDir tmp;
    writeFile(tmp.path() / "a" / "gt.txt", "1,1,0,0,10,10,1,1,1\n");  // no labels.txt
    EXPECT_FALSE(LabelTruth::load(tmp.path() / "a" / "gt.txt").has_value());
    writeFile(tmp.path() / "b" / "labels.txt", "apple\n");
    writeFile(tmp.path() / "b" / "gt.txt", "1,1,0,0,10,10,1,2,1\n");  // class 2 of 1
    EXPECT_FALSE(LabelTruth::load(tmp.path() / "b" / "gt.txt").has_value());
    writeFile(tmp.path() / "c.csv", "frame,label,x,y,w\n0,apple,1,2,3\n");  // no h
    EXPECT_FALSE(LabelTruth::load(tmp.path() / "c.csv").has_value());
    EXPECT_FALSE(LabelTruth::load(tmp.path() / "missing.csv").has_value());
    EXPECT_FALSE(LabelTruth::load(tmp.path()).has_value());  // folder without gt.txt
}

TEST(LabelTruth, SyntheticGroundTruthCsvRoundTrips) {
    // The CSV that --ground_truth writes, read back as labels, scores like the scene itself.
    test::TempDir tmp;
    const fs::path csv = tmp.path() / "gt.csv";
    SynthScene scene = defaultScene();
    scene.frames = 12;
    std::vector<std::vector<GroundTruth>> live;
    {
        SyntheticSource src(scene, csv);
        ASSERT_TRUE(src.open());
        Frame f;
        while (src.read(f)) {
            live.push_back(src.groundTruth());
        }
    }
    const auto t = LabelTruth::load(csv);
    ASSERT_TRUE(t.has_value());
    EXPECT_EQ(t->firstId(), 0u);
    EXPECT_EQ(t->lastId(), 11u);
    EXPECT_FALSE(t->at(12).has_value());
    const cv::Size image(scene.width, scene.height);
    for (size_t i = 0; i < live.size(); ++i) {
        const auto read = t->at(i);
        ASSERT_TRUE(read.has_value());
        ASSERT_EQ(read->size(), live[i].size());
        for (size_t k = 0; k < live[i].size(); ++k) {
            EXPECT_EQ((*read)[k].label, live[i][k].label);
            EXPECT_EQ((*read)[k].object_id, live[i][k].object_id);
            EXPECT_NEAR((*read)[k].box.x, live[i][k].box.x, 0.01);
            EXPECT_NEAR((*read)[k].box.width, live[i][k].box.width, 0.01);
            EXPECT_NEAR((*read)[k].visible, live[i][k].visible, 0.001);
        }
        // Tracking truth (whole boxes, ignore flags) is the same either way.
        const auto a = trackingTruthFromSynthetic(live[i], image);
        const auto b = trackingTruthFromSynthetic(*read, image);
        ASSERT_EQ(a.size(), b.size());
        for (size_t k = 0; k < a.size(); ++k) {
            EXPECT_EQ(a[k].id, b[k].id);
            EXPECT_EQ(a[k].ignore, b[k].ignore);
            EXPECT_NEAR(a[k].box.x, b[k].box.x, 0.01);
        }
    }
}
