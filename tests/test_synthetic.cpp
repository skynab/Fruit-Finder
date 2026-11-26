#include <gtest/gtest.h>

#include <cmath>
#include <fstream>

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "fruitfinder/sources/cutouts.hpp"
#include "fruitfinder/sources/synthetic_source.hpp"
#include "test_utils.hpp"

using namespace fruitfinder;

namespace {

SynthScene oneObjectScene(SynthMotion motion, double fps = 30.0) {
    SynthScene s;
    s.width = 320;
    s.height = 240;
    s.fps = fps;
    s.frames = 0;
    SynthObject o;
    o.label = "apple";
    o.size = {20, 20};
    o.motion = motion;
    o.position = {100, 100};
    o.velocity = {50, 0};
    s.objects.push_back(o);
    return s;
}

double maxAbsDiff(const cv::Mat& a, const cv::Mat& b) {
    double mx = 0;
    cv::Mat diff;
    cv::absdiff(a, b, diff);
    cv::minMaxLoc(diff.reshape(1), nullptr, &mx);
    return mx;
}

}  // namespace

TEST(ReflectInto, BouncesBetweenWalls) {
    EXPECT_DOUBLE_EQ(reflectInto(5, 0, 10), 5);
    EXPECT_DOUBLE_EQ(reflectInto(12, 0, 10), 8);   // bounced off 10
    EXPECT_DOUBLE_EQ(reflectInto(-3, 0, 10), 3);   // bounced off 0
    EXPECT_DOUBLE_EQ(reflectInto(25, 0, 10), 5);   // 0->10->0->5
    EXPECT_DOUBLE_EQ(reflectInto(7, 4, 4), 4);     // degenerate range
}

TEST(SynthMotion, LinearMovesAtConstantVelocity) {
    const SynthScene s = oneObjectScene(SynthMotion::Linear);
    const auto p = objectPosition(s.objects[0], 1.0, {s.width, s.height});
    EXPECT_NEAR(p.x, 150.f, 1e-3);
    EXPECT_NEAR(p.y, 100.f, 1e-3);
}

TEST(SynthMotion, LinearStaysInsideFrame) {
    SynthScene s = oneObjectScene(SynthMotion::Linear);
    s.objects[0].velocity = {733, -511};
    for (int i = 0; i < 1000; ++i) {
        const auto p = objectPosition(s.objects[0], i * 0.0137, {s.width, s.height});
        EXPECT_GE(p.x, 10.f - 1e-3f);
        EXPECT_LE(p.x, s.width - 10.f + 1e-3f);
        EXPECT_GE(p.y, 10.f - 1e-3f);
        EXPECT_LE(p.y, s.height - 10.f + 1e-3f);
    }
}

TEST(SynthMotion, CircleKeepsRadius) {
    SynthScene s = oneObjectScene(SynthMotion::Circle);
    s.objects[0].radius = 40;
    for (double t = 0; t < 5; t += 0.1) {
        const auto p = objectPosition(s.objects[0], t, {s.width, s.height});
        EXPECT_NEAR(std::hypot(p.x - 100.f, p.y - 100.f), 40.f, 1e-3);
    }
}

TEST(SynthMotion, BallisticNeverGoesBelowFloorAndBounces) {
    SynthScene s = oneObjectScene(SynthMotion::Ballistic);
    s.objects[0].velocity = {0, -200};
    s.objects[0].gravity = 800;
    const float floor_y = s.height - 10.f;
    float max_y = 0.f;
    float min_y_late = 1e9f;
    for (double t = 0; t < 10; t += 0.001) {
        const auto p = objectPosition(s.objects[0], t, {s.width, s.height});
        EXPECT_LE(p.y, floor_y + 1e-2f);
        max_y = std::max(max_y, p.y);
        if (t > 5) min_y_late = std::min(min_y_late, p.y);
    }
    EXPECT_NEAR(max_y, floor_y, 0.5f);  // reaches the floor
    EXPECT_LT(min_y_late, floor_y - 50.f);  // still bouncing (elastic) later on
}

TEST(SyntheticSource, TimestampsFollowFps) {
    SyntheticSource src(oneObjectScene(SynthMotion::Linear, 500.0));
    ASSERT_TRUE(src.open());
    Frame f;
    for (int i = 0; i < 10; ++i) {
        ASSERT_TRUE(src.read(f));
        EXPECT_EQ(f.id, static_cast<uint64_t>(i));
        EXPECT_EQ(f.t_ns, static_cast<int64_t>(i) * 2'000'000);
    }
}

TEST(SyntheticSource, StopsAfterFrameCount) {
    SynthScene s = oneObjectScene(SynthMotion::Linear);
    s.frames = 3;
    SyntheticSource src(s);
    ASSERT_TRUE(src.open());
    EXPECT_EQ(src.frameCount(), 3);
    Frame f;
    EXPECT_TRUE(src.read(f));
    EXPECT_TRUE(src.read(f));
    EXPECT_TRUE(src.read(f));
    EXPECT_FALSE(src.read(f));
}

TEST(SyntheticSource, DeterministicIncludingAfterSeek) {
    SynthScene s = defaultScene();
    s.noise_sigma = 5.0;
    SyntheticSource a(s);
    SyntheticSource b(s);
    ASSERT_TRUE(a.open());
    ASSERT_TRUE(b.open());
    Frame fa, fb;
    for (int i = 0; i < 6; ++i) {
        ASSERT_TRUE(a.read(fa));
    }
    ASSERT_TRUE(b.seek(5));
    ASSERT_TRUE(b.read(fb));
    EXPECT_EQ(fa.id, fb.id);
    EXPECT_EQ(maxAbsDiff(fa.image, fb.image), 0.0);
}

TEST(SyntheticSource, FramesAreIndependentBuffers) {
    SyntheticSource src(defaultScene());
    ASSERT_TRUE(src.open());
    Frame f1, f2;
    ASSERT_TRUE(src.read(f1));
    const cv::Mat keep = f1.image;
    const cv::Mat copy = f1.image.clone();
    ASSERT_TRUE(src.read(f2));
    EXPECT_EQ(maxAbsDiff(keep, copy), 0.0);  // reading again did not overwrite frame 1
}

TEST(SyntheticSource, GroundTruthIsSameAtAnyFrameRate) {
    SynthScene slow = defaultScene();
    SynthScene fast = defaultScene();
    slow.fps = 30;
    fast.fps = 600;  // 20x the rate: frame 20k at 600 fps == frame k at 30 fps
    SyntheticSource a(slow);
    SyntheticSource b(fast);
    ASSERT_TRUE(a.open());
    ASSERT_TRUE(b.open());
    ASSERT_TRUE(a.seek(7));
    ASSERT_TRUE(b.seek(140));
    Frame f;
    ASSERT_TRUE(a.read(f));
    ASSERT_TRUE(b.read(f));
    ASSERT_EQ(a.groundTruth().size(), b.groundTruth().size());
    for (size_t i = 0; i < a.groundTruth().size(); ++i) {
        EXPECT_NEAR(a.groundTruth()[i].center.x, b.groundTruth()[i].center.x, 1e-3);
        EXPECT_NEAR(a.groundTruth()[i].center.y, b.groundTruth()[i].center.y, 1e-3);
    }
}

TEST(SyntheticSource, GroundTruthBoxMatchesDrawnPixels) {
    SynthScene s = oneObjectScene(SynthMotion::Linear);
    s.background = cv::Scalar::all(0);
    s.objects[0].color = {0, 0, 255};
    s.objects[0].size = {40, 24};
    s.objects[0].angle_deg = 30;
    SyntheticSource src(s);
    ASSERT_TRUE(src.open());
    Frame f;
    ASSERT_TRUE(src.read(f));
    cv::Mat ch[3];
    cv::split(f.image, ch);
    const cv::Rect drawn = cv::boundingRect(ch[2] > 0);
    const cv::Rect2f truth = src.groundTruth()[0].box;
    EXPECT_NEAR(drawn.x, truth.x, 2.0);
    EXPECT_NEAR(drawn.y, truth.y, 2.0);
    EXPECT_NEAR(drawn.width, truth.width, 3.0);
    EXPECT_NEAR(drawn.height, truth.height, 3.0);
}

TEST(SyntheticSource, VisibilityAccountsForOcclusionAndImageEdges) {
    SynthScene s;
    s.width = 300;
    s.height = 200;
    const auto add = [&](const char* label, cv::Point2f pos, cv::Size2f size) {
        SynthObject o;
        o.label = label;
        o.size = size;
        o.motion = SynthMotion::Circle;  // radius 0: stays exactly at `position`
        o.radius = 0.f;
        o.position = pos;
        s.objects.push_back(o);
    };
    add("apple", {100, 100}, {40, 40});     // right part behind the orange
    add("blueberry", {125, 100}, {10, 10}); // entirely behind the orange
    add("orange", {120, 100}, {40, 40});    // drawn later = in front
    add("lemon", {0, 150}, {40, 30});       // half off the left edge
    SyntheticSource src(s);
    ASSERT_TRUE(src.open());
    const auto gt = src.groundTruthAt(0.0);
    ASSERT_EQ(gt.size(), 4u);
    // Two r = 20 discs 20 px apart overlap by 39% of a disc; the visible part of the
    // apple spans x 80..110 (where the circles cross) and its full height.
    EXPECT_NEAR(gt[0].visible, 0.61, 0.03);
    EXPECT_NEAR(gt[0].visible_box.x, 80.f, 1.5);
    EXPECT_NEAR(gt[0].visible_box.width, 30.f, 2.0);
    EXPECT_NEAR(gt[0].visible_box.height, 40.f, 2.0);
    EXPECT_FLOAT_EQ(gt[1].visible, 0.f);
    EXPECT_TRUE(gt[1].visible_box.empty());
    EXPECT_FLOAT_EQ(gt[2].visible, 1.f);
    EXPECT_EQ(gt[2].visible_box, gt[2].box);
    EXPECT_NEAR(gt[3].visible, 0.5, 0.03);
    EXPECT_NEAR(gt[3].visible_box.x, 0.f, 0.5);
    EXPECT_NEAR(gt[3].visible_box.width, 20.f, 1.5);
}

TEST(SyntheticSource, MonoFormatAndMotionBlur) {
    SynthScene s = defaultScene();
    s.format = PixelFormat::Mono8;
    s.exposure_s = 0.01;
    SyntheticSource src(s);
    ASSERT_TRUE(src.open());
    Frame f;
    ASSERT_TRUE(src.read(f));
    EXPECT_EQ(f.format, PixelFormat::Mono8);
    EXPECT_EQ(f.image.type(), CV_8UC1);
    EXPECT_EQ(f.image.size(), cv::Size(s.width, s.height));
}

TEST(SyntheticSource, ClusterAndBananaHaveSensibleBoxes) {
    SyntheticSource src(defaultScene());
    ASSERT_TRUE(src.open());
    Frame f;
    ASSERT_TRUE(src.read(f));
    for (const auto& g : src.groundTruth()) {
        EXPECT_GT(g.box.width, 0.f) << g.label;
        EXPECT_GT(g.box.height, 0.f) << g.label;
        EXPECT_TRUE(g.box.contains(g.center)) << g.label;
    }
}

TEST(SyntheticSource, WritesGroundTruthCsv) {
    test::TempDir tmp;
    const auto csv = tmp.path() / "gt.csv";
    SynthScene s = defaultScene();
    s.frames = 4;
    {
        SyntheticSource src(s, csv);
        ASSERT_TRUE(src.open());
        Frame f;
        while (src.read(f)) {
        }
        src.close();
    }
    std::ifstream in(csv);
    std::string line;
    int rows = 0;
    std::getline(in, line);
    EXPECT_EQ(line.rfind("frame,t_ns,object_id", 0), 0u);
    while (std::getline(in, line)) {
        ++rows;
    }
    EXPECT_EQ(rows, 4 * static_cast<int>(s.objects.size()));
}

TEST(LoadScene, ParsesYaml) {
    test::TempDir tmp;
    const auto path = tmp.path() / "scene.yaml";
    {
        std::ofstream f(path);
        f << "%YAML:1.0\n---\n"
             "width: 800\nheight: 600\nfps: 240\nduration_s: 2.5\nformat: Mono8\n"
             "background: 30\nnoise_sigma: 1.5\n"
             "objects:\n"
             "  - label: banana\n    shape: banana\n    size: [120, 30]\n"
             "    color: [40, 220, 240]\n    motion: ballistic\n"
             "    position: [100, 300]\n    velocity: [200, -400]\n    gravity: 900\n"
             "  - label: orange\n    motion: circle\n    radius: 50\n";
    }
    const auto scene = loadScene(path);
    ASSERT_TRUE(scene.has_value());
    EXPECT_EQ(scene->width, 800);
    EXPECT_EQ(scene->fps, 240.0);
    EXPECT_EQ(scene->frames, 600);
    EXPECT_EQ(scene->format, PixelFormat::Mono8);
    EXPECT_EQ(scene->background, cv::Scalar(30, 30, 30));
    ASSERT_EQ(scene->objects.size(), 2u);
    EXPECT_EQ(scene->objects[0].shape, SynthShape::Banana);
    EXPECT_EQ(scene->objects[0].motion, SynthMotion::Ballistic);
    EXPECT_FLOAT_EQ(scene->objects[0].velocity.y, -400.f);
    EXPECT_EQ(scene->objects[1].motion, SynthMotion::Circle);
    EXPECT_FLOAT_EQ(scene->objects[1].radius, 50.f);
}

TEST(LoadScene, RejectsUnknownShape) {
    test::TempDir tmp;
    const auto path = tmp.path() / "bad.yaml";
    {
        std::ofstream f(path);
        f << "%YAML:1.0\n---\nobjects:\n  - shape: hexagon\n";
    }
    EXPECT_FALSE(loadScene(path).has_value());
}

// ---------------------------------------------------------------- photo cutouts (sprites)

namespace {

/// A 40x20 BGRA test cutout: an opaque red 30x14 ellipse on a transparent margin.
cv::Mat testCutout() {
    cv::Mat img(20, 40, CV_8UC4, cv::Scalar(0, 0, 0, 0));
    cv::ellipse(img, cv::RotatedRect({19.5f, 9.5f}, {30.f, 14.f}, 0.f), cv::Scalar(0, 0, 255, 255),
                cv::FILLED, cv::LINE_8);
    return img;
}

SynthObject spriteObject(cv::Point2f pos, cv::Size2f size, float angle_deg) {
    SynthObject o;
    o.label = "apple";
    o.shape = SynthShape::Sprite;
    o.sprite = testCutout();
    o.size = size;
    o.angle_deg = angle_deg;
    o.motion = SynthMotion::Circle;  // radius 0: stays at `position`
    o.radius = 0.f;
    o.position = pos;
    return o;
}

}  // namespace

TEST(SyntheticSource, SpriteBoxHugsTheOutlineNotTheImage) {
    SynthScene s;
    s.width = 320;
    s.height = 240;
    s.background = cv::Scalar::all(0);
    s.shadows = false;
    s.objects.push_back(spriteObject({160, 120}, {80, 40}, 30.f));  // drawn at 2x
    SyntheticSource src(s);
    ASSERT_TRUE(src.open());
    Frame f;
    ASSERT_TRUE(src.read(f));
    cv::Mat ch[3];
    cv::split(f.image, ch);
    const cv::Rect drawn = cv::boundingRect(ch[2] > 127);
    ASSERT_GT(drawn.area(), 0);
    const cv::Rect2f truth = src.groundTruth()[0].box;
    EXPECT_NEAR(drawn.x, truth.x, 2.0);
    EXPECT_NEAR(drawn.y, truth.y, 2.0);
    EXPECT_NEAR(drawn.width, truth.width, 3.0);
    EXPECT_NEAR(drawn.height, truth.height, 3.0);
    // The 60x28 ellipse rotated by 30 deg spans ~56 x ~43 px; the whole 80x40 image would
    // span ~89 x ~75.
    EXPECT_NEAR(truth.width, 56.0, 4.0);
    EXPECT_NEAR(truth.height, 43.0, 4.0);
    // Transparent pixels leave the background alone, opaque ones are the cutout's colour.
    EXPECT_EQ(f.image.at<cv::Vec3b>(120, 160), cv::Vec3b(0, 0, 255));
    EXPECT_EQ(f.image.at<cv::Vec3b>(10, 10), cv::Vec3b(0, 0, 0));
}

TEST(SyntheticSource, SpriteVisibilityUsesTheOutline) {
    SynthScene s;
    s.width = 300;
    s.height = 200;
    s.objects.push_back(spriteObject({100, 100}, {80, 40}, 0.f));
    s.objects.push_back(spriteObject({160, 100}, {80, 40}, 0.f));  // in front, overlaps
    s.objects.push_back(spriteObject({300, 150}, {80, 40}, 0.f));  // half off the right edge
    SyntheticSource src(s);
    ASSERT_TRUE(src.open());
    const auto gt = src.groundTruthAt(0.0);
    ASSERT_EQ(gt.size(), 3u);
    // Ellipses 60 px wide, centres 60 px apart: they just touch, so the back one is all
    // visible even though the cutout images (80 px wide) overlap.
    EXPECT_GT(gt[0].visible, 0.97f);
    EXPECT_FLOAT_EQ(gt[1].visible, 1.f);
    EXPECT_NEAR(gt[2].visible, 0.5, 0.04);
}

TEST(Cutouts, LibraryLoadsAndAppliesByLabel) {
    test::TempDir tmp;
    EXPECT_FALSE(CutoutLibrary::load(tmp.path() / "missing").has_value());
    EXPECT_FALSE(CutoutLibrary::load(tmp.path()).has_value());  // no cutouts yet
    std::filesystem::create_directories(tmp.path() / "apple");
    std::filesystem::create_directories(tmp.path() / "empty");
    ASSERT_TRUE(cv::imwrite((tmp.path() / "apple" / "a.png").string(), testCutout()));
    const auto lib = CutoutLibrary::load(tmp.path());
    ASSERT_TRUE(lib.has_value());
    EXPECT_TRUE(lib->has("apple"));
    EXPECT_FALSE(lib->has("empty"));
    EXPECT_EQ(lib->size(), 1u);
    const cv::Mat c = loadCutout(lib->files("apple")[0]);
    ASSERT_EQ(c.type(), CV_8UC4);
    EXPECT_EQ(c.size(), cv::Size(40, 20));

    SynthScene s = oneObjectScene(SynthMotion::Linear);
    s.objects[0].size = {60, 50};
    SynthObject banana;
    banana.label = "banana";
    banana.shape = SynthShape::Banana;
    s.objects.push_back(banana);
    EXPECT_EQ(applyCutouts(s, *lib), 1);
    EXPECT_EQ(s.objects[0].shape, SynthShape::Sprite);
    EXPECT_FLOAT_EQ(s.objects[0].size.width, 60.f);  // longest side kept, photo's aspect
    EXPECT_FLOAT_EQ(s.objects[0].size.height, 30.f);
    EXPECT_EQ(s.objects[1].shape, SynthShape::Banana);
    SyntheticSource src(s);
    ASSERT_TRUE(src.open());
    Frame f;
    EXPECT_TRUE(src.read(f));
}

TEST(LoadScene, CutoutsKeyDrawsPhotosAndMissingFolderOnlyWarns) {
    test::TempDir tmp;
    std::filesystem::create_directories(tmp.path() / "cut" / "orange");
    ASSERT_TRUE(cv::imwrite((tmp.path() / "cut" / "orange" / "o.png").string(), testCutout()));
    const auto write = [&](const char* name, const char* dir) {
        std::ofstream f(tmp.path() / name);
        f << "%YAML:1.0\n---\ncutouts: \"" << dir << "\"\nobjects:\n  - label: orange\n"
             "  - label: apple\n";
        return tmp.path() / name;
    };
    const auto scene = loadScene(write("a.yaml", "cut"));  // relative to the scene file
    ASSERT_TRUE(scene.has_value());
    EXPECT_EQ(scene->objects[0].shape, SynthShape::Sprite);
    EXPECT_EQ(scene->objects[1].shape, SynthShape::Ellipse);
    const auto fallback = loadScene(write("b.yaml", "nowhere"));
    ASSERT_TRUE(fallback.has_value());
    EXPECT_EQ(fallback->objects[0].shape, SynthShape::Ellipse);
}
