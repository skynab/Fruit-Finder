#include <gtest/gtest.h>

#include <algorithm>
#include <vector>

#include <opencv2/core.hpp>

#include "fruitfinder/detection/classical_detector.hpp"
#include "fruitfinder/detection/detector_factory.hpp"
#include "fruitfinder/detection/motion_gated_detector.hpp"
#include "fruitfinder/sources/synthetic_source.hpp"

using namespace fruitfinder;

namespace {

SynthScene scene(std::vector<SynthObject> objects, int width = 480, int height = 320) {
    SynthScene s;
    s.width = width;
    s.height = height;
    s.fps = 100;
    s.format = PixelFormat::BGR8;
    s.background = {80, 85, 90};
    s.background_texture = 0.4;
    s.noise_sigma = 2.0;
    s.objects = std::move(objects);
    return s;
}

SynthObject apple(cv::Point2f pos, cv::Point2f vel, float size = 40.f) {
    SynthObject o;
    o.label = "apple";
    o.size = {size, size};
    o.color = {40, 40, 190};
    o.position = pos;
    o.velocity = vel;
    return o;
}

/// Classical colour detector that records the size of every image it is given.
class Recording final : public IDetector {
public:
    std::vector<Detection> detect(const Frame& f) override {
        sizes.push_back(f.image.size());
        return inner.detect(f);
    }
    [[nodiscard]] bool supports(PixelFormat p) const override { return inner.supports(p); }
    [[nodiscard]] std::string name() const override { return "recording"; }

    ClassicalDetector inner{defaultFruitCatalog()};
    std::vector<cv::Size> sizes;
};

}  // namespace

TEST(MotionGate, CropWindowIsTwiceTheBlobAndStaysInTheFrame) {
    const cv::Size frame(640, 480);
    auto w = MotionGatedDetector::cropWindows({{300, 200, 40, 30}}, frame, 2.f, 32);
    ASSERT_EQ(w.size(), 1u);
    EXPECT_EQ(w[0], cv::Rect(280, 175, 80, 80));  // centred, 2 x the longer side

    w = MotionGatedDetector::cropWindows({{5, 5, 20, 20}}, frame, 2.f, 96);  // corner, minimum size
    ASSERT_EQ(w.size(), 1u);
    EXPECT_EQ(w[0], cv::Rect(0, 0, 96, 96));

    w = MotionGatedDetector::cropWindows({{600, 440, 30, 30}}, frame, 2.f, 32);  // far corner
    ASSERT_EQ(w.size(), 1u);
    EXPECT_EQ(w[0], cv::Rect(580, 420, 60, 60));

    w = MotionGatedDetector::cropWindows({{0, 0, 400, 400}}, frame, 2.f, 32);  // bigger than the frame
    ASSERT_EQ(w.size(), 1u);
    EXPECT_EQ(w[0], cv::Rect(0, 0, 640, 480));
}

TEST(MotionGate, NetSizesAreAFewFixedSquares) {
    const cv::Size model(640, 640), frame(960, 540);  // full-frame pass scale: 2/3
    using M = MotionGatedDetector;
    EXPECT_EQ(M::netSize({100, 100}, frame, model, 128), cv::Size(128, 128));  // small: own res
    EXPECT_EQ(M::netSize({180, 120}, frame, model, 128), cv::Size(128, 128));  // 180 x 2/3 = 120
    EXPECT_EQ(M::netSize({270, 270}, frame, model, 128), cv::Size(192, 192));  // 180
    EXPECT_EQ(M::netSize({500, 300}, frame, model, 128), cv::Size(384, 384));  // 333
    EXPECT_EQ(M::netSize({800, 540}, frame, model, 128), model);               // 533
    const cv::Size tiny(416, 416);  // full-frame pass scale 0.43
    EXPECT_EQ(M::netSize({300, 300}, frame, tiny, 128), cv::Size(192, 192));  // 130
    EXPECT_EQ(M::netSize({500, 500}, frame, tiny, 128), cv::Size(256, 256));  // 217
    EXPECT_EQ(M::netSize({960, 540}, frame, tiny, 128), tiny);                // 416
}

TEST(MotionGate, OverlappingWindowsMerge) {
    const cv::Size frame(640, 480);
    // a and b overlap; their union then overlaps c; d is far away.
    auto w = MotionGatedDetector::cropWindows(
        {{100, 100, 20, 20}, {130, 100, 20, 20}, {160, 100, 20, 20}, {500, 400, 20, 20}}, frame,
        2.f, 32);
    ASSERT_EQ(w.size(), 2u);
    EXPECT_EQ(w[0], cv::Rect(90, 90, 100, 40));
    EXPECT_EQ(w[1], cv::Rect(490, 390, 40, 40));
}

TEST(MotionGate, LooksOnlyWhereThingsMoveAndDropsStillOnes) {
    // A still apple (learned as background) and a moving one. Alone, the colour detector
    // finds both; behind the motion gate only the moving one, from small crops.
    const SynthScene s = scene({apple({80, 80}, {0, 0}), apple({60, 220}, {150, 0})});
    auto rec = std::make_unique<Recording>();
    Recording* r = rec.get();
    MotionGatedDetector gate(std::move(rec));
    ClassicalDetector plain(defaultFruitCatalog());

    SyntheticSource src(s);
    ASSERT_TRUE(src.open());
    Frame f;
    int frames = 0, one_moving = 0, crop_frames = 0, plain_two = 0;
    for (int i = 0; i < 150 && src.read(f); ++i) {
        r->sizes.clear();
        const auto dets = gate.detect(f);
        if (i == 0) {
            // No background yet: the whole frame, unfiltered.
            EXPECT_TRUE(gate.lastStats().full_frame);
            ASSERT_EQ(r->sizes.size(), 1u);
            EXPECT_EQ(r->sizes[0], cv::Size(s.width, s.height));
        }
        if (!gate.background().ready()) {
            continue;
        }
        ++frames;
        plain_two += plain.detect(f).size() == 2 ? 1 : 0;
        const auto st = gate.lastStats();
        if (!st.full_frame && st.crops == 1 && r->sizes.size() == 1 &&
            r->sizes[0].width <= 140 && r->sizes[0].height <= 140) {  // ~3 x the apple
            ++crop_frames;
        }
        if (dets.size() == 1 && dets[0].box.y > 150.f) {
            ++one_moving;
        }
    }
    ASSERT_GT(frames, 40);
    EXPECT_GE(plain_two, frames * 9 / 10);  // the scene really has two detectable apples
    EXPECT_GE(one_moving, frames * 9 / 10);
    EXPECT_GE(crop_frames, frames * 9 / 10);
}

TEST(MotionGate, NothingMovingMeansNoDetectorRun) {
    const SynthScene s = scene({apple({80, 80}, {0, 0})});
    auto rec = std::make_unique<Recording>();
    Recording* r = rec.get();
    MotionGatedDetector gate(std::move(rec));
    SyntheticSource src(s);
    ASSERT_TRUE(src.open());
    Frame f;
    for (int i = 0; i < 150 && src.read(f); ++i) {
        (void)gate.detect(f);
    }
    ASSERT_TRUE(gate.background().ready());
    r->sizes.clear();
    ASSERT_TRUE(src.read(f));
    EXPECT_TRUE(gate.detect(f).empty());
    EXPECT_TRUE(r->sizes.empty());
    EXPECT_FALSE(gate.lastStats().full_frame);
    EXPECT_EQ(gate.lastStats().crops, 0);
    const auto t = gate.totals();
    EXPECT_EQ(t.frames, 151);
    EXPECT_GT(t.idle, 100);  // after the warm-up nothing moves
}

TEST(MotionGate, FactorySpec) {
    bool ok = false;
    auto det = makeDetector("motion:classical", defaultFruitCatalog(), ok);
    ASSERT_TRUE(ok);
    ASSERT_NE(dynamic_cast<MotionGatedDetector*>(det.get()), nullptr);
    EXPECT_EQ(det->name(), "motion + classical");
    det = makeDetector("motion:none", defaultFruitCatalog(), ok);
    EXPECT_FALSE(ok);
}

TEST(MotionGate, CoversNeedsHalfOfTheSmallerBox) {
    const cv::Rect2f blob(100, 100, 100, 50);  // two fruit side by side, merged
    EXPECT_TRUE(MotionGatedDetector::covers({100, 100, 50, 50}, blob));   // left fruit
    EXPECT_TRUE(MotionGatedDetector::covers({150, 100, 50, 50}, blob));   // right fruit
    EXPECT_TRUE(MotionGatedDetector::covers({90, 90, 120, 70}, blob));    // a bigger box
    EXPECT_FALSE(MotionGatedDetector::covers({180, 100, 50, 50}, blob));  // 40 % overlap
    EXPECT_FALSE(MotionGatedDetector::covers({300, 100, 50, 50}, blob));
}

TEST(MotionGate, KeepBlobsReportsUnnamedMoversAsUnknown) {
    // A moving apple (the colour detector names it) and a moving grey ball (it cannot).
    SynthObject ball = apple({60, 240}, {-120, 0});
    ball.label = "ball";
    ball.color = {170, 170, 170};
    const SynthScene s = scene({apple({60, 80}, {150, 0}), ball});
    MotionGatedDetector::Options o;
    o.keep_blobs = true;
    MotionGatedDetector keep(std::make_unique<ClassicalDetector>(defaultFruitCatalog()), o);
    MotionGatedDetector gate(std::make_unique<ClassicalDetector>(defaultFruitCatalog()));
    SyntheticSource src(s);
    ASSERT_TRUE(src.open());
    Frame f;
    int frames = 0, both = 0, gate_apple_only = 0;
    for (int i = 0; i < 150 && src.read(f); ++i) {
        const auto k = keep.detect(f);
        const auto g = gate.detect(f);
        if (!keep.background().ready()) {
            continue;
        }
        ++frames;
        const auto has = [&](const std::vector<Detection>& d, FruitClass c, bool top) {
            return std::any_of(d.begin(), d.end(), [&](const Detection& x) {
                return x.cls == c && (x.box.y < 160.f) == top;
            });
        };
        // The ball, where it really is, comes out unnamed. (Early on there may also be a
        // fading "ghost" blob where it stood while the background was learned.)
        const cv::Rect2f ball_box = src.groundTruth()[1].box;
        const bool ball_unknown = std::any_of(k.begin(), k.end(), [&](const Detection& x) {
            return x.cls == FruitClass::Unknown && iou(x.box, ball_box) > 0.5f;
        });
        if (has(k, FruitClass::Apple, true) && ball_unknown) {
            ++both;
        }
        if (g.size() == 1 && has(g, FruitClass::Apple, true)) {
            ++gate_apple_only;
        }
    }
    ASSERT_GT(frames, 40);
    EXPECT_GE(both, frames * 9 / 10);
    EXPECT_GE(gate_apple_only, frames * 9 / 10);  // without keep_blobs the ball is dropped
    EXPECT_GT(keep.totals().unnamed, 40);
}

TEST(MotionGate, BlobsFactorySpec) {
    bool ok = false;
    auto det = makeDetector("blobs:classical", defaultFruitCatalog(), ok);
    ASSERT_TRUE(ok);
    auto* gate = dynamic_cast<MotionGatedDetector*>(det.get());
    ASSERT_NE(gate, nullptr);
    EXPECT_TRUE(gate->options().keep_blobs);
    EXPECT_EQ(det->name(), "blobs + classical");
    det = makeDetector("blobs:none", defaultFruitCatalog(), ok);
    EXPECT_FALSE(ok);
}
