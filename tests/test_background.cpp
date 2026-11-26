#include <gtest/gtest.h>

#include <vector>

#include <opencv2/core.hpp>

#include "fruitfinder/detection/background_detector.hpp"
#include "fruitfinder/detection/detector_factory.hpp"
#include "fruitfinder/detection/eval.hpp"
#include "fruitfinder/sources/synthetic_source.hpp"

using namespace fruitfinder;

namespace {

/// Textured, noisy, static background; @p objects move over it.
SynthScene scene(std::vector<SynthObject> objects, PixelFormat fmt = PixelFormat::Mono8,
                 int width = 320, int height = 240) {
    SynthScene s;
    s.width = width;
    s.height = height;
    s.fps = 100;
    s.format = fmt;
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

struct RunStats {
    int frames_after_warmup = 0;
    int frames_one_good_box = 0;  ///< exactly one detection, IoU >= 0.6 with the fruit
    int detections_after_warmup = 0;
};

/// Feeds @p frames frames of @p s to @p det; scores frames once the warm-up is complete.
RunStats run(BackgroundDetector& det, const SynthScene& s, int frames) {
    SyntheticSource src(s);
    EXPECT_TRUE(src.open());
    RunStats st;
    Frame f;
    for (int i = 0; i < frames && src.read(f); ++i) {
        const auto dets = det.detect(f);
        if (!det.ready()) {
            continue;
        }
        ++st.frames_after_warmup;
        st.detections_after_warmup += static_cast<int>(dets.size());
        const auto& gt = src.groundTruth();
        if (dets.size() == 1 && gt.size() == 1 && iou(dets[0].box, gt[0].box) >= 0.6f) {
            ++st.frames_one_good_box;
        }
    }
    return st;
}

}  // namespace

TEST(BackgroundDetector, FindsMovingFruitOnGreyWithoutGhosts) {
    // The apple is in view and moving from the first frame: the start-up median must not
    // keep it in the background (which would leave a ghost where it started).
    BackgroundDetector det;
    const RunStats st = run(det, scene({apple({50, 120}, {150, 0})}), 150);
    ASSERT_GT(st.frames_after_warmup, 40);
    EXPECT_GE(st.frames_one_good_box, st.frames_after_warmup * 95 / 100);
    EXPECT_EQ(st.detections_after_warmup, st.frames_after_warmup);  // nothing else
}

TEST(BackgroundDetector, WorksOnColourFrames) {
    BackgroundDetector det;
    const RunStats st = run(det, scene({apple({50, 120}, {150, 0})}, PixelFormat::BGR8), 150);
    ASSERT_GT(st.frames_after_warmup, 40);
    EXPECT_GE(st.frames_one_good_box, st.frames_after_warmup * 95 / 100);
}

TEST(BackgroundDetector, EmptySceneGivesNothing) {
    BackgroundDetector det;
    SyntheticSource src(scene({}));
    ASSERT_TRUE(src.open());
    Frame f;
    int total = 0;
    for (int i = 0; i < 200 && src.read(f); ++i) {
        total += static_cast<int>(det.detect(f).size());
    }
    EXPECT_TRUE(det.ready());
    EXPECT_EQ(total, 0);
    EXPECT_GE(det.threshold(), det.options().min_diff);
}

TEST(BackgroundDetector, LargeFramesAreShrunkAndBoxesScaledBack) {
    BackgroundDetector det;  // max_width 640: works at half resolution here
    SynthScene s = scene({apple({100, 400}, {400, 0}, 90.f)}, PixelFormat::Mono8, 1280, 960);
    const RunStats st = run(det, s, 150);
    ASSERT_GT(st.frames_after_warmup, 40);
    EXPECT_GE(st.frames_one_good_box, st.frames_after_warmup * 95 / 100);
}

TEST(BackgroundDetector, StillFruitIsPartOfTheBackground) {
    // Only things that move are found: a fruit lying still from the start is learned as
    // background, while a moving one next to it is reported.
    BackgroundDetector det;
    const RunStats st =
        run(det, scene({apple({60, 60}, {0, 0}), apple({50, 170}, {150, 0})}), 150);
    ASSERT_GT(st.frames_after_warmup, 40);
    EXPECT_EQ(st.detections_after_warmup, st.frames_after_warmup);  // just the moving one
}

TEST(BackgroundDetector, RelearnsAfterTheLightsChange) {
    BackgroundDetector det;
    SyntheticSource src(scene({}));
    ASSERT_TRUE(src.open());
    Frame f;
    for (int i = 0; i < 120 && src.read(f); ++i) {
        (void)det.detect(f);
    }
    ASSERT_TRUE(det.ready());
    int total = 0;
    for (int i = 0; i < 200 && src.read(f); ++i) {
        f.image += cv::Scalar::all(60);  // much brighter from now on
        total += static_cast<int>(det.detect(f).size());
    }
    EXPECT_EQ(total, 0);  // a whole-frame change starts a new warm-up, not a giant blob
    EXPECT_TRUE(det.ready());
}

TEST(BackgroundDetector, FormatSwitchStartsAfresh) {
    BackgroundDetector det;
    SyntheticSource src(scene({}, PixelFormat::BGR8));
    ASSERT_TRUE(src.open());
    Frame f;
    for (int i = 0; i < 120 && src.read(f); ++i) {
        (void)det.detect(f);
    }
    ASSERT_TRUE(det.ready());
    ASSERT_TRUE(src.read(f));
    convertImage(f.image, PixelFormat::Mono8, f.image);
    f.format = PixelFormat::Mono8;
    EXPECT_TRUE(det.detect(f).empty());
    EXPECT_FALSE(det.ready());  // warming up again on grayscale
}

TEST(BackgroundDetector, BananaShapeGuessIsOptional) {
    SynthObject banana;
    banana.label = "banana";
    banana.shape = SynthShape::Banana;
    banana.size = {150, 34};
    banana.color = {40, 200, 230};
    banana.position = {60, 120};
    banana.velocity = {120, 0};
    const SynthScene s = scene({banana});

    for (const bool guess : {false, true}) {
        BackgroundDetector::Options o;
        o.guess_banana = guess;
        BackgroundDetector det(o);
        SyntheticSource src(s);
        ASSERT_TRUE(src.open());
        Frame f;
        int bananas = 0;
        int found = 0;
        for (int i = 0; i < 150 && src.read(f); ++i) {
            const auto dets = det.detect(f);
            if (!det.ready()) {
                continue;
            }
            for (const auto& d : dets) {
                ++found;
                bananas += d.cls == FruitClass::Banana ? 1 : 0;
            }
        }
        ASSERT_GT(found, 40);
        if (guess) {
            EXPECT_GE(bananas, found * 9 / 10);
        } else {
            EXPECT_EQ(bananas, 0);
        }
    }
}

TEST(DetectionEvaluator, UnknownClassMatchesAnyFruit) {
    DetectionEvaluator ev;
    std::vector<TruthBox> truth(2);
    truth[0].cls = FruitClass::Apple;
    truth[0].box = {0, 0, 20, 20};
    truth[1].cls = FruitClass::Orange;
    truth[1].box = {100, 100, 20, 20};
    Detection hit;
    hit.box = {1, 1, 20, 20};
    hit.cls = FruitClass::Unknown;
    Detection miss;
    miss.box = {200, 50, 20, 20};
    miss.cls = FruitClass::Unknown;
    ev.add({hit, miss}, truth);
    const MatchCounts t = ev.total();
    EXPECT_EQ(t.tp, 1);  // counted for apple
    EXPECT_EQ(t.fp, 1);  // counted under unknown
    EXPECT_EQ(t.fn, 1);  // the orange
}

TEST(DetectorFactory, MakesBackgroundDetector) {
    bool ok = false;
    auto det = makeDetector("background", defaultFruitCatalog(), ok);
    ASSERT_NE(det, nullptr);
    EXPECT_TRUE(ok);
    EXPECT_EQ(det->name(), "background");
    EXPECT_TRUE(det->supports(PixelFormat::Mono8));
}
