#include <gtest/gtest.h>

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <map>
#include <set>

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include "fruitfinder/core/clock.hpp"
#include "fruitfinder/detection/eval.hpp"
#include "fruitfinder/detection/oracle_detector.hpp"
#include "fruitfinder/sources/synthetic_source.hpp"
#include "fruitfinder/tracking/assignment.hpp"
#include "fruitfinder/tracking/kalman.hpp"
#include "fruitfinder/tracking/track_eval.hpp"
#include "fruitfinder/tracking/tracker.hpp"

using namespace fruitfinder;
namespace fs = std::filesystem;

namespace {

const fs::path kSourceDir = FRUIT_SOURCE_DIR;

Detection det(float cx, float cy, float w, float h, FruitClass c = FruitClass::Apple,
              float score = 0.9f) {
    Detection d;
    d.box = {cx - w / 2.f, cy - h / 2.f, w, h};
    d.cls = c;
    d.score = score;
    return d;
}

/// The oracle detector never looks at pixels, so render flat and plain for speed.
SynthScene forOracle(SynthScene s) {
    s.shaded = false;
    s.background_texture = 0.0;
    s.noise_sigma = 0.0;
    s.exposure_s = 0.0;
    return s;
}

/// Run source -> detector -> tracker -> evaluator for @p frames frames.
TrackingSummary runPipeline(SyntheticSource& src, IDetector& detector, int frames,
                            TrackerConfig cfg = {}) {
    Tracker tracker(cfg);
    TrackingEvaluator eval;
    Frame f;
    for (int i = 0; i < frames && src.read(f); ++i) {
        tracker.update(detector.detect(f), f);
        const auto truth = trackingTruthFromSynthetic(src.groundTruth(), f.image.size());
        std::vector<TrackOutput> out;
        for (const Track* t : tracker.activeTracks()) {
            out.push_back({t->id, t->box});
        }
        eval.add(truth, out, f.image.size());
    }
    return eval.summary();
}

/// Four fruit circling around well-separated centres: they never come close.
SynthScene separatedScene(double fps) {
    SynthScene s;
    s.width = 800;
    s.height = 600;
    s.fps = fps;
    s.shaded = false;
    const char* labels[] = {"apple", "orange", "lemon", "blueberry"};
    const cv::Point2f centres[] = {{200, 150}, {600, 150}, {200, 450}, {600, 450}};
    for (int i = 0; i < 4; ++i) {
        SynthObject o;
        o.label = labels[i];
        o.size = i == 3 ? cv::Size2f(18, 18) : cv::Size2f(60, 56);
        o.motion = SynthMotion::Circle;
        o.position = centres[i];
        o.radius = 90;
        o.angular_speed = 1.5f + 0.4f * static_cast<float>(i);  // up to ~280 px/s
        s.objects.push_back(o);
    }
    return s;
}

}  // namespace

// ---------------------------------------------------------------- assignment

TEST(Assignment, SquareOptimum) {
    const std::vector<std::vector<double>> c = {{4, 1, 3}, {2, 0, 5}, {3, 2, 2}};
    const auto a = solveAssignment(c);
    // Optimum: row0->1 (1), row1->0 (2), row2->2 (2) = 5
    EXPECT_EQ(a, (std::vector<int>{1, 0, 2}));
}

TEST(Assignment, RectangularAndForbidden) {
    const double X = kForbiddenCost;
    EXPECT_EQ(solveAssignment({{1, 9, 9}, {9, 9, 1}}), (std::vector<int>{0, 2}));
    // 3 rows, 2 columns: the cheapest pair of assignments costs 1.5 (row 2 takes one column).
    const std::vector<std::vector<double>> tall = {{1, 9}, {9, 1}, {0.5, 0.5}};
    const auto a = solveAssignment(tall);
    double total = 0.0;
    int assigned = 0;
    for (size_t r = 0; r < a.size(); ++r) {
        if (a[r] >= 0) {
            total += tall[r][static_cast<size_t>(a[r])];
            ++assigned;
        }
    }
    EXPECT_EQ(assigned, 2);
    EXPECT_DOUBLE_EQ(total, 1.5);
    EXPECT_EQ(solveAssignment({{X, X}, {X, 1}}), (std::vector<int>{-1, 1}));
    // Forbidding the cheap pair forces the other assignment.
    EXPECT_EQ(solveAssignment({{X, 2}, {1, 3}}), (std::vector<int>{1, 0}));
    EXPECT_TRUE(solveAssignment({}).empty());
}

// ---------------------------------------------------------------- Kalman

TEST(BoxKalman, LearnsConstantVelocityWithIrregularTimesteps) {
    BoxKalman kf(cv::Rect2f(0, 0, 20, 20), {});
    double t = 0.0;
    const double vx = 300.0, vy = -120.0;
    const double steps[] = {0.033, 0.002, 0.010, 0.050, 0.004};
    for (int i = 0; i < 100; ++i) {
        const double dt = steps[i % 5];
        t += dt;
        kf.predict(dt);
        kf.update(cv::Rect2f(static_cast<float>(vx * t), static_cast<float>(vy * t), 20, 20));
    }
    EXPECT_NEAR(kf.velocity().x, vx, 3.0);
    EXPECT_NEAR(kf.velocity().y, vy, 3.0);
    // Prediction 0.1 s ahead lands where the object will be.
    kf.predict(0.1);
    EXPECT_NEAR(kf.center().x, vx * (t + 0.1) + 10.0, 2.0);
    EXPECT_NEAR(kf.center().y, vy * (t + 0.1) + 10.0, 2.0);
}

TEST(BoxKalman, UncertaintyGrowsWhileCoasting) {
    BoxKalman kf(cv::Rect2f(100, 100, 20, 20), {});
    for (int i = 0; i < 10; ++i) {
        kf.predict(0.01);
        kf.update(cv::Rect2f(100, 100, 20, 20));
    }
    const double near = kf.mahalanobis2({120, 110});
    kf.predict(0.5);
    EXPECT_LT(kf.mahalanobis2({120, 110}), near);  // same offset is "closer" after coasting
}

// ---------------------------------------------------------------- tracker lifecycle

TEST(Tracker, NeedsSeveralHitsToConfirm) {
    Tracker tr;  // confirm_hits = 3
    tr.update({det(100, 100, 30, 30)}, 0);
    EXPECT_TRUE(tr.activeTracks().empty());
    tr.update({det(102, 100, 30, 30)}, secondsToNs(0.033));
    EXPECT_TRUE(tr.activeTracks().empty());
    tr.update({det(104, 100, 30, 30)}, secondsToNs(0.066));
    ASSERT_EQ(tr.activeTracks().size(), 1u);
    EXPECT_EQ(tr.activeTracks()[0]->id, 1u);
}

TEST(Tracker, SpuriousDetectionDiesQuietly) {
    Tracker tr;
    tr.update({det(100, 100, 30, 30)}, 0);
    ASSERT_EQ(tr.tracks().size(), 1u);
    tr.update({}, secondsToNs(0.5));  // > tentative_timeout_s
    EXPECT_TRUE(tr.tracks().empty());
}

TEST(Tracker, CoastsThroughShortGapAndKeepsId) {
    Tracker tr;
    int64_t t = 0;
    const int64_t dt = secondsToNs(1.0 / 30.0);
    float x = 100;
    for (int i = 0; i < 10; ++i, t += dt, x += 5) {  // 150 px/s
        tr.update({det(x, 200, 40, 40)}, t);
    }
    ASSERT_EQ(tr.activeTracks().size(), 1u);
    const uint32_t id = tr.activeTracks()[0]->id;
    for (int i = 0; i < 12; ++i, t += dt, x += 5) {  // 0.4 s hidden
        tr.update({}, t);
    }
    ASSERT_EQ(tr.tracks().size(), 1u);
    EXPECT_EQ(tr.tracks()[0].state, TrackState::Lost);
    EXPECT_NEAR(tr.tracks()[0].center().x, x - 5, 8.0);  // predicted along its path
    tr.update({det(x, 200, 40, 40)}, t);
    ASSERT_EQ(tr.activeTracks().size(), 1u);
    EXPECT_EQ(tr.activeTracks()[0]->id, id);
}

TEST(Tracker, ReidentifiesAfterLongOcclusion) {
    // Hidden for 1.8 s (e.g. behind a watermelon), then back a little off its predicted
    // path (no overlap with the prediction): it gets its old id back.
    Tracker tr;
    int64_t t = 0;
    const int64_t dt = secondsToNs(1.0 / 30.0);
    float x = 100;
    for (int i = 0; i < 15; ++i, t += dt, x += 5) {  // 150 px/s
        tr.update({det(x, 200, 40, 40)}, t);
    }
    ASSERT_EQ(tr.activeTracks().size(), 1u);
    const uint32_t id = tr.activeTracks()[0]->id;
    for (int i = 0; i < 54; ++i, t += dt, x += 5) {
        tr.update({}, t);
    }
    tr.update({det(x, 260, 40, 40)}, t);
    ASSERT_EQ(tr.activeTracks().size(), 1u);
    EXPECT_EQ(tr.activeTracks()[0]->id, id);
}

TEST(Tracker, LostTrackIsNotTakenOverByOtherFruit) {
    Tracker tr;
    int64_t t = 0;
    const int64_t dt = secondsToNs(1.0 / 30.0);
    float x = 100;
    for (int i = 0; i < 15; ++i, t += dt, x += 5) {
        tr.update({det(x, 200, 40, 40)}, t);
    }
    const uint32_t id = tr.activeTracks().at(0)->id;
    for (int i = 0; i < 30; ++i, t += dt, x += 5) {  // hidden for 1 s
        tr.update({}, t);
    }
    // An orange shows up next to where the apple should be, and an apple far away.
    for (int i = 0; i < 4; ++i, t += dt, x += 5) {
        tr.update({det(x, 260, 40, 40, FruitClass::Orange), det(x + 500, 450, 40, 40)}, t);
    }
    ASSERT_EQ(tr.activeTracks().size(), 2u);
    for (const Track* a : tr.activeTracks()) {
        EXPECT_NE(a->id, id) << toString(a->cls);
    }
}

TEST(Tracker, SettledClassTakesNoOtherClass) {
    Tracker tr;
    int64_t t = 0;
    const int64_t dt = secondsToNs(1.0 / 30.0);
    for (int i = 0; i < 12; ++i, t += dt) {
        tr.update({det(100, 100, 40, 40)}, t);
    }
    const uint32_t id = tr.activeTracks().at(0)->id;
    // Twelve apple detections in a row: an orange right on top of it is another fruit.
    tr.update({det(101, 100, 40, 40, FruitClass::Orange)}, t);
    ASSERT_EQ(tr.tracks().size(), 2u);
    for (const Track& k : tr.tracks()) {
        EXPECT_EQ(k.cls, k.id == id ? FruitClass::Apple : FruitClass::Orange);
    }
}

TEST(Tracker, PartlyHiddenFruitKeepsItsSizeAndCentre) {
    // A 40 px apple moving right slides behind a (detected) watermelon whose left edge is
    // at x = 300. The detector only sees the visible part of the apple.
    Tracker tr;
    int64_t t = 0;
    const int64_t dt = secondsToNs(1.0 / 30.0);
    const Detection melon = det(400, 200, 200, 160, FruitClass::Watermelon);
    float x = 200;
    for (; x <= 310; x += 5, t += dt) {
        const float x0 = x - 20.f;
        const float x1 = std::min(x + 20.f, 300.f);
        Detection apple = det((x0 + x1) / 2.f, 200, x1 - x0, 40);
        tr.update({melon, apple}, t);
    }
    x -= 5;
    const Track* apple = nullptr;
    for (const Track* a : tr.activeTracks()) {
        if (a->cls == FruitClass::Apple) {
            apple = a;
        }
    }
    ASSERT_NE(apple, nullptr);
    EXPECT_NEAR(apple->center().x, x, 3.0);      // visible part's centre would be x - 10
    EXPECT_NEAR(apple->box.width, 40.f, 3.0);    // visible width is 10
    EXPECT_NEAR(apple->velocity.x, 150.f, 20.0); // not slowed down by the shrinking box
}

TEST(Tracker, DeletesAfterMaxCoast) {
    Tracker tr;
    for (int i = 0; i < 5; ++i) {
        tr.update({det(100, 100, 30, 30)}, secondsToNs(0.03 * i));
    }
    tr.update({}, secondsToNs(0.5));
    EXPECT_EQ(tr.tracks().size(), 1u);
    tr.update({}, secondsToNs(tr.config().max_coast_s + 0.5));  // > max_coast_s unseen
    EXPECT_TRUE(tr.tracks().empty());
}

TEST(Tracker, MajorityClassVote) {
    Tracker tr;
    const FruitClass seq[] = {FruitClass::Apple, FruitClass::Apple, FruitClass::Strawberry,
                              FruitClass::Apple, FruitClass::Strawberry, FruitClass::Apple};
    for (int i = 0; i < 6; ++i) {
        tr.update({det(100, 100, 30, 30, seq[i])}, secondsToNs(0.03 * i));
    }
    ASSERT_EQ(tr.tracks().size(), 1u);
    EXPECT_EQ(tr.tracks()[0].cls, FruitClass::Apple);
}

TEST(Tracker, LowScoreDetectionsOnlyExtendTracks) {
    Tracker tr;
    tr.update({det(100, 100, 30, 30, FruitClass::Apple, 0.3f)}, 0);  // weak: no new track
    EXPECT_TRUE(tr.tracks().empty());
    for (int i = 0; i < 4; ++i) {
        tr.update({det(100, 100, 30, 30)}, secondsToNs(0.03 * (i + 1)));
    }
    ASSERT_EQ(tr.activeTracks().size(), 1u);
    tr.update({det(101, 100, 30, 30, FruitClass::Apple, 0.3f)}, secondsToNs(0.15));
    EXPECT_EQ(tr.activeTracks().size(), 1u);  // weak detection kept it active
}

TEST(Tracker, ResetsWhenTimeGoesBackwards) {
    Tracker tr;
    for (int i = 0; i < 4; ++i) {
        tr.update({det(100, 100, 30, 30)}, secondsToNs(1.0 + 0.03 * i));
    }
    tr.update({det(100, 100, 30, 30)}, 0);
    ASSERT_EQ(tr.tracks().size(), 1u);
    EXPECT_EQ(tr.tracks()[0].id, 1u);  // ids restart after reset
    EXPECT_EQ(tr.tracks()[0].state, TrackState::Tentative);
}

// ---------------------------------------------------------------- tracker on synthetic scenes

class TrackerFrameRate : public ::testing::TestWithParam<double> {};

TEST_P(TrackerFrameRate, NoIdSwitchesWhenFruitStayApart) {
    const double fps = GetParam();
    SyntheticSource src(separatedScene(fps));
    ASSERT_TRUE(src.open());
    OracleDetector::Options o;
    o.position_noise_px = 1.0f;
    o.size_noise_frac = 0.02f;
    OracleDetector detector(src, o);
    const auto s = runPipeline(src, detector, static_cast<int>(fps * 4.0));  // 4 seconds
    EXPECT_EQ(s.id_switches, 0) << "fps " << fps;
    EXPECT_EQ(s.track_ids, 4) << "fps " << fps;
    EXPECT_GT(s.mota, 0.97) << "fps " << fps;
    EXPECT_GT(s.idf1, 0.97) << "fps " << fps;
}

INSTANTIATE_TEST_SUITE_P(Fps, TrackerFrameRate, ::testing::Values(30.0, 120.0, 500.0),
                         [](const auto& info) {
                             return std::to_string(static_cast<int>(info.param)) + "fps";
                         });

TEST(TrackerScenes, CrossingWithNoisyOracle) {
    const auto scene = loadScene(kSourceDir / "config" / "scenes" / "tracking_crossing.yaml");
    ASSERT_TRUE(scene);
    SyntheticSource src(forOracle(*scene));
    ASSERT_TRUE(src.open());
    OracleDetector::Options o;
    o.position_noise_px = 1.5f;
    o.miss_rate = 0.05f;
    o.false_positives = 0.2f;
    OracleDetector detector(src, o);
    const auto s = runPipeline(src, detector, 600);
    EXPECT_GT(s.idf1, 0.9) << TrackingEvaluator().report();
    EXPECT_LE(s.id_switches, 4);
    EXPECT_GT(s.mota, 0.85);
}

TEST(TrackerScenes, OcclusionKeepsIdentities) {
    const auto scene = loadScene(kSourceDir / "config" / "scenes" / "tracking_occlusion.yaml");
    ASSERT_TRUE(scene);
    SyntheticSource src(forOracle(*scene));
    ASSERT_TRUE(src.open());
    // The oracle does not see through the watermelon: fruit behind it get no detections
    // (and partly hidden ones get their visible box), for up to ~1.8 s at a time.
    OracleDetector::Options o;
    o.position_noise_px = 1.0f;
    OracleDetector detector(src, o);
    const auto s = runPipeline(src, detector, 600);
    EXPECT_GT(s.idf1, 0.97);
    EXPECT_EQ(s.id_switches, 0);
}

TEST(TrackerScenes, AppearanceTellsLookalikesApart) {
    // Same-class fruit in different colours crossing, with a noisy detector that misses
    // a third of the fruit: colour keeps identities that position and class lose.
    const auto scene = loadScene(kSourceDir / "config" / "scenes" / "tracking_lookalike.yaml");
    ASSERT_TRUE(scene);
    const auto run = [&](bool appearance) {
        SynthScene sc = *scene;
        sc.noise_sigma = 0.0;  // the oracle ignores pixels, but colours are still rendered
        SyntheticSource src(sc);
        EXPECT_TRUE(src.open());
        OracleDetector::Options o;
        o.position_noise_px = 6.0f;
        o.miss_rate = 0.35f;
        OracleDetector detector(src, o);
        TrackerConfig cfg;
        cfg.appearance.enabled = appearance;
        return runPipeline(src, detector, 600, cfg);
    };
    const auto off = run(false);
    const auto on = run(true);
    EXPECT_GT(on.idf1, off.idf1 + 0.02) << "off " << off.idf1 << ", on " << on.idf1;
    EXPECT_GT(on.idf1, 0.72);
}

TEST(TrackerScenes, HighSpeedThrownFruitAt500Fps) {
    const auto scene = loadScene(kSourceDir / "config" / "scenes" / "highspeed_mono.yaml");
    ASSERT_TRUE(scene);
    SyntheticSource src(forOracle(*scene));
    ASSERT_TRUE(src.open());
    OracleDetector::Options o;
    o.position_noise_px = 1.0f;
    OracleDetector detector(src, o);
    const auto sum = runPipeline(src, detector, 1000);  // 2 seconds of 500 fps
    // Bounces flip the velocity instantly; manoeuvre detection keeps even the 14 px
    // blueberry locked on.
    EXPECT_GT(sum.idf1, 0.98);
    EXPECT_EQ(sum.id_switches, 0);
}

// ---------------------------------------------------------------- metrics

TEST(TrackingEvaluator, PerfectTrackingScoresOne) {
    TrackingEvaluator e;
    for (int f = 0; f < 10; ++f) {
        const float x = static_cast<float>(f * 5);
        e.add({{1, {x, 0, 10, 10}}, {2, {x, 50, 10, 10}}},
              {{7, {x, 0, 10, 10}}, {8, {x, 50, 10, 10}}});
    }
    const auto s = e.summary();
    EXPECT_DOUBLE_EQ(s.mota, 1.0);
    EXPECT_DOUBLE_EQ(s.idf1, 1.0);
    EXPECT_EQ(s.id_switches, 0);
    EXPECT_EQ(s.mostly_tracked, 2);
}

TEST(TrackingEvaluator, CountsIdSwitchAndErrors) {
    TrackingEvaluator e;
    for (int f = 0; f < 10; ++f) {
        const uint32_t id = f < 5 ? 7u : 9u;  // track id changes halfway
        e.add({{1, {0, 0, 10, 10}}}, {{id, {0, 0, 10, 10}}});
    }
    e.add({{1, {0, 0, 10, 10}}}, {{9, {50, 50, 10, 10}}});  // miss + false positive
    const auto s = e.summary();
    EXPECT_EQ(s.id_switches, 1);
    EXPECT_EQ(s.tp, 10);
    EXPECT_EQ(s.fn, 1);
    EXPECT_EQ(s.fp, 1);
    EXPECT_NEAR(s.mota, 1.0 - 3.0 / 11.0, 1e-9);
    // Best identity mapping: truth 1 <-> track 7 (5 frames) or 9 (5 frames); IDF1 = 2*5/(11+11).
    EXPECT_NEAR(s.idf1, 10.0 / 22.0, 1e-9);
}

TEST(TrackingEvaluator, IgnoredTruthIsNotAnError) {
    TrackingEvaluator e;
    e.add({{1, {0, 0, 10, 10}, true}}, {{3, {0, 0, 10, 10}}});
    const auto s = e.summary();
    EXPECT_EQ(s.fp, 0);
    EXPECT_EQ(s.fn, 0);
}

TEST(TrackingEvaluator, ChecksTheClassOfMatchedTracks) {
    TrackingEvaluator e;
    const TruthObject apple{1, {0, 0, 10, 10}, false, FruitClass::Apple};
    const TruthObject unlabelled{2, {50, 0, 10, 10}, false, FruitClass::Unknown};
    e.add({apple, unlabelled}, {{7, {0, 0, 10, 10}, FruitClass::Apple}, {8, {50, 0, 10, 10}, FruitClass::Pear}});
    e.add({apple}, {{7, {0, 0, 10, 10}, FruitClass::Orange}});
    e.add({apple}, {{7, {0, 0, 10, 10}, FruitClass::Unknown}});
    e.add({apple}, {{7, {0, 0, 10, 10}, FruitClass::Apple}});
    const auto s = e.summary();
    EXPECT_EQ(s.class_right, 2);
    EXPECT_EQ(s.class_wrong, 1);    // the pear on unlabelled truth is not checked
    EXPECT_EQ(s.class_unknown, 1);
    EXPECT_NE(e.report().find("right 50.0%"), std::string::npos);
}

TEST(OracleDetector, PerfectByDefaultAndSeededNoise) {
    SyntheticSource src(separatedScene(30));
    ASSERT_TRUE(src.open());
    Frame f;
    ASSERT_TRUE(src.read(f));
    OracleDetector perfect(src, {});
    const auto dets = perfect.detect(f);
    ASSERT_EQ(dets.size(), 4u);
    const auto truth = truthFromSynthetic(src.groundTruth(), f.image.size());
    for (size_t i = 0; i < dets.size(); ++i) {
        EXPECT_FLOAT_EQ(iou(dets[i].box, truth[i].box), 1.f);
    }
    OracleDetector::Options o;
    o.miss_rate = 1.f;
    o.false_positives = 2.f;
    OracleDetector noisy(src, o);
    const auto a = noisy.detect(f);
    const auto b = noisy.detect(f);
    EXPECT_EQ(a.size(), 2u);  // all real objects missed, two false positives
    ASSERT_EQ(a.size(), b.size());
    EXPECT_EQ(a[0].box, b[0].box);  // same frame -> same noise
}

// ---------------------------------------------------------------- appearance

TEST(Appearance, SameFruitIsCloseDifferentColourIsFar) {
    const auto scene = loadScene(kSourceDir / "config" / "scenes" / "tracking_lookalike.yaml");
    ASSERT_TRUE(scene);
    SyntheticSource src(*scene);
    ASSERT_TRUE(src.open());
    AppearanceConfig cfg;
    Frame f0, f1;
    ASSERT_TRUE(src.read(f0));
    const auto gt0 = src.groundTruth();
    for (int i = 0; i < 15; ++i) {
        ASSERT_TRUE(src.read(f1));  // half a second later: moved, shaded differently
    }
    const auto gt1 = src.groundTruth();
    for (size_t pair = 0; pair < 3; ++pair) {
        const size_t a = 2 * pair, b = 2 * pair + 1;
        const Signature sa0 = computeSignature(f0.image, gt0[a].box, cfg);
        const Signature sa1 = computeSignature(f1.image, gt1[a].box, cfg);
        const Signature sb1 = computeSignature(f1.image, gt1[b].box, cfg);
        ASSERT_TRUE(sa0.valid && sa1.valid && sb1.valid);
        const float same = signatureDistance(sa0, sa1);
        const float other = signatureDistance(sa1, sb1);
        std::printf("%s: same %.3f, other colour %.3f\n", gt0[a].label.c_str(), same, other);
        EXPECT_LT(same, 0.25f) << gt0[a].label;
        EXPECT_GT(other, cfg.max_distance) << gt0[a].label;
    }
}

TEST(Appearance, GreyFramesUseBrightness) {
    cv::Mat img(100, 200, CV_8UC1, cv::Scalar(30));
    img(cv::Rect(110, 10, 80, 80)).setTo(200);
    AppearanceConfig cfg;
    const Signature dark = computeSignature(img, {10, 10, 80, 80}, cfg);
    const Signature bright = computeSignature(img, {110, 10, 80, 80}, cfg);
    ASSERT_TRUE(dark.valid && bright.valid);
    EXPECT_FALSE(dark.colour);
    EXPECT_NEAR(signatureDistance(dark, dark), 0.f, 1e-4);
    EXPECT_GT(signatureDistance(dark, bright), 0.9f);
    cv::Mat bgr;
    cv::cvtColor(img, bgr, cv::COLOR_GRAY2BGR);
    // Colour and grey signatures are not compared.
    EXPECT_LT(signatureDistance(dark, computeSignature(bgr, {10, 10, 80, 80}, cfg)), 0.f);
    // Mostly off-image: no signature.
    EXPECT_FALSE(computeSignature(img, {-70, 10, 80, 80}, cfg).valid);
}

namespace {
/// Frame with a filled disc per (centre, BGR colour) on a grey background.
Frame discFrame(int64_t t_ns, const std::vector<std::pair<cv::Point, cv::Scalar>>& discs) {
    Frame f;
    f.t_ns = t_ns;
    f.image = cv::Mat(300, 400, CV_8UC3, cv::Scalar(80, 80, 80));
    for (const auto& [c, colour] : discs) {
        cv::circle(f.image, c, 20, colour, cv::FILLED);
    }
    return f;
}

/// A red apple sits still and is detected, then vanishes; a green apple shows up exactly
/// where it was. Returns whether the green one got the red one's id.
bool greenTakesRedsId(bool appearance) {
    TrackerConfig cfg;
    cfg.appearance.enabled = appearance;
    Tracker tr(cfg);
    const cv::Scalar red(40, 40, 200), green(60, 190, 80);
    const int64_t dt = secondsToNs(1.0 / 30.0);
    int64_t t = 0;
    for (int i = 0; i < 10; ++i, t += dt) {
        tr.update({det(200, 150, 40, 40)}, discFrame(t, {{{200, 150}, red}}));
    }
    const uint32_t red_id = tr.activeTracks().at(0)->id;
    t += 2 * dt;  // red gone for a moment (hidden), then green appears in its place
    for (int i = 0; i < 4; ++i, t += dt) {
        tr.update({det(200, 150, 40, 40)}, discFrame(t, {{{200, 150}, green}}));
    }
    for (const Track* a : tr.activeTracks()) {
        if (a->id == red_id) {
            return true;
        }
    }
    return false;
}
}  // namespace

TEST(Tracker, AppearanceKeepsDifferentLookingFruitApart) {
    EXPECT_FALSE(greenTakesRedsId(/*appearance=*/true));
    // Without the cue, position and class are all the tracker has: same place, same class.
    EXPECT_TRUE(greenTakesRedsId(/*appearance=*/false));
}

TEST(Tracker, AppearanceFollowsTheSameFruit) {
    // The same red apple, moving: every detection matches and the look settles.
    Tracker tr;
    const int64_t dt = secondsToNs(1.0 / 30.0);
    int64_t t = 0;
    for (int i = 0; i < 20; ++i, t += dt) {
        const int x = 100 + 5 * i;
        tr.update({det(static_cast<float>(x), 150, 40, 40)},
                  discFrame(t, {{{x, 150}, cv::Scalar(40, 40, 200)}}));
    }
    ASSERT_EQ(tr.activeTracks().size(), 1u);
    EXPECT_EQ(tr.activeTracks()[0]->hits, 20);
    EXPECT_GE(tr.activeTracks()[0]->look_updates, 20);
    EXPECT_TRUE(tr.activeTracks()[0]->look.colour);
}
