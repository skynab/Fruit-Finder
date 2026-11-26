#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <memory>
#include <set>
#include <thread>

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include "fruitfinder/core/clock.hpp"
#include "fruitfinder/detection/oracle_detector.hpp"
#include "fruitfinder/pipeline/pipeline.hpp"
#include "fruitfinder/sources/preloaded_source.hpp"
#include "fruitfinder/sources/synthetic_source.hpp"
#include "fruitfinder/tracking/refine.hpp"
#include "fruitfinder/tracking/track_eval.hpp"
#include "fruitfinder/tracking/tracker.hpp"

using namespace fruitfinder;
namespace fs = std::filesystem;

namespace {

const fs::path kSourceDir = FRUIT_SOURCE_DIR;

/// One shaded, textured apple moving right on a textured background.
SynthScene movingApple(double fps, PixelFormat fmt = PixelFormat::BGR8) {
    SynthScene s;
    s.width = 480;
    s.height = 320;
    s.fps = fps;
    s.format = fmt;
    s.background_texture = 0.5;
    s.noise_sigma = 2.0;
    SynthObject o;
    o.label = "apple";
    o.size = {60, 56};
    o.color = {40, 40, 190};
    o.position = {80, 160};
    o.velocity = {150, 40};
    s.objects = {o};
    return s;
}

}  // namespace

// ---------------------------------------------------------------- template refinement

TEST(Refine, FindsShiftedFruitWithSubpixelAccuracy) {
    SyntheticSource src(movingApple(30));
    ASSERT_TRUE(src.open());
    Frame f0, f1;
    ASSERT_TRUE(src.read(f0));
    const cv::Rect2f box0 = src.groundTruth()[0].box;
    ASSERT_TRUE(src.read(f1));
    const cv::Point2f truth1 = src.groundTruth()[0].center;

    const RefineConfig cfg;
    const Template t = makeTemplate(f0.image, box0, cfg);
    ASSERT_TRUE(t.valid());
    // Search around the old position: the apple moved ~5 px right, ~1.3 px down.
    const cv::Point2f old_c(box0.x + box0.width / 2.f, box0.y + box0.height / 2.f);
    const TemplateMatch m = findTemplate(f1.image, t, old_c, 12, cfg);
    ASSERT_TRUE(m.found);
    EXPECT_GT(m.score, 0.85f);
    EXPECT_NEAR(m.center.x, truth1.x, 0.75);
    EXPECT_NEAR(m.center.y, truth1.y, 0.75);
}

TEST(Refine, WorksOnGrayscaleAndLargeDownscaledTemplates) {
    SynthScene s = movingApple(30, PixelFormat::Mono8);
    s.objects[0].size = {200, 180};  // template gets downscaled (scale > 1)
    s.objects[0].position = {240, 160};
    s.objects[0].velocity = {60, 0};
    SyntheticSource src(s);
    ASSERT_TRUE(src.open());
    Frame f0, f1;
    ASSERT_TRUE(src.read(f0));
    const cv::Rect2f box0 = src.groundTruth()[0].box;
    ASSERT_TRUE(src.read(f1));
    const Template t = makeTemplate(f0.image, box0, {});
    ASSERT_TRUE(t.valid());
    EXPECT_GT(t.scale, 1);
    const TemplateMatch m = findTemplate(
        f1.image, t, {box0.x + box0.width / 2.f, box0.y + box0.height / 2.f}, 10, {});
    ASSERT_TRUE(m.found);
    EXPECT_NEAR(m.center.x, src.groundTruth()[0].center.x, 2.0 * t.scale);
}

TEST(Refine, RejectsTexturelessAndOffImage) {
    const cv::Mat flat(100, 100, CV_8UC1, cv::Scalar(128));
    EXPECT_FALSE(makeTemplate(flat, {20, 20, 30, 30}, {}).valid());
    cv::Mat noise(100, 100, CV_8UC1);
    cv::randu(noise, 0, 255);
    EXPECT_FALSE(makeTemplate(noise, {90, 90, 40, 40}, {}).valid());  // mostly outside
    EXPECT_TRUE(makeTemplate(noise, {20, 20, 30, 30}, {}).valid());
}

TEST(Refine, DirectNccMatchesOpenCv) {
    cv::Mat img(90, 110, CV_8UC1);
    cv::RNG rng(7);
    rng.fill(img, cv::RNG::UNIFORM, 0, 255);
    cv::GaussianBlur(img, img, {5, 5}, 1.5);  // smooth, fruit-like texture
    const cv::Mat templ = img(cv::Rect(40, 30, 17, 13)).clone();
    cv::Mat ours, ref;
    matchNccDirect(img, templ, ours);
    cv::matchTemplate(img, templ, ref, cv::TM_CCOEFF_NORMED);
    ASSERT_EQ(ours.size(), ref.size());
    double max_diff = 0.0;
    cv::minMaxLoc(cv::abs(ours - ref), nullptr, &max_diff);
    EXPECT_LT(max_diff, 1e-4);
    EXPECT_NEAR(ours.at<float>(30, 40), 1.f, 1e-5);

    // Flat image windows score 0 (OpenCV's value there is arbitrary).
    img(cv::Rect(0, 0, 40, 40)).setTo(100);
    matchNccDirect(img, templ, ours);
    EXPECT_EQ(ours.at<float>(5, 5), 0.f);
}

TEST(Refine, CoarseToFineMatchesExhaustiveSearch) {
    SyntheticSource src(movingApple(30, PixelFormat::Mono8));
    ASSERT_TRUE(src.open());
    Frame f0, f1;
    ASSERT_TRUE(src.read(f0));
    const cv::Rect2f box0 = src.groundTruth()[0].box;
    ASSERT_TRUE(src.read(f1));
    const cv::Point2f truth = src.groundTruth()[0].center;
    RefineConfig fast;
    RefineConfig exhaustive;
    exhaustive.coarse_to_fine = false;
    const Template t = makeTemplate(f0.image, box0, fast);
    ASSERT_TRUE(t.valid());
    // Predictions far from the fruit, searched with a wide radius (the coasting case).
    for (const cv::Point2f off : {cv::Point2f(0, 0), cv::Point2f(30, -20), cv::Point2f(-35, 25),
                                  cv::Point2f(12, 38), cv::Point2f(-40, -5)}) {
        SCOPED_TRACE(cv::format("offset %.0f,%.0f", off.x, off.y));
        const TemplateMatch a = findTemplate(f1.image, t, truth + off, 48, fast);
        const TemplateMatch b = findTemplate(f1.image, t, truth + off, 48, exhaustive);
        ASSERT_TRUE(a.found);
        ASSERT_TRUE(b.found);
        EXPECT_NEAR(a.center.x, b.center.x, 0.01);
        EXPECT_NEAR(a.center.y, b.center.y, 0.01);
        EXPECT_NEAR(a.score, b.score, 1e-4);
        EXPECT_NEAR(a.center.x, truth.x, 1.0);
        EXPECT_NEAR(a.center.y, truth.y, 1.0);
    }
}

// ---------------------------------------------------------------- step / merge

TEST(TrackerHighRate, RefinementCarriesTrackBetweenSparseDetections) {
    SyntheticSource src(movingApple(240));
    ASSERT_TRUE(src.open());
    OracleDetector oracle(src, {});
    Tracker tracker;
    Frame f;
    double max_err = 0.0;
    int checked = 0;
    for (int i = 0; i < 240 && src.read(f); ++i) {  // 1 s at 240 fps
        tracker.step(f);
        if (i % 24 == 0) {  // detector at 10 Hz
            tracker.mergeDetections(oracle.detect(f), f);
        }
        const auto active = tracker.activeTracks();
        if (i > 30) {
            ASSERT_EQ(active.size(), 1u) << "frame " << i;
            const cv::Point2f d = active[0]->center() - src.groundTruth()[0].center;
            max_err = std::max(max_err, static_cast<double>(std::hypot(d.x, d.y)));
            ++checked;
        }
    }
    EXPECT_GT(checked, 200);
    EXPECT_LT(max_err, 3.0);  // between detections, template matching keeps it on target
    EXPECT_EQ(tracker.tracks().size(), 1u);
}

TEST(TrackerHighRate, LateDetectionsMatchByTheirOwnTimestamp) {
    // Detections arrive 12 frames (50 ms at 240 fps) after the frame they were computed on.
    // Matching against the *current* position would fail for a fast object; matching
    // against the position at the detection's time must keep a single identity.
    SynthScene s = movingApple(240);
    s.objects[0].velocity = {600, 0};  // 30 px of motion during the latency
    s.objects[0].size = {30, 28};
    SyntheticSource src(s);
    ASSERT_TRUE(src.open());
    OracleDetector oracle(src, {});
    Tracker tracker;
    std::vector<Frame> recent;
    Frame f;
    for (int i = 0; i < 160 && src.read(f); ++i) {
        tracker.step(f);
        recent.push_back(f);
        if (i >= 12 && i % 12 == 0) {
            const Frame& old = recent[static_cast<size_t>(i - 12)];
            tracker.mergeDetections(oracle.detect(old), old);
        }
    }
    std::set<uint32_t> ids;
    for (const auto& t : tracker.tracks()) {
        ids.insert(t.id);
    }
    EXPECT_EQ(ids.size(), 1u);
    ASSERT_EQ(tracker.activeTracks().size(), 1u);
    const cv::Point2f d = tracker.activeTracks()[0]->center() - src.groundTruth()[0].center;
    EXPECT_LT(std::hypot(d.x, d.y), 4.0);
}

TEST(TrackerHighRate, FalseDetectionOnBackgroundDiesWithoutRedetection) {
    SynthScene s = movingApple(120);
    s.objects.clear();
    SyntheticSource src(s);
    ASSERT_TRUE(src.open());
    Tracker tracker;
    Frame f;
    ASSERT_TRUE(src.read(f));
    tracker.step(f);
    Detection fake;
    fake.box = {200, 100, 50, 50};
    fake.cls = FruitClass::Apple;
    fake.score = 0.9f;
    tracker.mergeDetections({fake}, f);
    tracker.mergeDetections({fake}, f);  // confirmed by a second hit
    ASSERT_EQ(tracker.activeTracks().size(), 1u);
    // The template keeps matching the static background, but no new detections arrive:
    // after the re-detection timeout the track is no longer reported...
    for (int i = 0; i < 120 && src.read(f); ++i) {
        tracker.step(f);
    }
    EXPECT_TRUE(tracker.activeTracks().empty());
    ASSERT_EQ(tracker.tracks().size(), 1u);
    EXPECT_EQ(tracker.tracks()[0].state, TrackState::Lost);
    // ...and once it has been lost for max_coast_s, it is deleted.
    const int coast_frames = static_cast<int>(tracker.config().max_coast_s * s.fps) + 1;
    for (int i = 0; i < coast_frames && src.read(f); ++i) {
        tracker.step(f);
    }
    EXPECT_TRUE(tracker.tracks().empty());
}

TEST(TrackerHighRate, SlowDetectorConfirmsConfidentTrackAtOnce) {
    // A detection that arrives 30 frames (125 ms at 240 fps) late: a second detection would
    // hold the track back by another detector period, so one confident detection confirms.
    SyntheticSource src(movingApple(240));
    ASSERT_TRUE(src.open());
    OracleDetector oracle(src, {});
    std::vector<Frame> recent;
    Frame f;
    for (int i = 0; i <= 30 && src.read(f); ++i) {
        recent.push_back(f);
    }
    std::vector<const Frame*> newer;
    for (size_t k = 1; k < recent.size(); ++k) {
        newer.push_back(&recent[k]);
    }
    const auto dets = oracle.detect(recent.front());
    ASSERT_EQ(dets.size(), 1u);

    Tracker slow;
    slow.step(recent.front());
    slow.mergeDetections(dets, recent.front(), newer);
    ASSERT_EQ(slow.tracks().size(), 1u);
    EXPECT_EQ(slow.tracks()[0].state, TrackState::Confirmed);

    // A less confident detection still needs a second one.
    auto weak = dets;
    weak[0].score = 0.6f;
    Tracker unsure;
    unsure.step(recent.front());
    unsure.mergeDetections(weak, recent.front(), newer);
    ASSERT_EQ(unsure.tracks().size(), 1u);
    EXPECT_EQ(unsure.tracks()[0].state, TrackState::Tentative);

    // So does a fast detector (result on the frame it was computed on, no known period).
    Tracker fast;
    fast.step(recent.back());
    fast.mergeDetections(oracle.detect(recent.back()), recent.back());
    ASSERT_EQ(fast.tracks().size(), 1u);
    EXPECT_EQ(fast.tracks()[0].state, TrackState::Tentative);

    // And the rule can be switched off.
    TrackerConfig off;
    off.confirm_single_slow_s = 0.0;
    Tracker strict(off);
    strict.step(recent.front());
    strict.mergeDetections(dets, recent.front(), newer);
    ASSERT_EQ(strict.tracks().size(), 1u);
    EXPECT_EQ(strict.tracks()[0].state, TrackState::Tentative);
}

// ---------------------------------------------------------------- preloaded source

TEST(PreloadedSource, ServesFramesFromMemory) {
    SynthScene s = movingApple(100);
    s.frames = 20;
    auto pre = std::make_unique<PreloadedSource>(std::make_unique<SyntheticSource>(s), 10);
    ASSERT_TRUE(pre->open());
    EXPECT_EQ(pre->frameCount(), 10);
    Frame f;
    int n = 0;
    while (pre->read(f)) {
        EXPECT_EQ(f.t_ns, static_cast<int64_t>(n) * 10'000'000);
        ++n;
    }
    EXPECT_EQ(n, 10);
}

// ---------------------------------------------------------------- full pipeline

TEST(Pipeline, AsyncDetectorWithLatencyTracksHighSpeedScene) {
    const auto scene = loadScene(kSourceDir / "config" / "scenes" / "highspeed_mono.yaml");
    ASSERT_TRUE(scene);
    SynthScene s = *scene;
    s.exposure_s = 0;       // faster rendering for the preload
    s.width = 640;          // half resolution keeps the test quick
    s.height = 512;
    for (auto& o : s.objects) {
        o.size *= 0.5f;
        o.position *= 0.5f;
        o.velocity *= 0.5f;
        o.gravity *= 0.5f;
    }
    auto synthetic = std::make_unique<SyntheticSource>(s);
    SyntheticSource* syn = synthetic.get();
    PreloadedSource source(std::move(synthetic), 500);  // 1 s at 500 fps
    ASSERT_TRUE(source.open());

    OracleDetector::Options o;
    o.position_noise_px = 0.5f;
    o.latency_ms = 20.f;  // a realistic small-network inference time
    OracleDetector detector(*syn, o);

    PipelineConfig pc;
    pc.playback_speed = 1.0;      // real time, like a camera: 500 frames take 1 s
    pc.drop_when_full = false;    // lossless: every frame is tracked
    Pipeline pipeline(source, &detector, pc);

    TrackingEvaluator eval;
    pipeline.setFrameCallback([&](const Frame& f, const Tracker& tracker) {
        std::vector<TrackOutput> out;
        for (const Track* t : tracker.activeTracks()) {
            out.push_back({t->id, t->box});
        }
        eval.add(trackingTruthFromSynthetic(syn->groundTruthAt(nsToSeconds(f.t_ns)),
                                            f.image.size()),
                 out, f.image.size());
    });
    ASSERT_TRUE(pipeline.start());
    pipeline.wait();

    const PipelineStats st = pipeline.stats();
    EXPECT_EQ(st.processed, 500u) << st.report();
    EXPECT_EQ(st.dropped, 0u);
    EXPECT_GT(st.detector_runs, 20u);                // ~40 runs of a 20 ms detector in 1 s
    EXPECT_LT(st.detector_runs, st.processed / 5);  // ...far fewer than frames
    const TrackingSummary sum = eval.summary();
    // Real threads and real time: allow some slack for slower CI machines.
    EXPECT_LE(sum.id_switches, 2) << eval.report() << st.report();
    EXPECT_GT(sum.idf1, 0.75) << eval.report() << st.report();
}

namespace {
/// Live source whose timestamps restart every @p period frames (like a looped clip or a
/// restarted camera/stream).
class RestartingLiveSource final : public IFrameSource {
public:
    RestartingLiveSource(int total, int period) : total_(total), period_(period) {}
    bool open() override { return true; }
    bool read(Frame& out) override {
        if (n_ >= total_) {
            return false;
        }
        out.id = static_cast<uint64_t>(n_);
        out.t_ns = static_cast<int64_t>(n_ % period_) * 2'000'000;  // 500 fps timeline
        out.format = PixelFormat::Mono8;
        out.image.create(120, 160, CV_8UC1);
        out.image.setTo(static_cast<double>(n_ % 256));
        ++n_;
        return true;
    }
    void close() override {}
    [[nodiscard]] double nominalFps() const override { return 500.0; }
    [[nodiscard]] cv::Size resolution() const override { return {160, 120}; }
    [[nodiscard]] PixelFormat format() const override { return PixelFormat::Mono8; }
    [[nodiscard]] bool isLive() const override { return true; }
    [[nodiscard]] std::string describe() const override { return "restarting"; }
    bool requestFrameRate(double fps) override {
        requests.push_back(fps);
        return true;
    }

    std::vector<double> requests;  ///< every requestFrameRate() call, in order

private:
    int total_;
    int period_;
    int n_ = 0;
};
}  // namespace

TEST(Pipeline, TimestampRestartsDoNotExhaustFramePool) {
    // Restarts every 0.2 s of timeline, shorter than the 0.3 s catch-up window: frames
    // from before a restart must be released, or the pool runs dry and everything drops.
    RestartingLiveSource source(1000, 100);
    PipelineConfig pc;
    pc.drop_when_full = true;
    Pipeline pipeline(source, nullptr, pc);
    ASSERT_TRUE(pipeline.start());
    pipeline.wait();
    const PipelineStats st = pipeline.stats();
    EXPECT_EQ(st.captured, 1000u);
    EXPECT_EQ(st.dropped_no_buffer, 0u) << st.report();
    EXPECT_EQ(st.processed + st.dropped, 1000u);
}

TEST(Pipeline, StopIsPromptAndSafe) {
    SynthScene s = movingApple(1000);  // endless
    SyntheticSource source(s);
    ASSERT_TRUE(source.open());
    OracleDetector detector(source, {});
    PipelineConfig pc;
    pc.playback_speed = 1.0;
    Pipeline pipeline(source, &detector, pc);
    ASSERT_TRUE(pipeline.start());
    std::this_thread::sleep_for(std::chrono::milliseconds(150));
    const int64_t t0 = nowNs();
    pipeline.stop();
    EXPECT_LT(nsToSeconds(nowNs() - t0), 0.5);
    EXPECT_GT(pipeline.stats().processed, 10u);
    Pipeline::Snapshot snap;
    EXPECT_TRUE(pipeline.latest(snap));
}

// ---------------------------------------------------------------- target frame rate

TEST(Pipeline, TargetFpsSkipsFramesAboveTheTarget) {
    RestartingLiveSource source(1000, 1'000'000);  // 2 s of a 500 fps camera, no restarts
    PipelineConfig pc;
    pc.drop_when_full = false;  // lossless, so the counts are exact
    pc.target_fps = 100.0;
    Pipeline pipeline(source, nullptr, pc);
    ASSERT_TRUE(pipeline.start());
    pipeline.wait();
    const PipelineStats st = pipeline.stats();
    EXPECT_EQ(st.captured, 1000u);
    EXPECT_EQ(st.processed, 200u) << st.report();  // every 5th frame
    EXPECT_EQ(st.skipped, 800u);
    EXPECT_EQ(st.dropped, 0u);
    EXPECT_TRUE(source.requests.empty());  // opened at its rate already: nothing to ask
}

TEST(Pipeline, TargetFpsKeepsAnUnevenShareOfFrames) {
    RestartingLiveSource source(1000, 1'000'000);  // 500 fps
    PipelineConfig pc;
    pc.drop_when_full = false;
    pc.target_fps = 200.0;  // not a divisor of 500: keeps 2 frames in 5, evenly spread
    Pipeline pipeline(source, nullptr, pc);
    ASSERT_TRUE(pipeline.start());
    pipeline.wait();
    const PipelineStats st = pipeline.stats();
    EXPECT_NEAR(static_cast<double>(st.processed), 400.0, 2.0) << st.report();
    EXPECT_EQ(st.processed + st.skipped, 1000u);
}

TEST(Pipeline, SetTargetFpsAsksTheSourceForTheNewRate) {
    RestartingLiveSource source(1000, 1'000'000);
    PipelineConfig pc;
    pc.drop_when_full = false;
    Pipeline pipeline(source, nullptr, pc);
    pipeline.setTargetFps(50.0);  // applied by the capture thread before its first read
    EXPECT_DOUBLE_EQ(pipeline.targetFps(), 50.0);
    ASSERT_TRUE(pipeline.start());
    pipeline.wait();
    ASSERT_EQ(source.requests.size(), 1u);
    EXPECT_DOUBLE_EQ(source.requests[0], 50.0);
    // The fake source ignores the request and keeps sending 500 fps; skipping holds 50.
    EXPECT_EQ(pipeline.stats().processed, 100u) << pipeline.stats().report();
}

TEST(Pipeline, TargetFpsZeroRestoresTheOpenedRateAndKeepsEveryFrame) {
    RestartingLiveSource source(1000, 1'000'000);
    PipelineConfig pc;
    pc.drop_when_full = false;
    pc.target_fps = 100.0;
    Pipeline pipeline(source, nullptr, pc);
    pipeline.setTargetFps(0.0);
    ASSERT_TRUE(pipeline.start());
    pipeline.wait();
    ASSERT_EQ(source.requests.size(), 1u);
    EXPECT_DOUBLE_EQ(source.requests[0], 500.0);  // the rate the source was opened with
    EXPECT_EQ(pipeline.stats().processed, 1000u);
    EXPECT_EQ(pipeline.stats().skipped, 0u);
}

TEST(Pipeline, TargetFpsSurvivesTimestampRestarts) {
    // Timeline restarts every 100 frames (0.2 s). Without a resync the frames after a restart
    // would all look "too early" and be skipped.
    RestartingLiveSource source(1000, 100);
    PipelineConfig pc;
    pc.drop_when_full = false;
    pc.target_fps = 100.0;
    Pipeline pipeline(source, nullptr, pc);
    ASSERT_TRUE(pipeline.start());
    pipeline.wait();
    EXPECT_EQ(pipeline.stats().processed, 200u) << pipeline.stats().report();
}

TEST(Pipeline, TargetFpsIsIgnoredForFileSources) {
    SynthScene s = movingApple(100);
    s.frames = 50;
    SyntheticSource source(s);
    ASSERT_TRUE(source.open());
    PipelineConfig pc;
    pc.playback_speed = 0.0;
    pc.drop_when_full = false;
    pc.target_fps = 10.0;
    Pipeline pipeline(source, nullptr, pc);
    ASSERT_TRUE(pipeline.start());
    pipeline.wait();
    EXPECT_EQ(pipeline.stats().processed, 50u);
    EXPECT_EQ(pipeline.stats().skipped, 0u);
}

// ---------------------------------------------------------------- mono (simulated grayscale camera)

TEST(Pipeline, MonoConvertsEveryFrame) {
    SynthScene s = movingApple(100);
    s.frames = 30;
    SyntheticSource source(s);
    ASSERT_TRUE(source.open());
    PipelineConfig pc;
    pc.playback_speed = 0.0;
    pc.drop_when_full = false;
    pc.mono = true;
    Pipeline pipeline(source, nullptr, pc);
    int mono_frames = 0;
    pipeline.setFrameCallback([&](const Frame& f, const Tracker&) {
        if (f.format == PixelFormat::Mono8 && f.image.type() == CV_8UC1) {
            ++mono_frames;
        }
    });
    ASSERT_TRUE(pipeline.start());
    pipeline.wait();
    EXPECT_EQ(mono_frames, 30);
}

TEST(Pipeline, MonoSwitchedWhileRunningKeepsTheTrack) {
    SynthScene s = movingApple(100);
    s.frames = 200;
    SyntheticSource source(s);
    ASSERT_TRUE(source.open());
    OracleDetector detector(source, {});
    PipelineConfig pc;
    pc.playback_speed = 0.0;
    pc.drop_when_full = false;
    Pipeline pipeline(source, &detector, pc);

    std::vector<PixelFormat> formats;
    std::set<int> ids_before, ids_after;
    pipeline.setFrameCallback([&](const Frame& f, const Tracker& tracker) {
        formats.push_back(f.format);
        if (formats.size() == 100) {
            pipeline.setMono(true);  // takes effect a few queued frames later
        }
        for (const Track* t : tracker.activeTracks()) {
            (f.format == PixelFormat::Mono8 ? ids_after : ids_before).insert(t->id);
        }
    });
    ASSERT_TRUE(pipeline.start());
    pipeline.wait();

    ASSERT_EQ(formats.size(), 200u);
    EXPECT_EQ(formats.front(), PixelFormat::BGR8);
    EXPECT_EQ(formats.back(), PixelFormat::Mono8);
    EXPECT_TRUE(std::is_sorted(formats.begin(), formats.end(), [](PixelFormat a, PixelFormat b) {
        return a == PixelFormat::BGR8 && b == PixelFormat::Mono8;  // colour, then only mono
    }));
    EXPECT_GT(std::count(formats.begin(), formats.end(), PixelFormat::Mono8), 50);
    // One apple, one track, the same id on both sides of the switch.
    EXPECT_EQ(ids_before.size(), 1u);
    EXPECT_EQ(ids_after, ids_before);
}
