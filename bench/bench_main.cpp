// Fruit-Finder micro-benchmarks: the per-frame building blocks of the high-rate path.
//
//   fruitfinder_bench            run everything
//   fruitfinder_bench refine     only template refinement
//   fruitfinder_bench highrate SCENE [frames] [latency] [period] [scale] [trace_id]
//                                deterministic async-tracking simulation
//
// End-to-end pipeline numbers come from the app itself, e.g.
//   fruitfinder --source=synthetic:config/scenes/highspeed_mono.yaml --preload=1000
//               --detector=oracle --oracle_latency=35 --async --speed=0 --headless --eval

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <string>
#include <thread>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include "fruitfinder/core/clock.hpp"
#include "fruitfinder/core/spsc_ring.hpp"
#include "fruitfinder/detection/oracle_detector.hpp"
#include "fruitfinder/sources/synthetic_source.hpp"
#include "fruitfinder/tracking/assignment.hpp"
#include "fruitfinder/tracking/kalman.hpp"
#include "fruitfinder/tracking/refine.hpp"
#include "fruitfinder/tracking/track_eval.hpp"
#include "fruitfinder/tracking/tracker.hpp"

using namespace fruitfinder;

namespace {

template <typename F>
double timeIt(int iterations, F&& fn) {
    const int64_t t0 = nowNs();
    for (int i = 0; i < iterations; ++i) {
        fn(i);
    }
    return nsToSeconds(nowNs() - t0) / iterations;
}

void benchRefine() {
    std::printf("\nTemplate refinement (findTemplate), 1280x1024 grayscale frame\n");
    std::printf("  %-12s %-10s %-12s %10s\n", "object px", "radius px", "template px", "us/track");
    for (int size : {16, 32, 64, 128, 256}) {
        SynthScene s;
        s.width = 1280;
        s.height = 1024;
        s.format = PixelFormat::Mono8;
        s.noise_sigma = 2.0;
        SynthObject o;
        o.size = {static_cast<float>(size), static_cast<float>(size) * 0.9f};
        o.position = {640, 512};
        o.velocity = {0, 0};
        s.objects = {o};
        SyntheticSource src(s);
        src.open();
        Frame f;
        src.read(f);
        const cv::Rect2f box = src.groundTruth()[0].box;
        RefineConfig cfg;
        const Template t = makeTemplate(f.image, box, cfg);
        if (!t.valid()) {
            std::printf("  %-12d (textureless template, skipped)\n", size);
            continue;
        }
        for (int radius : {4, 16, 48}) {
            const cv::Point2f c(box.x + box.width / 2.f + 3.f, box.y + box.height / 2.f - 2.f);
            volatile float sink = 0.f;
            const double sec = timeIt(400, [&](int) {
                sink = sink + findTemplate(f.image, t, c, radius, cfg).score;
            });
            std::printf("  %-12d %-10d %-12s %10.1f\n", size, radius,
                        cv::format("%dx%d/%d", t.patch.cols, t.patch.rows, t.scale).c_str(),
                        sec * 1e6);
        }
    }
}

void benchAppearance() {
    std::printf("\nAppearance signature (colour histogram of the box centre)\n");
    cv::Mat bgr(720, 1280, CV_8UC3);
    cv::randu(bgr, cv::Scalar::all(0), cv::Scalar::all(255));
    cv::Mat mono;
    cv::cvtColor(bgr, mono, cv::COLOR_BGR2GRAY);
    const AppearanceConfig cfg;
    volatile float sink = 0.f;
    for (int size : {20, 80, 300}) {
        const cv::Rect2f box(400.f, 200.f, static_cast<float>(size), static_cast<float>(size));
        const double c = timeIt(20000, [&](int) { sink = sink + computeSignature(bgr, box, cfg).h[3]; });
        const double m = timeIt(20000, [&](int) { sink = sink + computeSignature(mono, box, cfg).h[20]; });
        std::printf("  box %3d px: colour %.2f us, grey %.2f us\n", size, c * 1e6, m * 1e6);
    }
    const Signature a = computeSignature(bgr, {400, 200, 80, 80}, cfg);
    const Signature b = computeSignature(bgr, {600, 200, 80, 80}, cfg);
    const double d = timeIt(200000, [&](int) { sink = sink + signatureDistance(a, b); });
    std::printf("  distance: %.3f us\n", d * 1e6);
}

void benchKalman() {
    BoxKalman kf(cv::Rect2f(100, 100, 40, 40), {});
    float x = 100.f;
    const double sec = timeIt(200000, [&](int) {
        kf.predict(0.002);
        x += 1.f;
        kf.update(cv::Rect2f(x, 100, 40, 40));
    });
    std::printf("\nKalman predict + update: %.3f us\n", sec * 1e6);
}

void benchAssignment() {
    std::printf("\nHungarian assignment\n");
    cv::RNG rng(1);
    for (int n : {5, 20, 50}) {
        std::vector<std::vector<double>> cost(static_cast<size_t>(n),
                                              std::vector<double>(static_cast<size_t>(n)));
        for (auto& row : cost) {
            for (auto& v : row) {
                v = rng.uniform(0.0, 1.0);
            }
        }
        volatile int sink = 0;
        const double sec = timeIt(2000, [&](int) { sink = sink + solveAssignment(cost)[0]; });
        std::printf("  %3d x %-3d %8.1f us\n", n, n, sec * 1e6);
    }
}

void benchRing() {
    SpscRing<uint64_t> ring(1024);
    constexpr uint64_t kItems = 2'000'000;
    const int64_t t0 = nowNs();
    std::thread producer([&] {
        for (uint64_t i = 0; i < kItems;) {
            uint64_t v = i;
            if (ring.tryPush(std::move(v))) {
                ++i;
            }
        }
        ring.close();
    });
    uint64_t got = 0, sum = 0, v = 0;
    while (ring.popWait(v)) {
        sum += v;
        ++got;
    }
    producer.join();
    const double sec = nsToSeconds(nowNs() - t0);
    std::printf("\nSPSC ring: %llu items across threads in %.3f s (%.1f M items/s)%s\n",
                static_cast<unsigned long long>(got), sec, static_cast<double>(got) / sec / 1e6,
                sum == kItems * (kItems - 1) / 2 ? "" : "  CHECKSUM MISMATCH");
}

/// Deterministic simulation of the async pipeline: step() on every frame, and every
/// @p period frames merge oracle detections computed on the frame @p latency frames ago.
/// Prints tracking metrics and per-fruit recall. Used to tune high-rate tracking.
void benchHighRate(const std::string& scene_path, int frames, int latency, int period,
                   float scale, int trace_object, bool appearance, float single_score,
                   float false_positives) {
    auto scene = loadScene(scene_path);
    if (!scene) {
        return;
    }
    SynthScene s = *scene;
    if (scale != 1.f) {
        s.width = static_cast<int>(static_cast<float>(s.width) * scale);
        s.height = static_cast<int>(static_cast<float>(s.height) * scale);
        for (auto& o : s.objects) {
            o.size *= scale;
            o.position *= scale;
            o.velocity *= scale;
            o.gravity *= scale;
            o.radius *= scale;
        }
    }
    SyntheticSource src(s);
    src.open();
    OracleDetector::Options oo;
    oo.position_noise_px = 0.5f;
    oo.false_positives = false_positives;
    OracleDetector oracle(src, oo);
    TrackerConfig tracker_cfg;
    tracker_cfg.appearance.enabled = appearance;
    if (single_score <= 0.f) {
        tracker_cfg.confirm_single_slow_s = 0.0;  // always confirm_detections
    } else {
        tracker_cfg.confirm_single_score = single_score;
    }
    Tracker tracker(tracker_cfg);
    TrackingEvaluator eval;
    std::deque<Frame> recent;
    std::map<int, std::pair<int, int>> per_object;  // id -> (visible frames, tracked frames)
    std::map<int, std::string> labels;
    int64_t refine_attempts = 0, refine_hits = 0;
    double step_ms = 0.0;
    double merge_ms_max = 0.0, merge_ms_sum = 0.0;
    int merges = 0;
    Frame f;
    for (int i = 0; i < frames && src.read(f); ++i) {
        const int64_t t0 = nowNs();
        tracker.step(f);
        step_ms += nsToSeconds(nowNs() - t0) * 1e3;
        refine_attempts += tracker.lastRefineAttempts();
        refine_hits += tracker.lastRefineHits();
        recent.push_back(f);
        while (static_cast<int>(recent.size()) > latency + 1) {
            recent.pop_front();
        }
        if (i >= latency && (i - latency) % period == 0) {
            const Frame& old = recent.front();
            std::vector<const Frame*> newer;
            for (size_t k = 1; k < recent.size(); ++k) {
                newer.push_back(&recent[k]);
            }
            const auto dets = oracle.detect(old);
            const int64_t m0 = nowNs();
            tracker.mergeDetections(dets, old, newer);
            const double ms = nsToSeconds(nowNs() - m0) * 1e3;
            merge_ms_max = std::max(merge_ms_max, ms);
            merge_ms_sum += ms;
            ++merges;
        }
        if (trace_object >= 0) {
            // Diagnostic: per-frame truth vs nearest track for one object.
            const int oid = trace_object;
            for (const auto& g : src.groundTruth()) {
                if (g.object_id != oid) continue;
                const Track* best = nullptr;
                float bd = 1e9f;
                for (const auto& t : tracker.tracks()) {
                    const cv::Point2f d = t.center() - g.center;
                    if (std::hypot(d.x, d.y) < bd) { bd = std::hypot(d.x, d.y); best = &t; }
                }
                std::printf("TRACE %d truth (%.1f,%.1f) %s", i, g.center.x, g.center.y,
                            (i >= latency && (i - latency) % period == 0) ? "MERGE " : "");
                if (best) {
                    std::printf("track #%u %s (%.1f,%.1f) err %.1f score %.2f v (%.0f,%.0f)",
                                best->id, toString(best->state), best->center().x,
                                best->center().y, bd, best->match_score, best->velocity.x,
                                best->velocity.y);
                }
                std::putchar('\n');
            }
        }
        const auto truth = trackingTruthFromSynthetic(src.groundTruth(), f.image.size());
        std::vector<TrackOutput> out;
        for (const Track* t : tracker.activeTracks()) {
            out.push_back({t->id, t->box});
        }
        eval.add(truth, out, f.image.size());
        for (const auto& g : truth) {
            if (g.ignore) continue;
            auto& po = per_object[g.id];
            ++po.first;
            for (const auto& o : out) {
                if (iou(g.box, o.box) >= 0.5f) {
                    ++po.second;
                    break;
                }
            }
        }
    }
    for (const auto& g : src.groundTruth()) labels[g.object_id] = g.label;
    std::printf("\nHigh-rate tracking sim: %s x%.2f, %d frames, detector every %d frames, "
                "latency %d frames\n",
                scene_path.c_str(), scale, frames, period, latency);
    std::printf("%s", eval.report().c_str());
    std::printf("  refine success %.1f%%, step() %.3f ms/frame\n",
                refine_attempts ? 100.0 * static_cast<double>(refine_hits) / static_cast<double>(refine_attempts) : 0.0,
                step_ms / frames);
    std::printf("  mergeDetections: %d calls, mean %.2f ms, max %.2f ms\n", merges,
                merges ? merge_ms_sum / merges : 0.0, merge_ms_max);
    for (const auto& [id, vt] : per_object) {
        std::printf("  object %d %-10s recall %.3f\n", id, labels[id].c_str(),
                    vt.first ? static_cast<double>(vt.second) / vt.first : 0.0);
    }
}

}  // namespace

int main(int argc, char** argv) {
    const std::string only = argc > 1 ? argv[1] : "";
    std::printf("Fruit-Finder micro-benchmarks (OpenCV %s, %d threads)\n", CV_VERSION,
                cv::getNumThreads());
    if (only.empty() || only == "refine") benchRefine();
    if (only.empty() || only == "appearance") benchAppearance();
    if (only.empty() || only == "kalman") benchKalman();
    if (only.empty() || only == "assign") benchAssignment();
    if (only.empty() || only == "ring") benchRing();
    if (only == "highrate") {
        // fruitfinder_bench highrate SCENE [frames] [latency] [period] [scale] [trace] [appearance]
        //                            [single-detection confirm score, 0 = off] [false boxes/detection]
        const std::string scene = argc > 2 ? argv[2] : "config/scenes/highspeed_mono.yaml";
        const int frames = argc > 3 ? std::atoi(argv[3]) : 1000;
        const int latency = argc > 4 ? std::atoi(argv[4]) : 18;
        const int period = argc > 5 ? std::atoi(argv[5]) : 18;
        const float scale = argc > 6 ? static_cast<float>(std::atof(argv[6])) : 1.f;
        const int trace = argc > 7 ? std::atoi(argv[7]) : -1;  // object id to trace per frame
        const bool appearance = argc > 8 ? std::atoi(argv[8]) != 0 : true;
        const float single = argc > 9 ? static_cast<float>(std::atof(argv[9]))
                                      : TrackerConfig{}.confirm_single_score;
        const float fp = argc > 10 ? static_cast<float>(std::atof(argv[10])) : 0.f;
        benchHighRate(scene, frames, latency, period, scale, trace, appearance, single, fp);
    }
    return 0;
}
