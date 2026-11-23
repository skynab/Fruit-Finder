#include "run_async.hpp"

#include <chrono>
#include <cstdio>
#include <deque>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>

#include <opencv2/imgproc.hpp>

#include "fruitfinder/core/clock.hpp"
#include "fruitfinder/core/log.hpp"
#include "fruitfinder/detection/eval.hpp"
#include "fruitfinder/pipeline/pipeline.hpp"
#include "fruitfinder/tracking/track_eval.hpp"
#include "fruitfinder/viz/overlay.hpp"
#include "fruitfinder/viz/viewer.hpp"

namespace fruitfinder {

int runAsync(const AppConfig& cfg, IFrameSource& source, SyntheticSource* synthetic,
             IDetector& detector, std::ofstream& tracks_out, Recorder* recorder) {
    PipelineConfig pc;
    pc.playback_speed = cfg.speed;
    pc.drop_when_full = source.isLive();  // files: lossless, so results are reproducible
    pc.max_detect_hz = cfg.detect_hz;
    pc.max_frames = cfg.frames;

    Pipeline pipeline(source, &detector, pc);

    // Evaluation and CSV run on the tracking thread; the evaluators are only touched there
    // until the pipeline has finished.
    DetectionEvaluator det_eval;
    TrackingEvaluator track_eval;
    const bool eval = cfg.eval && synthetic != nullptr;
    pipeline.setDetectionCallback([&](const Frame& f, const std::vector<Detection>& dets) {
        if (eval) {
            det_eval.add(dets, truthFromSynthetic(synthetic->groundTruthAt(nsToSeconds(f.t_ns)),
                                                  f.image.size()));
        }
    });
    pipeline.setFrameCallback([&](const Frame& f, const Tracker& tracker) {
        if (recorder && recorder->isOpen()) {
            recorder->write(f);  // copies and queues; the disk work is on its own thread
        }
        const auto active = tracker.activeTracks();
        if (tracks_out.is_open()) {
            for (const Track* t : active) {
                tracks_out << cv::format("%llu,%lld,%u,%s,%s,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.3f\n",
                                         static_cast<unsigned long long>(f.id),
                                         static_cast<long long>(f.t_ns), t->id, toString(t->cls),
                                         toString(t->state), t->box.x, t->box.y, t->box.width,
                                         t->box.height, t->velocity.x, t->velocity.y,
                                         t->confidence);
            }
        }
        if (eval) {
            std::vector<TrackOutput> out;
            out.reserve(active.size());
            for (const Track* t : active) {
                out.push_back({t->id, t->box});
            }
            track_eval.add(trackingTruthFromSynthetic(
                               synthetic->groundTruthAt(nsToSeconds(f.t_ns)), f.image.size()),
                           out);
        }
    });

    if (!pipeline.start()) {
        logError("Could not start the pipeline");
        return 1;
    }
    logInfo("Async pipeline running: capture -> tracking (template refinement) | detector thread");

    std::unique_ptr<Viewer> viewer;
    if (!cfg.headless) {
        viewer = std::make_unique<Viewer>("Fruit-Finder (async)");
    }
    bool overlay = true;
    bool show_truth = true;
    std::unordered_map<uint32_t, std::deque<cv::Point2f>> trails;
    Pipeline::Snapshot snap;
    cv::Mat view;
    int64_t last_print = nowNs();
    uint64_t last_frame_id = ~0ull;

    while (!pipeline.finished()) {
        if (viewer) {
            if (pipeline.latest(snap) && snap.frame && snap.frame->id != last_frame_id) {
                last_frame_id = snap.frame->id;
                const Frame& f = *snap.frame;
                if (f.image.channels() == 1) {
                    cv::cvtColor(f.image, view, cv::COLOR_GRAY2BGR);
                } else {
                    f.image.copyTo(view);
                }
                if (synthetic && show_truth) {
                    drawGroundTruth(view, synthetic->groundTruthAt(nsToSeconds(f.t_ns)));
                }
                std::unordered_map<uint32_t, std::deque<cv::Point2f>> next;
                for (const Track& t : snap.tracks) {
                    if (t.state == TrackState::Tentative) {
                        continue;
                    }
                    auto& trail = next[t.id];
                    trail = std::move(trails[t.id]);
                    trail.push_back(t.center());
                    while (trail.size() > 60) {
                        trail.pop_front();
                    }
                }
                trails = std::move(next);
                drawTracks(view, snap.tracks, trails);
                if (overlay) {
                    const PipelineStats s = pipeline.stats();
                    drawInfoPanel(
                        view,
                        {source.describe(),
                         cv::format("frame %llu   t = %.3f s", static_cast<unsigned long long>(f.id),
                                    nsToSeconds(f.t_ns)),
                         cv::format("tracking %.0f fps   detector %.1f Hz   dropped %llu",
                                    s.process_fps, s.detector_hz,
                                    static_cast<unsigned long long>(s.dropped)),
                         cv::format("latency p50 %.2f ms  p99 %.2f ms   detector %.0f ms",
                                    s.frame_latency.p50_ms, s.frame_latency.p99_ms,
                                    s.detector_latency.p50_ms),
                         cv::format("%s   (q quit, o overlay, g truth)", detector.name().c_str())});
                }
                viewer->show(view);
            }
            const ViewerCommand cmd = viewer->poll(15);
            if (cmd == ViewerCommand::Quit || !viewer->isOpen()) {
                pipeline.stop();
                break;
            }
            if (cmd == ViewerCommand::ToggleOverlay) overlay = !overlay;
            if (cmd == ViewerCommand::ToggleGroundTruth) show_truth = !show_truth;
            if (cmd == ViewerCommand::Help) std::printf("%s", viewerHelpText());
        } else {
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
        const int64_t now = nowNs();
        if (now - last_print >= secondsToNs(1.0)) {
            const PipelineStats s = pipeline.stats();
            logInfo(cv::format("captured %llu  tracked %.0f fps  detector %.1f Hz  dropped %llu  "
                               "latency p50 %.2f ms p99 %.2f ms",
                               static_cast<unsigned long long>(s.captured), s.process_fps,
                               s.detector_hz, static_cast<unsigned long long>(s.dropped),
                               s.frame_latency.p50_ms, s.frame_latency.p99_ms));
            last_print = now;
        }
    }
    pipeline.wait();
    viewer.reset();

    logInfo(pipeline.stats().report());
    if (eval) {
        logInfo(det_eval.report());
        logInfo(track_eval.report());
    }
    return 0;
}

}  // namespace fruitfinder
