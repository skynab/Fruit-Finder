#include "run_async.hpp"

#include "filter_controls.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>
#include <unordered_map>

#include <opencv2/imgproc.hpp>

#include "fruitfinder/core/clock.hpp"
#include "fruitfinder/core/log.hpp"
#include "fruitfinder/detection/detection_filter.hpp"
#include "fruitfinder/detection/eval.hpp"
#include "fruitfinder/pipeline/pipeline.hpp"
#include "fruitfinder/tracking/track_eval.hpp"
#include "fruitfinder/viz/overlay.hpp"
#include "fruitfinder/viz/viewer.hpp"

namespace fruitfinder {

int runAsync(const AppConfig& cfg, IFrameSource& source, SyntheticSource* synthetic,
             IDetector& detector, TrackOutputs& outputs, Recorder* recorder,
             FrameServer* server) {
    PipelineConfig pc;
    pc.playback_speed = cfg.speed;
    pc.drop_when_full = source.isLive();  // files: lossless, so results are reproducible
    pc.max_detect_hz = cfg.detect_hz;
    pc.tracker.appearance.enabled = cfg.appearance;
    if (dynamic_cast<DetectionFilter*>(&detector)) {
        useFilterCutoff(pc.tracker);
    }
    pc.max_frames = cfg.frames;

    Pipeline pipeline(source, &detector, pc);

    // Evaluation and track output run on the tracking thread; the evaluators are only touched there
    // until the pipeline has finished.
    DetectionEvaluator det_eval;
    TrackingEvaluator track_eval;
    TrackAxes output_axes(cfg.axis_points);  // tracking thread only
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
        if (server) {
            server->send(f);  // likewise for the network
        }
        const auto active = tracker.activeTracks();
        if (!outputs.empty()) {
            outputs.write(makeTrackFrame(f, tracker, &output_axes.update(f.image, tracker.tracks())));
        }
        if (eval) {
            std::vector<TrackOutput> out;
            out.reserve(active.size());
            for (const Track* t : active) {
                out.push_back({t->id, t->box});
            }
            track_eval.add(trackingTruthFromSynthetic(
                               synthetic->groundTruthAt(nsToSeconds(f.t_ns)), f.image.size()),
                           out, f.image.size());
        }
    });

    if (!pipeline.start()) {
        logError("Could not start the pipeline");
        return 1;
    }
    logInfo("Async pipeline running: capture -> tracking (template refinement) | detector thread");

    std::unique_ptr<Viewer> viewer;
    auto* filter = dynamic_cast<DetectionFilter*>(&detector);
    if (!cfg.headless) {
        viewer = std::make_unique<Viewer>("Fruit-Finder (async)");
        if (filter) {
            addFilterSliders(*viewer, *filter);
        }
    }
    bool overlay = true;
    bool full_view = cfg.view == "full";
    bool show_truth = true;
    TrailMap trails;
    TrackAxes view_axes(cfg.axis_points);  // viewer thread only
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
                const TrackFilter shown_filter =
                    filter ? syncFilterSliders(*viewer, *filter) : TrackFilter{};
                updateTrails(trails, snap.tracks);
                if (full_view) {
                    drawTracks(view, snap.tracks, trails, shown_filter);
                } else {
                    drawTracksMinimal(view, snap.tracks, trails, shown_filter);
                }
                drawAxes(view, snap.tracks, view_axes.update(f.image, snap.tracks), shown_filter);
                if (overlay && !full_view) {
                    const PipelineStats s = pipeline.stats();
                    std::string status = source.describe() +
                                         cv::format(" | %.0f fps | %s %.1f Hz", s.process_fps,
                                                    detector.name().c_str(), s.detector_hz);
                    if (filter) {
                        status += " | " + filterStatus(*filter, shownTracks(snap.tracks, shown_filter).size());
                    }
                    drawStatusBar(view, status + (filter ? " | c: fruit v: details" : " | v: details"));
                } else if (overlay) {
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
            if (cmd == ViewerCommand::ToggleView) full_view = !full_view;
            if (cmd == ViewerCommand::NextFruit && filter) cycleFruit(*viewer, *filter);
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

    if (pipeline.stats().captured == 0) {
        logError("No frames received. If this is a camera: is another app using it? Is camera "
                 "access allowed (Windows: Settings > Privacy & security > Camera; macOS: "
                 "System Settings > Privacy & Security > Camera)?");
        return 1;
    }
    logInfo(pipeline.stats().report());
    if (eval) {
        logInfo(det_eval.report());
        logInfo(track_eval.report());
    }
    return 0;
}

}  // namespace fruitfinder
