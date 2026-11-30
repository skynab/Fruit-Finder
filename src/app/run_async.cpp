#include "run_async.hpp"

#include "filter_controls.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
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
#include "fruitfinder/viz/roi_panel.hpp"
#include "fruitfinder/viz/viewer.hpp"

namespace fruitfinder {

namespace {

constexpr const char* kTargetFps = "Target fps";

/// Slider range: room for a webcam to go to 120 fps, and for a fast camera to double its rate.
int targetFpsSliderMax(double source_fps) {
    const int doubled = static_cast<int>(std::ceil(2.0 * source_fps / 60.0)) * 60;
    return std::max(120, doubled);
}

std::string rateText(const PipelineStats& s, double target) {
    std::string r = cv::format("%.0f fps", s.process_fps_now);
    if (target > 0.0) {
        r += cv::format(" (target %.0f, camera %.0f)", target, s.capture_fps_now);
    }
    return r;
}

}  // namespace

int runAsync(const AppConfig& cfg, IFrameSource& source, const FrameTruth& truth,
             IDetector& detector, TrackOutputs& outputs, Recorder* recorder,
             FrameServer* server) {
    PipelineConfig pc;
    pc.playback_speed = cfg.speed;
    pc.drop_when_full = source.isLive();  // files: lossless, so results are reproducible
    pc.max_detect_hz = cfg.detect_hz;
    pc.target_fps = source.isLive() ? cfg.camera_fps : 0.0;
    pc.mono = cfg.mono;  // the camera opened at this rate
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
    const bool eval = cfg.eval && static_cast<bool>(truth);
    pipeline.setDetectionCallback([&](const Frame& f, const std::vector<Detection>& dets) {
        if (eval) {
            if (const auto gt = truth(f)) {
                det_eval.add(dets, truthFromSynthetic(*gt, f.image.size()));
            }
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
        std::optional<std::vector<GroundTruth>> gt;
        if (eval) {
            gt = truth(f);
        }
        if (gt) {
            std::vector<TrackOutput> out;
            out.reserve(active.size());
            for (const Track* t : active) {
                out.push_back({t->id, t->box, t->cls});
            }
            track_eval.add(trackingTruthFromSynthetic(*gt, f.image.size()), out, f.image.size());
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
        if (source.format() != PixelFormat::Mono8) {
            addMonoSlider(*viewer, cfg.mono);
        }
        if (source.isLive()) {
            viewer->addSlider(kTargetFps, targetFpsSliderMax(source.nominalFps()),
                              static_cast<int>(std::lround(pipeline.targetFps())));
        }
    }
    int shown_target_fps = static_cast<int>(std::lround(pipeline.targetFps()));
    bool mono = cfg.mono;
    bool overlay = true;
    bool full_view = cfg.view == "full";
    bool show_truth = true;
    bool show_roi = cfg.roi;
    RoiPanel roi;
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
                if (truth && show_truth) {
                    if (const auto gt = truth(f)) {
                        drawGroundTruth(view, *gt);
                    }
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
                    std::string status = source.describe() + " | " +
                                         rateText(s, pipeline.targetFps()) +
                                         cv::format(" | %s %.1f Hz", detector.name().c_str(),
                                                    s.detector_hz);
                    if (filter) {
                        status += " | " + filterStatus(*filter, shownTracks(snap.tracks, shown_filter).size());
                    }
                    if (mono && source.format() != PixelFormat::Mono8) {
                        status += " | MONO";
                    }
                    drawStatusBar(view, status + (filter ? " | c: fruit v: details" : " | v: details"));
                } else if (overlay) {
                    const PipelineStats s = pipeline.stats();
                    std::vector<std::string> lines = {
                        source.describe() + (mono && source.format() != PixelFormat::Mono8
                                                 ? "   [mono: 8-bit grayscale]"
                                                 : ""),
                        cv::format("frame %llu   t = %.3f s", static_cast<unsigned long long>(f.id),
                                   nsToSeconds(f.t_ns)),
                        cv::format("tracking %.0f fps   detector %.1f Hz   dropped %llu",
                                   s.process_fps_now, s.detector_hz,
                                   static_cast<unsigned long long>(s.dropped))};
                    if (source.isLive()) {
                        const double target = pipeline.targetFps();
                        lines.push_back(cv::format("camera %.0f fps   target ", s.capture_fps_now) +
                                        (target > 0.0 ? cv::format("%.0f fps", target)
                                                      : std::string("off (every frame)")) +
                                        cv::format("   skipped %llu",
                                                   static_cast<unsigned long long>(s.skipped)));
                    }
                    lines.push_back(cv::format("latency p50 %.2f ms  p99 %.2f ms   detector %.0f ms",
                                               s.frame_latency.p50_ms, s.frame_latency.p99_ms,
                                               s.detector_latency.p50_ms));
                    if (const auto* gate = findMotionGate(&detector)) {
                        lines.push_back("motion gate: " + motionStatus(gate->lastStats()));
                    }
                    lines.push_back(cv::format("%s   (q quit, o overlay, g truth, z zoom)",
                                               detector.name().c_str()));
                    drawInfoPanel(view, lines);
                }
                viewer->show(show_roi ? roi.compose(view, f.image, snap.tracks, shown_filter) : view);
            }
            const ViewerCommand cmd = viewer->poll(15);
            if (const int fps = viewer->slider(kTargetFps); fps >= 0 && fps != shown_target_fps) {
                shown_target_fps = fps;
                pipeline.setTargetFps(fps);
                logInfo(fps > 0 ? cv::format("Target frame rate: %d fps", fps)
                                : std::string("Target frame rate: off (every frame the camera sends)"));
            }
            if (cmd == ViewerCommand::Quit || !viewer->isOpen()) {
                pipeline.stop();
                break;
            }
            if (cmd == ViewerCommand::ToggleOverlay) overlay = !overlay;
            if (cmd == ViewerCommand::ToggleView) full_view = !full_view;
            if (cmd == ViewerCommand::NextFruit && filter) cycleFruit(*viewer, *filter);
            if (source.format() != PixelFormat::Mono8 &&
                applyMonoRequest(*viewer, mono,
                                 monoRequest(*viewer, mono, cmd == ViewerCommand::ToggleMono),
                                 recorder && recorder->isOpen(), &detector)) {
                pipeline.setMono(mono);
            }
            if (cmd == ViewerCommand::ToggleGroundTruth) show_truth = !show_truth;
            if (cmd == ViewerCommand::ToggleRoi) show_roi = !show_roi;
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
    if (const auto* gate = findMotionGate(&detector)) {
        logInfo(motionSummary(gate->totals()));
    }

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
