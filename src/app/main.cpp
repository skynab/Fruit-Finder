// Fruit-Finder app — Phase 1: frame sources, viewer, recording and replay.
//
// Run with --help for options; press h in the window for keys.

#include <algorithm>
#include <cstdio>
#include <deque>
#include <fstream>
#include <functional>
#include <memory>
#include <optional>
#include <unordered_map>
#include <string>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/core/utils/logger.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "app_config.hpp"
#include "filter_controls.hpp"
#include "run_async.hpp"
#include "fruitfinder/core/clock.hpp"
#include "fruitfinder/core/fps_counter.hpp"
#include "fruitfinder/core/frame.hpp"
#include "fruitfinder/core/log.hpp"
#include "fruitfinder/core/pacer.hpp"
#include "fruitfinder/detection/detection_filter.hpp"
#include "fruitfinder/detection/dnn_detector.hpp"
#include "fruitfinder/detection/detector_factory.hpp"
#include "fruitfinder/detection/mono_switch_detector.hpp"
#include "fruitfinder/detection/motion_gated_detector.hpp"
#include "fruitfinder/detection/tiled_detector.hpp"
#include "fruitfinder/detection/eval.hpp"
#include "fruitfinder/detection/oracle_detector.hpp"
#include "fruitfinder/io/label_truth.hpp"
#include "fruitfinder/sources/replay_source.hpp"
#include "fruitfinder/tracking/track_eval.hpp"
#include "fruitfinder/tracking/tracker.hpp"
#include "fruitfinder/viz/roi_panel.hpp"
#include "fruitfinder/io/frame_stream.hpp"
#include "fruitfinder/io/recording.hpp"
#include "fruitfinder/output/track_output.hpp"
#include "fruitfinder/platform/udp_socket.hpp"
#include "fruitfinder/sources/preloaded_source.hpp"
#include "fruitfinder/sources/source_factory.hpp"
#include "fruitfinder/sources/synthetic_source.hpp"
#include "fruitfinder/viz/overlay.hpp"
#include "fruitfinder/viz/viewer.hpp"

using namespace fruitfinder;

namespace {

// Empty defaults so has() tells us whether an option was given; real defaults live in
// AppConfig and the optional --config file.
constexpr const char* kKeys =
    "{help h usage ? |  | show this help}"
    "{config         |  | YAML config file with default settings}"
    "{source s       |  | webcam[:N], video:PATH, images:DIR, replay:DIR, synthetic[:SCENE], optitrack[:SERIAL], net:HOST:PORT (default webcam:0)}"
    "{backend b      |  | webcam backend: any, msmf, dshow, v4l2, avfoundation}"
    "{width          |  | requested webcam width}"
    "{height         |  | requested webcam height}"
    "{camera_fps     |  | requested webcam / OptiTrack frame rate}"
    "{optitrack_exposure |  | OptiTrack exposure (camera units)}"
    "{optitrack_ir   |  | OptiTrack IR LED intensity 0-15 (0 = off)}"
    "{optitrack_ir_filter |  | OptiTrack: use the IR-pass filter (default visible light)}"
    "{optitrack_mjpeg |  | OptiTrack: MJPEG grayscale instead of raw}"
    "{images_fps     |  | frame rate for image folders (default 30)}"
    "{speed          |  | playback speed for file sources, 0 = as fast as possible (default 1)}"
    "{loop           |  | restart file sources when they end}"
    "{detector d     |  | none, classical, background, dnn:MODEL.yaml, MODEL.onnx, motion:SPEC (fixed camera: SPEC only where things move), blobs:SPEC (every moving blob, named by SPEC when sure), tiled:SPEC (small fruit: SPEC on full-resolution tiles), or oracle (synthetic only)}"
    "{mono_detector  |  | detector for grayscale frames (Mono on, mono cameras), e.g. a grayscale-trained dnn:MODEL.yaml}"
    "{catalog        |  | fruit catalog YAML for the classical detector (default built-in)}"
    "{tile_zoom      |  | tiled:SPEC: network pixels per frame pixel in the tiles (default 1; 2 finds smaller fruit, 4x the cost)}"
    "{tile_roi       |  | tiled:SPEC: tile only this part of the frame, x,y,w,h in pixels (default all)}"
    "{eval           |  | score detections and tracks against ground truth (synthetic sources, or --truth)}"
    "{truth          |  | labels for --eval on recorded footage: CVAT MOT 1.1 export (gt.txt + labels.txt, or its folder) or a ground-truth CSV}"
    "{oracle_noise   |  | --detector=oracle: box centre jitter in px}"
    "{oracle_miss    |  | --detector=oracle: probability of missing an object (0..1)}"
    "{oracle_fp      |  | --detector=oracle: false positives per frame}"
    "{track t        |  | track detections over time (needs a detector)}"
    "{appearance     |  | tracker: compare fruit colours, 1 = on (default) or 0 = off}"
    "{tracks_csv     |  | write confirmed tracks per frame to this CSV}"
    "{tracks_json    |  | write confirmed tracks per frame to this file as JSON Lines}"
    "{udp            |  | stream tracks over UDP to HOST:PORT (e.g. 127.0.0.1:9870)}"
    "{udp_format     |  | binary (compact, default) or json}"
    "{oracle_latency |  | --detector=oracle: simulated inference time in ms}"
    "{async a        |  | threaded high-rate pipeline: detector on its own thread, template refinement every frame}"
    "{detect_hz      |  | --async: cap on detector rate (default: as fast as it can)}"
    "{preload        |  | read this many frames into memory first (clean input for benchmarks)}"
    "{mono           |  | start with mono on: 8-bit grayscale like OptiTrack cameras (viewer: m key, Mono slider)}"
    "{record         |  | record every frame into this folder}"
    "{record_dir     |  | base folder for recordings started with the r key (default recordings)}"
    "{record_format  |  | raw (fast, default) or png (one image per frame, slow)}"
    "{serve          |  | stream frames over TCP: PORT or HOST:PORT to listen on (receive with --source=net:HOST:PORT)}"
    "{ground_truth   |  | synthetic sources: write ground truth CSV to this file}"
    "{cutouts        |  | synthetic sources: draw fruit as real photo cutouts from this folder (training/make_cutouts.py)}"
    "{frames n       |  | stop after this many frames}"
    "{headless       |  | run without a window}"
    "{view           |  | viewer: minimal (default; fruit boxes and a status line) or full (all tracks, info panel); v key switches}"
    "{roi            |  | viewer: start with the zoom panel of the primary (most confident) fruit on the right; z key toggles}"
    "{only           |  | detect and track one fruit class only, e.g. apple (viewer: Fruit slider or c key)}"
    "{max_fruit      |  | track at most this many fruit, most confident first; 0 = unlimited (default)}"
    "{min_conf       |  | ignore detections below this confidence, 0..1 (default 0.3)}"
    "{axis_points    |  | banana: points along the centre line, tip to tip (2..8, default 4; 0 = off)}"
    "{build_info     |  | print OpenCV build information (threading, SIMD, backends) and exit}";

void applyArgs(const cv::CommandLineParser& a, AppConfig& c) {
    if (a.has("source")) c.source = a.get<std::string>("source");
    if (a.has("backend")) c.backend = a.get<std::string>("backend");
    if (a.has("width")) c.width = a.get<int>("width");
    if (a.has("height")) c.height = a.get<int>("height");
    if (a.has("camera_fps")) c.camera_fps = a.get<double>("camera_fps");
    if (a.has("optitrack_exposure")) c.optitrack_exposure = a.get<int>("optitrack_exposure");
    if (a.has("optitrack_ir")) c.optitrack_ir = a.get<int>("optitrack_ir");
    if (a.has("optitrack_ir_filter")) c.optitrack_ir_filter = true;
    if (a.has("optitrack_mjpeg")) c.optitrack_mjpeg = true;
    if (a.has("images_fps")) c.images_fps = a.get<double>("images_fps");
    if (a.has("speed")) c.speed = a.get<double>("speed");
    if (a.has("loop")) c.loop = true;
    if (a.has("detector")) c.detector = a.get<std::string>("detector");
    if (a.has("mono_detector")) c.mono_detector = a.get<std::string>("mono_detector");
    if (a.has("catalog")) c.catalog = a.get<std::string>("catalog");
    if (a.has("tile_zoom")) c.tile_zoom = a.get<double>("tile_zoom");
    if (a.has("tile_roi")) c.tile_roi = a.get<std::string>("tile_roi");
    if (a.has("eval")) c.eval = true;
    if (a.has("oracle_noise")) c.oracle_noise = a.get<double>("oracle_noise");
    if (a.has("oracle_miss")) c.oracle_miss = a.get<double>("oracle_miss");
    if (a.has("oracle_fp")) c.oracle_fp = a.get<double>("oracle_fp");
    if (a.has("track")) c.track = true;
    if (a.has("appearance")) {
        const std::string v = a.get<std::string>("appearance");
        c.appearance = !(v == "0" || v == "false" || v == "off" || v == "no");
    }
    if (a.has("tracks_csv")) c.tracks_csv = a.get<std::string>("tracks_csv");
    if (a.has("tracks_json")) c.tracks_json = a.get<std::string>("tracks_json");
    if (a.has("udp")) c.udp = a.get<std::string>("udp");
    if (a.has("udp_format")) c.udp_format = a.get<std::string>("udp_format");
    if (a.has("oracle_latency")) c.oracle_latency_ms = a.get<double>("oracle_latency");
    if (a.has("async")) c.async = true;
    if (a.has("detect_hz")) c.detect_hz = a.get<double>("detect_hz");
    if (a.has("preload")) c.preload = a.get<int>("preload");
    if (a.has("mono")) c.mono = true;
    if (a.has("record")) c.record = a.get<std::string>("record");
    if (a.has("record_dir")) c.record_dir = a.get<std::string>("record_dir");
    if (a.has("record_format")) c.record_format = a.get<std::string>("record_format");
    if (a.has("serve")) c.serve = a.get<std::string>("serve");
    if (a.has("ground_truth")) c.ground_truth = a.get<std::string>("ground_truth");
    if (a.has("cutouts")) c.cutouts = a.get<std::string>("cutouts");
    if (a.has("truth")) c.truth = a.get<std::string>("truth");
    if (a.has("frames")) c.frames = a.get<int>("frames");
    if (a.has("headless")) c.headless = true;
    if (a.has("view")) c.view = a.get<std::string>("view");
    if (a.has("roi")) c.roi = true;
    if (a.has("only")) c.only = a.get<std::string>("only");
    if (a.has("max_fruit")) c.max_fruit = a.get<int>("max_fruit");
    if (a.has("min_conf")) c.min_conf = a.get<double>("min_conf");
    if (a.has("axis_points")) c.axis_points = a.get<int>("axis_points");
}

}  // namespace

int main(int argc, char** argv) {
    cv::utils::logging::setLogLevel(cv::utils::logging::LOG_LEVEL_WARNING);

    cv::CommandLineParser args(argc, argv, kKeys);
    args.about("Fruit-Finder: fruit detection and tracking");
    if (args.has("help")) {
        args.printMessage();
        std::printf("\n%s", viewerHelpText());
        return 0;
    }
    if (args.has("build_info")) {
        std::printf("%s\nThreads used by OpenCV: %d\n", cv::getBuildInformation().c_str(),
                    cv::getNumThreads());
        return 0;
    }

    AppConfig cfg;
    if (args.has("config") && !loadAppConfig(args.get<std::string>("config"), cfg)) {
        return 2;
    }
    applyArgs(args, cfg);
    if (!args.check()) {
        args.printErrors();
        return 2;
    }

    // ---------------------------------------------------------------- source
    const auto spec = parseSourceSpec(cfg.source);
    if (!spec) {
        return 2;
    }
    const auto api = parseCaptureBackend(cfg.backend);
    if (!api) {
        logError("Unknown backend '" + cfg.backend +
                 "' (use any, msmf, dshow, v4l2 or avfoundation)");
        return 2;
    }
    SourceOptions opts;
    opts.camera.api = *api;
    opts.camera.width = cfg.width;
    opts.camera.height = cfg.height;
    opts.camera.fps = cfg.camera_fps;
    opts.images_fps = cfg.images_fps;
    opts.ground_truth_csv = cfg.ground_truth;
    opts.cutouts = cfg.cutouts;
    opts.optitrack.fps = static_cast<int>(cfg.camera_fps);
    opts.optitrack.exposure = cfg.optitrack_exposure;
    opts.optitrack.ir_intensity = cfg.optitrack_ir;
    opts.optitrack.ir_filter = cfg.optitrack_ir_filter;
    opts.optitrack.mjpeg = cfg.optitrack_mjpeg;

    FrameSourcePtr source = makeSource(*spec, opts);
    if (!source) {
        return 1;
    }
    // Keep a typed pointer before any wrapping (the wrapper owns the source).
    auto* synthetic = dynamic_cast<SyntheticSource*>(source.get());
    auto* replay = dynamic_cast<ReplaySource*>(source.get());
    if (cfg.preload > 0) {
        source = std::make_unique<PreloadedSource>(std::move(source), cfg.preload);
    }
    if (!source->open()) {
        return 1;
    }
    logInfo(cv::format("Source: %s, %dx%d %s, %.1f fps%s", source->describe().c_str(),
                       source->resolution().width, source->resolution().height,
                       toString(source->format()), source->nominalFps(),
                       source->frameCount() > 0
                           ? cv::format(", %lld frames",
                                        static_cast<long long>(source->frameCount()))
                                 .c_str()
                           : ""));

    // Ground truth for --eval and the viewer: labels (--truth) or the synthetic scene.
    std::optional<LabelTruth> labels;
    if (!cfg.truth.empty()) {
        labels = LabelTruth::load(cfg.truth, replay ? replay->frameIds() : std::vector<uint64_t>{});
        if (!labels) {
            return 2;
        }
        logInfo("Truth: " + labels->describe());
        if (synthetic) {
            logWarn("--truth replaces the synthetic scene's own ground truth");
        }
    }
    FrameTruth truth;
    if (labels) {
        truth = [&labels](const Frame& f) { return labels->at(f.id); };
    } else if (synthetic) {
        truth = [synthetic](const Frame& f) -> std::optional<std::vector<GroundTruth>> {
            return synthetic->groundTruthAt(nsToSeconds(f.t_ns));
        };
    }

    // ---------------------------------------------------------------- detection
    FruitCatalog catalog = defaultFruitCatalog();
    if (!cfg.catalog.empty()) {
        auto loaded = loadFruitCatalog(cfg.catalog);
        if (!loaded) {
            return 2;
        }
        catalog = std::move(*loaded);
    }
    bool detector_ok = true;
    DetectorPtr detector;
    if (cfg.detector == "oracle") {
        if (!synthetic) {
            logError("--detector=oracle needs a synthetic source");
            return 2;
        }
        OracleDetector::Options o;
        o.position_noise_px = static_cast<float>(cfg.oracle_noise);
        o.size_noise_frac = static_cast<float>(cfg.oracle_noise) / 100.f;
        o.miss_rate = static_cast<float>(cfg.oracle_miss);
        o.false_positives = static_cast<float>(cfg.oracle_fp);
        o.latency_ms = static_cast<float>(cfg.oracle_latency_ms);
        detector = std::make_unique<OracleDetector>(*synthetic, o);
    } else {
        detector = makeDetector(cfg.detector, catalog, detector_ok);
    }
    if (!detector_ok) {
        return 2;
    }
    if (!cfg.mono_detector.empty() && cfg.mono_detector != "none") {
        if (!detector) {
            logError("--mono_detector needs --detector (the one used for colour frames)");
            return 2;
        }
        DetectorPtr mono_det = makeDetector(cfg.mono_detector, catalog, detector_ok);
        if (!detector_ok || !mono_det) {
            return 2;
        }
        // With motion:SPEC the switch goes inside, so one background model serves both.
        if (auto* gate = dynamic_cast<MotionGatedDetector*>(detector.get())) {
            gate->setInner(std::make_unique<MonoSwitchDetector>(gate->takeInner(), std::move(mono_det)));
        } else {
            detector = std::make_unique<MonoSwitchDetector>(std::move(detector), std::move(mono_det));
        }
    }
    if (detector) {
        // --tile_zoom / --tile_roi for every tiled:SPEC (colour, mono, inside motion:).
        TiledDetector::Options tile_opts;
        tile_opts.zoom = static_cast<float>(cfg.tile_zoom);
        if (!cfg.tile_roi.empty()) {
            int x = 0, y = 0, w = 0, h = 0;
            char tail = 0;
            if (std::sscanf(cfg.tile_roi.c_str(), "%d,%d,%d,%d%c", &x, &y, &w, &h, &tail) != 4 ||
                x < 0 || y < 0 || w <= 0 || h <= 0) {
                logError("--tile_roi must be x,y,w,h in pixels, e.g. 0,300,1280,500");
                return 2;
            }
            tile_opts.roi = cv::Rect(x, y, w, h);
        }
        if (cfg.tile_zoom <= 0.0 || cfg.tile_zoom > 8.0) {
            logError("--tile_zoom must be > 0 and <= 8");
            return 2;
        }
        const std::function<void(IDetector&)> setTiles = [&](IDetector& d) {
            if (auto* tiled = dynamic_cast<TiledDetector*>(&d)) {
                auto o = tiled->options();
                o.zoom = tile_opts.zoom;
                o.roi = tile_opts.roi;
                tiled->setOptions(o);
                setTiles(tiled->inner());
            } else if (auto* sw = dynamic_cast<MonoSwitchDetector*>(&d)) {
                setTiles(sw->colour());
                setTiles(sw->mono());
            } else if (auto* gate = dynamic_cast<MotionGatedDetector*>(&d)) {
                setTiles(gate->inner());
            }
        };
        setTiles(*detector);
    }
    auto* motion_gate = dynamic_cast<MotionGatedDetector*>(detector.get());
    // Filter (fruit class, confidence cutoff, count) in front of everything that consumes
    // detections (tracker, outputs, eval); the viewer's sliders change it while running.
    DetectionFilter* filter = nullptr;
    if (detector) {
        std::optional<FruitClass> only;
        if (!cfg.only.empty() && cfg.only != "all") {
            only = parseFruitClass(cfg.only);
            if (!only || *only == FruitClass::Unknown) {
                logError("Unknown --only '" + cfg.only + "' (a fruit class such as apple, or all)");
                return 2;
            }
        }
        if (cfg.min_conf < 0.0 || cfg.min_conf > 1.0 || cfg.max_fruit < 0) {
            logError("--min_conf must be 0..1 and --max_fruit 0 (unlimited) or more");
            return 2;
        }
        // The model's own threshold becomes a low floor so the cutoff can go below it.
        const std::function<void(IDetector&)> lowerFloor = [&](IDetector& d) {
            if (auto* dnn = dynamic_cast<DnnDetector*>(&d)) {
                dnn->setScoreThreshold(std::min(dnn->config().score_threshold, kDnnScoreFloor));
            } else if (auto* sw = dynamic_cast<MonoSwitchDetector*>(&d)) {
                lowerFloor(sw->colour());
                lowerFloor(sw->mono());
            } else if (auto* gate = dynamic_cast<MotionGatedDetector*>(&d)) {
                lowerFloor(gate->inner());
            } else if (auto* tiled = dynamic_cast<TiledDetector*>(&d)) {
                lowerFloor(tiled->inner());
            }
        };
        lowerFloor(*detector);
        auto filtered = std::make_unique<DetectionFilter>(std::move(detector));
        filter = filtered.get();
        filter->setOnly(only);
        filter->setMinScore(static_cast<float>(cfg.min_conf));
        filter->setMaxCount(cfg.max_fruit);
        detector = std::move(filtered);
        logInfo("Detector: " + detector->name() + " (" + filterDescription(*filter) + ")");
    } else if (!cfg.only.empty()) {
        logWarn("--only needs a detector; ignoring it");
    }
    if (cfg.eval && (!detector || !truth)) {
        logWarn("--eval needs a detector and ground truth (a synthetic source, or --truth=LABELS); "
                "ignoring it");
        cfg.eval = false;
    }
    DetectionEvaluator evaluator;
    std::vector<Detection> detections;
    double detect_ms = 0.0;        // smoothed detector time
    bool format_warned = false;

    // ---------------------------------------------------------------- tracking
    if (cfg.track && !detector) {
        logError("--track needs a detector (e.g. --detector=classical)");
        return 2;
    }
    TrackerConfig tracker_cfg;
    tracker_cfg.appearance.enabled = cfg.appearance;
    useFilterCutoff(tracker_cfg);
    Tracker tracker(tracker_cfg);
    TrackingEvaluator track_eval;
    double track_ms = 0.0;
    TrailMap trails;
    if (cfg.view != "minimal" && cfg.view != "full") {
        logError("Unknown --view '" + cfg.view + "' (use minimal or full)");
        return 2;
    }
    if (cfg.axis_points != 0 && (cfg.axis_points < 2 || cfg.axis_points > 8)) {
        logError("--axis_points must be 2..8 (or 0 = off)");
        return 2;
    }
    TrackAxes axes(cfg.axis_points);

    // ---------------------------------------------------------------- track output
    TrackOutputs outputs;
    if (!cfg.tracks_csv.empty()) {
        auto sink = std::make_unique<CsvTrackSink>();
        if (!sink->open(cfg.tracks_csv, cfg.axis_points)) {
            return 1;
        }
        outputs.add(std::move(sink));
    }
    if (!cfg.tracks_json.empty()) {
        auto sink = std::make_unique<JsonLinesTrackSink>();
        if (!sink->open(cfg.tracks_json)) {
            return 1;
        }
        outputs.add(std::move(sink));
    }
    if (!cfg.udp.empty()) {
        const auto dest = platform::parseHostPort(cfg.udp);
        const auto format = parseUdpFormat(cfg.udp_format);
        if (!dest || dest->host.empty()) {
            logError("--udp must be HOST:PORT, e.g. 127.0.0.1:9870 (got '" + cfg.udp + "')");
            return 2;
        }
        if (!format) {
            logError("Unknown --udp_format '" + cfg.udp_format + "' (use binary or json)");
            return 2;
        }
        auto sink = std::make_unique<UdpTrackSink>();
        if (!sink->open(dest->host, dest->port, *format)) {
            return 1;
        }
        outputs.add(std::move(sink));
    }
    if (!outputs.empty() && !cfg.track && !cfg.async) {
        logError("Track output (--tracks_csv, --tracks_json, --udp) needs --track or --async");
        return 2;
    }
    for (const auto& sink : outputs.sinks()) {
        logInfo("Track output: " + sink->describe());
    }

    // ---------------------------------------------------------------- recording
    const auto record_format = parseRecordingFormat(cfg.record_format);
    if (!record_format) {
        logError("Unknown --record_format '" + cfg.record_format + "' (use raw or png)");
        return 2;
    }
    bool mono = cfg.mono;  // the viewer's m key / Mono slider switch it
    Recorder recorder;
    const auto startRecording = [&](const std::string& dir) {
        RecordingInfo info;
        info.size = source->resolution();
        info.format = mono ? PixelFormat::Mono8 : source->format();
        info.nominal_fps = source->nominalFps();
        info.source = source->describe();
        info.image_format = *record_format;
        if (recorder.open(dir, info)) {
            logInfo(cv::format("Recording (%s) to %s", toString(*record_format),
                               recorder.dir().string().c_str()));
        }
    };
    const auto stopRecording = [&]() {
        if (recorder.isOpen()) {
            recorder.close();
            logInfo(cv::format("Saved %lld frames to %s%s",
                               static_cast<long long>(recorder.framesWritten()),
                               recorder.dir().string().c_str(),
                               recorder.framesDropped() > 0
                                   ? cv::format(" (%lld dropped: writer too slow)",
                                                static_cast<long long>(recorder.framesDropped()))
                                         .c_str()
                                   : ""));
        }
    };
    if (!cfg.record.empty()) {
        startRecording(cfg.record);
        if (!recorder.isOpen()) {
            return 1;
        }
    }

    // ---------------------------------------------------------------- frame server
    FrameServer server;
    if (!cfg.serve.empty()) {
        // Accept "9871", ":9871" or "HOST:9871".
        const std::string serve_spec =
            cfg.serve.find(':') == std::string::npos ? ":" + cfg.serve : cfg.serve;
        const auto hp = platform::parseHostPort(serve_spec);
        if (!hp) {
            logError("--serve must be PORT or HOST:PORT (got '" + cfg.serve + "')");
            return 2;
        }
        StreamHello hello;
        hello.size = source->resolution();
        hello.format = cfg.mono ? PixelFormat::Mono8 : source->format();
        hello.nominal_fps = source->nominalFps();
        hello.description = source->describe();
        if (!server.open(hp->port, hello, hp->host)) {
            return 1;
        }
        logInfo(cv::format("Serving frames on TCP port %u (connect with --source=net:HOST:%u)",
                           server.port(), server.port()));
    }

    // ---------------------------------------------------------------- async pipeline
    if (cfg.async) {
        if (!detector) {
            logError("--async needs a detector (e.g. --detector=classical)");
            return 2;
        }
        const int rc = runAsync(cfg, *source, truth, *detector, outputs,
                                recorder.isOpen() ? &recorder : nullptr,
                                server.isOpen() ? &server : nullptr);
        stopRecording();
        return rc;
    }

    // ---------------------------------------------------------------- main loop
    std::unique_ptr<Viewer> viewer;
    if (!cfg.headless) {
        viewer = std::make_unique<Viewer>("Fruit-Finder");
        if (filter) {
            addFilterSliders(*viewer, *filter);
        }
        if (source->format() != PixelFormat::Mono8) {
            addMonoSlider(*viewer, mono);
        }
    }

    const bool live = source->isLive();
    Pacer pacer(cfg.speed);
    FpsCounter shown_fps(1.0);   // how fast we are processing (wall clock)
    FpsCounter source_fps(1.0);  // frame rate according to frame timestamps
    Frame frame;
    cv::Mat view;
    long long frames_read = 0;
    int64_t first_wall_ns = 0;
    int64_t last_print_ns = 0;
    bool have_frame = false;
    bool paused = false;
    bool step = false;
    bool overlay = true;
    bool full_view = cfg.view == "full";
    bool show_truth = true;
    bool show_roi = cfg.roi;
    RoiPanel roi;

    const auto seekTo = [&](int64_t target) {
        if (!source->seekable()) {
            return;
        }
        const int64_t count = source->frameCount();
        target = std::max<int64_t>(0, target);
        if (count > 0) {
            target = std::min(target, count - 1);
        }
        if (source->seek(target)) {
            pacer.reset();
            source_fps.reset();
            step = true;  // show the frame we landed on, even when paused
        }
    };
    const auto oneSecond = [&]() {
        return std::max<int64_t>(1, static_cast<int64_t>(source->nominalFps() + 0.5));
    };

    while (true) {
        if (!paused || step || !have_frame) {
            step = false;
            if (!source->read(frame)) {
                if (cfg.loop && source->seekable() && source->seek(0) && source->read(frame)) {
                    pacer.reset();
                    source_fps.reset();
                } else {
                    if (!live) {
                        logInfo("End of source");
                    } else {
                        logError("Source stopped delivering frames");
                    }
                    break;
                }
            }
            if (mono && frame.format != PixelFormat::Mono8) {
                convertImage(frame.image, PixelFormat::Mono8, frame.image);
                frame.format = PixelFormat::Mono8;
            }
            if (!live && !paused) {
                pacer.wait(frame.t_ns);
            }
            const int64_t now = nowNs();
            if (frames_read == 0) {
                first_wall_ns = now;
                last_print_ns = now;
            }
            ++frames_read;
            have_frame = true;
            shown_fps.tick(now);
            source_fps.tick(frame.t_ns);
            if (recorder.isOpen()) {
                recorder.write(frame);
            }
            if (server.isOpen()) {
                server.send(frame);  // copies and queues; nothing happens without a client
            }
            if (detector) {
                if (!detector->supports(frame.format) && !format_warned) {
                    logWarn(detector->name() + " does not support " + toString(frame.format) +
                            " frames; it will find nothing");
                    format_warned = true;
                }
                const int64_t t0 = nowNs();
                detections = detector->detect(frame);
                const double ms = nsToSeconds(nowNs() - t0) * 1e3;
                detect_ms = detect_ms == 0.0 ? ms : 0.9 * detect_ms + 0.1 * ms;
                if (cfg.eval) {
                    if (const auto gt = truth(frame)) {
                        evaluator.add(detections, truthFromSynthetic(*gt, frame.image.size()));
                    }
                }
            }
            if (cfg.track) {
                const int64_t t0 = nowNs();
                tracker.update(detections, frame);
                const double ms = nsToSeconds(nowNs() - t0) * 1e3;
                track_ms = track_ms == 0.0 ? ms : 0.9 * track_ms + 0.1 * ms;

                updateTrails(trails, tracker.tracks());
                if (viewer || !outputs.empty()) {
                    axes.update(frame.image, tracker.tracks());
                }

                const auto active = tracker.activeTracks();
                if (!outputs.empty()) {
                    outputs.write(makeTrackFrame(frame, tracker, &axes.current()));
                }
                std::optional<std::vector<GroundTruth>> gt;
                if (cfg.eval) {
                    gt = truth(frame);
                }
                if (gt) {
                    std::vector<TrackOutput> eval_tracks;
                    for (const Track* t : active) {
                        eval_tracks.push_back({t->id, t->box, t->cls});
                    }
                    track_eval.add(trackingTruthFromSynthetic(*gt, frame.image.size()), eval_tracks,
                                   frame.image.size());
                }
            }
        }

        if (!viewer) {
            const int64_t now = nowNs();
            if (now - last_print_ns >= secondsToNs(1.0)) {
                std::string msg =
                    cv::format("frame %llu  t=%.3f s  processing %.1f fps  source %.1f fps",
                               static_cast<unsigned long long>(frame.id),
                               nsToSeconds(frame.t_ns), shown_fps.fps(), source_fps.fps());
                if (detector) {
                    msg += cv::format("  detect %.1f ms, %zu fruit", detect_ms, detections.size());
                    if (motion_gate) {
                        msg += "  " + motionStatus(motion_gate->lastStats());
                    }
                }
                if (cfg.track) {
                    msg += cv::format("  track %.2f ms, %zu tracks", track_ms,
                                      tracker.activeTracks().size());
                }
                logInfo(msg);
                last_print_ns = now;
            }
        } else {
            if (frame.image.channels() == 1) {
                cv::cvtColor(frame.image, view, cv::COLOR_GRAY2BGR);
            } else {
                frame.image.copyTo(view);
            }
            if (truth && show_truth) {
                if (const auto gt = truth(frame)) {
                    drawGroundTruth(view, *gt);
                }
            }
            // Slider changes take effect on the next detection; drawing follows them at once.
            const TrackFilter shown_filter = filter ? syncFilterSliders(*viewer, *filter) : TrackFilter{};
            if (cfg.track) {
                if (full_view) {
                    drawTracks(view, tracker.tracks(), trails, shown_filter);
                } else {
                    drawTracksMinimal(view, tracker.tracks(), trails, shown_filter);
                }
                drawAxes(view, tracker.tracks(), axes.current(), shown_filter);
            } else if (detector) {
                drawDetections(view, detections);
            }
            if (overlay && !full_view) {
                std::string status = source->describe() + cv::format(" | %.0f fps", shown_fps.fps());
                if (detector) {
                    status += cv::format(" | %s %.0f ms", detector->name().c_str(), detect_ms);
                }
                if (filter) {
                    const size_t shown = cfg.track ? shownTracks(tracker.tracks(), shown_filter).size()
                                                   : detections.size();
                    status += " | " + filterStatus(*filter, shown);
                }
                if (mono && source->format() != PixelFormat::Mono8) status += " | MONO";
                if (paused) status += " | PAUSED";
                if (recorder.isOpen()) status += " | REC";
                drawStatusBar(view, status + (filter ? " | c: fruit v: details" : " | v: details"));
            } else if (overlay) {
                std::vector<std::string> lines;
                lines.push_back(source->describe() +
                                (mono && source->format() != PixelFormat::Mono8
                                     ? "   [mono: 8-bit grayscale]"
                                     : ""));
                std::string pos = cv::format("frame %llu", static_cast<unsigned long long>(frame.id));
                if (source->frameCount() > 0) {
                    pos += cv::format("  (%lld / %lld)",
                                      static_cast<long long>(source->position()),
                                      static_cast<long long>(source->frameCount()));
                }
                lines.push_back(pos + cv::format("   t = %.3f s", nsToSeconds(frame.t_ns)));
                lines.push_back(cv::format("source %.1f fps   shown %.1f fps", source_fps.fps(),
                                           shown_fps.fps()));
                if (detector) {
                    lines.push_back(cv::format("%s: %.1f ms, %zu detections", detector->name().c_str(),
                                               detect_ms, detections.size()));
                    if (motion_gate) {
                        lines.push_back("motion gate: " + motionStatus(motion_gate->lastStats()));
                    }
                }
                if (filter) {
                    lines.push_back("filter: " + filterDescription(*filter));
                }
                if (cfg.track) {
                    lines.push_back(cv::format("tracker: %.2f ms, %zu active, %zu total",
                                               track_ms, tracker.activeTracks().size(),
                                               tracker.tracks().size()));
                }
                std::string state = paused ? "PAUSED" : "playing";
                if (!live) {
                    state += pacer.speed() > 0 ? cv::format("  %.2gx", pacer.speed())
                                               : std::string("  fast");
                }
                if (recorder.isOpen()) {
                    state += cv::format("   REC %lld", static_cast<long long>(recorder.framesWritten()));
                }
                lines.push_back(state + "   (h = help)");
                drawInfoPanel(view, lines);
            }
            viewer->show(show_roi ? roi.compose(view, frame.image, tracker.tracks(), shown_filter) : view);

            bool quit = false;
            bool mono_key = false;
            switch (viewer->poll(paused ? 30 : 1)) {
                case ViewerCommand::Quit:
                    quit = true;
                    break;
                case ViewerCommand::TogglePause:
                    paused = !paused;
                    pacer.reset();
                    break;
                case ViewerCommand::StepForward:
                    paused = true;
                    step = true;
                    break;
                case ViewerCommand::StepBack:
                    paused = true;
                    seekTo(source->position() - 2);  // position() is the *next* frame
                    break;
                case ViewerCommand::SeekForward:
                    seekTo(source->position() - 1 + oneSecond());
                    break;
                case ViewerCommand::SeekBack:
                    seekTo(source->position() - 1 - oneSecond());
                    break;
                case ViewerCommand::ToggleOverlay:
                    overlay = !overlay;
                    break;
                case ViewerCommand::ToggleView:
                    full_view = !full_view;
                    break;
                case ViewerCommand::NextFruit:
                    if (filter) {
                        cycleFruit(*viewer, *filter);
                    }
                    break;
                case ViewerCommand::ToggleGroundTruth:
                    show_truth = !show_truth;
                    break;
                case ViewerCommand::ToggleRoi:
                    show_roi = !show_roi;
                    if (paused) {
                        seekTo(source->position() - 1);  // redraw the paused frame
                    }
                    break;
                case ViewerCommand::ToggleMono:
                    mono_key = true;
                    break;
                case ViewerCommand::Snapshot: {
                    const std::string path =
                        cv::format("snapshot_%06llu.png", static_cast<unsigned long long>(frame.id));
                    if (cv::imwrite(path, frame.image)) {
                        logInfo("Saved " + path);
                    }
                    break;
                }
                case ViewerCommand::ToggleRecord:
                    if (recorder.isOpen()) {
                        stopRecording();
                    } else {
                        startRecording(timestampedRecordingDir(cfg.record_dir).string());
                    }
                    break;
                case ViewerCommand::ToggleFast:
                    pacer.setSpeed(pacer.speed() > 0 ? 0.0 : (cfg.speed > 0 ? cfg.speed : 1.0));
                    break;
                case ViewerCommand::Help:
                    std::printf("%s", viewerHelpText());
                    break;
                case ViewerCommand::None:
                    break;
            }
            if (source->format() != PixelFormat::Mono8 &&
                applyMonoRequest(*viewer, mono, monoRequest(*viewer, mono, mono_key),
                                 recorder.isOpen(), detector.get()) &&
                paused) {
                seekTo(source->position() - 1);  // show the paused frame the new way
            }
            if (quit || !viewer->isOpen()) {
                break;
            }
        }

        if (cfg.frames > 0 && frames_read >= cfg.frames) {
            break;
        }
    }

    stopRecording();
    source->close();
    viewer.reset();

    if (frames_read == 0) {
        logError(live ? "No frames received. If this is a camera: is another app using it? Is "
                        "camera access allowed (Windows: Settings > Privacy & security > Camera; "
                        "macOS: System Settings > Privacy & Security > Camera)?"
                      : "No frames received: the source is empty.");
        return 1;
    }
    const double elapsed = nsToSeconds(nowNs() - first_wall_ns);
    logInfo(cv::format("Processed %lld frames in %.2f s (%.1f fps)", frames_read, elapsed,
                       elapsed > 0 ? static_cast<double>(frames_read) / elapsed : 0.0));
    if (detector) {
        logInfo(cv::format("Average detector time: %.1f ms per frame", detect_ms));
        if (motion_gate) {
            logInfo(motionSummary(motion_gate->totals()));
        }
    }
    if (cfg.eval) {
        if (labels) {
            logInfo(cv::format("Scored %d labelled frames", evaluator.frames()));
        }
        logInfo(evaluator.report());
        if (cfg.track) {
            logInfo(track_eval.report());
        }
    }
    return 0;
}
