#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>

namespace fruitfinder {

/// Settings for the fruitfinder app. Defaults here, overridden by a YAML config file
/// (--config), overridden in turn by command-line options.
struct AppConfig {
    std::string source = "webcam:0";

    // Webcam
    std::string backend = "any";
    int width = 0;
    int height = 0;
    double camera_fps = 0.0;       ///< also used as the OptiTrack frame rate

    // OptiTrack (source optitrack[:SERIAL])
    int optitrack_exposure = -1;   ///< camera exposure units; -1 = keep
    int optitrack_ir = -1;         ///< IR LED intensity 0-15; -1 = keep
    bool optitrack_ir_filter = false;  ///< IR-pass filter on (default: visible light)
    bool optitrack_mjpeg = false;  ///< MJPEG instead of raw grayscale

    // File-like sources
    double images_fps = 30.0;
    std::string cutouts;           ///< synthetic: draw fruit as photo cutouts from this folder
    double speed = 1.0;  ///< playback speed; 0 = as fast as possible
    bool loop = false;

    // Detection
    std::string detector = "none"; ///< none | classical | dnn:MODEL.yaml | MODEL.onnx
    std::string mono_detector;     ///< detector for grayscale frames (empty = --detector)
    std::string catalog;           ///< fruit catalog YAML (empty = built-in)
    double tile_zoom = 1.0;        ///< tiled:SPEC: network pixels per frame pixel in the tiles
    std::string tile_roi;          ///< tiled:SPEC: tile only x,y,w,h (frame pixels; empty = all)
    bool eval = false;             ///< score detections/tracks against ground truth
    std::string truth;             ///< labels for --eval on recorded footage (label_truth.hpp)
    double oracle_noise = 0.0;     ///< --detector=oracle: box centre jitter, px
    double oracle_miss = 0.0;      ///< --detector=oracle: probability of missing an object
    double oracle_fp = 0.0;        ///< --detector=oracle: false positives per frame

    double oracle_latency_ms = 0.0;///< --detector=oracle: simulated inference time

    // Tracking
    bool track = false;            ///< run the multi-object tracker on the detections
    bool appearance = true;        ///< tracker compares fruit colours (off: position + class only)
    std::string tracks_csv;        ///< write confirmed tracks per frame to this CSV
    std::string tracks_json;       ///< write confirmed tracks per frame as JSON Lines
    std::string udp;               ///< stream tracks to HOST:PORT over UDP
    std::string udp_format = "binary";  ///< binary (compact) or json

    // High-rate pipeline
    bool async = false;            ///< threaded pipeline: detector on its own thread
    double detect_hz = 0.0;        ///< --async: cap on detector rate (0 = as fast as it can)
    int64_t preload = 0;           ///< read this many frames into memory first (0 = off)

    // Processing / output
    bool mono = false;             ///< convert every frame to Mono8 (simulates OptiTrack)
    std::string record;            ///< record from the start into this folder
    std::string record_dir = "recordings";  ///< base folder for the 'r' key
    std::string record_format = "raw";      ///< raw (fast, frames.bin) or png (inspectable)
    std::string serve;             ///< stream frames to a client: PORT or HOST:PORT to listen on
    std::string ground_truth;      ///< synthetic: write ground truth CSV here
    int64_t frames = 0;            ///< stop after N frames (0 = no limit)
    bool headless = false;
    std::string view = "minimal";  ///< viewer: minimal (fruit boxes + status line) or full (debug)
    bool roi = false;              ///< viewer: zoom panel of the primary fruit beside the view (z key)
    std::string only;              ///< keep detections of this fruit class only ("" = all)
    int max_fruit = 0;             ///< track at most this many fruit, most confident first (0 = unlimited)
    double min_conf = 0.3;         ///< ignore detections below this confidence (0..1)
    int axis_points = 4;           ///< points along elongated fruit (banana), tip to tip; 0 = off
};

/// Read values present in @p path into @p cfg. Returns false (and logs) on error.
bool loadAppConfig(const std::filesystem::path& path, AppConfig& cfg);

}  // namespace fruitfinder
