#pragma once

#include <atomic>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include "fruitfinder/core/frame_pool.hpp"
#include "fruitfinder/core/latest_slot.hpp"
#include "fruitfinder/core/spsc_ring.hpp"
#include "fruitfinder/detection/detection.hpp"
#include "fruitfinder/sources/frame_source.hpp"
#include "fruitfinder/tracking/tracker.hpp"

namespace fruitfinder {

struct PipelineConfig {
    size_t queue_capacity = 64;       ///< frames buffered between capture and tracking
    bool drop_when_full = true;       ///< true: never block capture (live); false: lossless
    double playback_speed = 1.0;      ///< file-like sources: 1 = real time, 0 = max speed
    double max_detect_hz = 0.0;       ///< cap on detector rate (0 = as fast as it can)
    bool mono = false;                ///< convert frames to Mono8 (simulates a grayscale
                                      ///< camera such as OptiTrack); setMono() switches it
    double target_fps = 0.0;          ///< live sources: process at most this many frames
                                      ///< per second, skipping the rest (0 = every frame).
                                      ///< The source is assumed to be open at this rate
                                      ///< already; setTargetFps() also asks it to change.
    bool detect_every_frame = false;  ///< run the detector inline on every frame (no thread)
    bool thread_priorities = true;    ///< raise capture/tracking thread priority (best effort)
    int64_t max_frames = 0;           ///< stop after this many captured frames (0 = no limit)
    double snapshot_hz = 60.0;        ///< how often latest() is refreshed for display
    double catchup_window_s = 0.3;    ///< recent frames kept so tracks born from late
                                      ///< detections can catch up (should exceed detector
                                      ///< latency; costs memory: window x fps frames)
    TrackerConfig tracker;
};

struct LatencyStats {
    double mean_ms = 0, p50_ms = 0, p99_ms = 0, max_ms = 0;
    size_t samples = 0;
};

struct PipelineStats {
    uint64_t captured = 0;
    uint64_t processed = 0;
    uint64_t dropped = 0;            ///< frames discarded because tracking fell behind
    uint64_t dropped_no_buffer = 0;  ///< ... of which: no free pool frame (vs. queue full)
    uint64_t skipped = 0;            ///< frames left out on purpose to hold the target fps
    uint64_t detector_runs = 0;
    double elapsed_s = 0.0;
    double capture_fps = 0.0;
    double process_fps = 0.0;
    double detector_hz = 0.0;
    double capture_fps_now = 0.0;    ///< over the last second: frames from the source...
    double process_fps_now = 0.0;    ///< ...and frames tracked (lower when skipping/dropping)
    LatencyStats frame_latency;     ///< frame read -> tracks for that frame ready
    LatencyStats detector_latency;   ///< frame read -> its detections merged into the tracker
    LatencyStats process_time;       ///< tracking-thread work per frame
    double refine_hit_rate = 0.0;    ///< successful template matches / attempts
    bool finished = false;

    [[nodiscard]] std::string report() const;
};

/// Three-thread pipeline for high frame rates:
///
///   capture thread  -> SPSC ring ->  tracking thread  -- latest frame -->  detector thread
///                                        ^                                     |
///                                        +------- detections (timestamped) ----+
///
/// The tracking thread handles every frame (Tracker::step: prediction + template
/// refinement) and merges detections whenever the detector finishes one
/// (Tracker::mergeDetections), matched at the detection frame's time. The detector only
/// ever sees the newest frame, so it never works through a backlog.
class Pipeline {
public:
    /// Called on the tracking thread for every processed frame. Keep it short.
    using FrameCallback = std::function<void(const Frame&, const Tracker&)>;
    /// Called on the tracking thread when a detection batch is merged.
    using DetectionCallback = std::function<void(const Frame&, const std::vector<Detection>&)>;

    struct Snapshot {
        FramePtr frame;
        std::vector<Track> tracks;
        std::vector<Detection> detections;  ///< latest merged batch
    };

    /// @param detector  may be null (tracking then only coasts); must outlive the pipeline.
    Pipeline(IFrameSource& source, IDetector* detector, PipelineConfig config);
    ~Pipeline();
    Pipeline(const Pipeline&) = delete;
    Pipeline& operator=(const Pipeline&) = delete;

    void setFrameCallback(FrameCallback cb) { frame_cb_ = std::move(cb); }
    void setDetectionCallback(DetectionCallback cb) { det_cb_ = std::move(cb); }

    /// Start the threads. The source must already be open.
    bool start();
    /// Ask all threads to stop and wait for them.
    void stop();
    /// Wait until the source ends and everything is processed.
    void wait();
    [[nodiscard]] bool finished() const { return finished_.load(); }

    /// Copy of the newest processed frame and its tracks (for display).
    bool latest(Snapshot& out) const;

    [[nodiscard]] PipelineStats stats() const;

    /// Live sources: change the target frame rate while running (0 = every frame the source
    /// delivers, at the rate it was opened with). The capture thread asks the source for the
    /// new rate and, whether or not the device follows, skips frames that arrive faster.
    void setTargetFps(double fps);
    [[nodiscard]] double targetFps() const { return target_fps_.load(); }

    /// Convert frames to 8-bit grayscale from the next captured frame on (or stop). Tracks
    /// carry on across the switch; their colour appearance is re-learned on grayscale.
    void setMono(bool mono) { mono_ = mono; }
    [[nodiscard]] bool mono() const { return mono_.load(); }

private:
    struct Captured {
        FramePtr frame;
        int64_t wall_ns = 0;
    };
    struct DetectJob {
        FramePtr frame;
        int64_t wall_ns = 0;
    };
    struct DetectResult {
        FramePtr frame;
        std::vector<Detection> detections;
        int64_t wall_ns = 0;
    };

    void captureLoop();
    void trackLoop();
    void detectLoop();
    void joinAll();
    void addSample(std::vector<float>& reservoir, size_t& next, float value);

    IFrameSource& source_;
    IDetector* detector_;
    PipelineConfig cfg_;
    Tracker tracker_;
    std::shared_ptr<FramePool> pool_;
    std::deque<FramePtr> recent_;  // frames already stepped, for catch-up (tracking thread only)
    SpscRing<Captured> ring_;
    LatestSlot<DetectJob> detect_slot_;

    std::mutex results_m_;
    std::vector<DetectResult> results_;

    FrameCallback frame_cb_;
    DetectionCallback det_cb_;

    std::thread capture_thread_, track_thread_, detect_thread_;
    std::atomic<bool> stop_{false};
    std::atomic<bool> finished_{false};
    std::atomic<bool> detector_busy_{false};
    std::atomic<uint64_t> captured_{0}, processed_{0}, dropped_{0}, dropped_no_buffer_{0},
        detector_runs_{0}, skipped_{0};
    std::atomic<double> target_fps_{0.0};
    std::atomic<bool> target_fps_changed_{false};
    std::atomic<bool> mono_{false};
    std::atomic<double> capture_fps_now_{0.0}, process_fps_now_{0.0};
    int64_t start_wall_ns_ = 0;
    std::atomic<int64_t> end_wall_ns_{0};

    mutable std::mutex stats_m_;
    std::vector<float> frame_lat_, det_lat_, proc_time_;
    size_t frame_lat_next_ = 0, det_lat_next_ = 0, proc_time_next_ = 0;
    uint64_t refine_attempts_ = 0, refine_hits_ = 0;

    mutable std::mutex snap_m_;
    Snapshot snapshot_;
};

}  // namespace fruitfinder
