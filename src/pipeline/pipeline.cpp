#include "fruitfinder/pipeline/pipeline.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <numeric>

#include "fruitfinder/core/clock.hpp"
#include "fruitfinder/core/fps_counter.hpp"
#include "fruitfinder/core/log.hpp"
#include "fruitfinder/core/pacer.hpp"
#include "fruitfinder/platform/thread_util.hpp"

namespace fruitfinder {

namespace {

constexpr size_t kReservoir = 20000;  // latency samples kept for percentiles

LatencyStats summarize(std::vector<float> v) {
    LatencyStats s;
    s.samples = v.size();
    if (v.empty()) {
        return s;
    }
    std::sort(v.begin(), v.end());
    s.mean_ms = std::accumulate(v.begin(), v.end(), 0.0) / static_cast<double>(v.size());
    s.p50_ms = v[v.size() / 2];
    s.p99_ms = v[std::min(v.size() - 1, (v.size() * 99) / 100)];
    s.max_ms = v.back();
    return s;
}

void shortPause() { std::this_thread::sleep_for(std::chrono::microseconds(200)); }

}  // namespace

std::string PipelineStats::report() const {
    std::string r = cv::format("Pipeline: %llu captured, %llu processed, %llu dropped in %.2f s\n",
                               static_cast<unsigned long long>(captured),
                               static_cast<unsigned long long>(processed),
                               static_cast<unsigned long long>(dropped), elapsed_s);
    if (skipped > 0) {
        r += cv::format("  skipped %llu frames to hold the target frame rate\n",
                        static_cast<unsigned long long>(skipped));
    }
    if (dropped > 0) {
        r += cv::format("  drops: %llu queue full, %llu no free frame buffer\n",
                        static_cast<unsigned long long>(dropped - dropped_no_buffer),
                        static_cast<unsigned long long>(dropped_no_buffer));
    }
    r += cv::format("  rates: capture %.1f fps, tracking %.1f fps, detector %.1f Hz (%llu runs)\n",
                    capture_fps, process_fps, detector_hz,
                    static_cast<unsigned long long>(detector_runs));
    const auto line = [](const char* name, const LatencyStats& l) {
        return cv::format("  %-18s mean %7.3f  p50 %7.3f  p99 %7.3f  max %7.3f ms  (%zu)\n", name,
                          l.mean_ms, l.p50_ms, l.p99_ms, l.max_ms, l.samples);
    };
    r += line("frame latency", frame_latency);
    r += line("detector latency", detector_latency);
    r += line("tracking work", process_time);
    r += cv::format("  template refinement success: %.1f%%\n", refine_hit_rate * 100.0);
    return r;
}

Pipeline::Pipeline(IFrameSource& source, IDetector* detector, PipelineConfig config)
    : source_(source),
      detector_(detector),
      cfg_(std::move(config)),
      tracker_(cfg_.tracker),
      ring_(cfg_.queue_capacity) {
    target_fps_ = std::max(0.0, cfg_.target_fps);
    mono_ = cfg_.mono;
}

void Pipeline::setTargetFps(double fps) {
    target_fps_ = std::max(0.0, fps);
    target_fps_changed_ = true;
}

Pipeline::~Pipeline() { stop(); }

bool Pipeline::start() {
    if (capture_thread_.joinable()) {
        return false;
    }
    // Ring + catch-up window + one frame in tracking, one at the detector, one in results,
    // one in the snapshot, and a little slack.
    const double fps = std::max(source_.nominalFps() > 0.0 ? source_.nominalFps() : 120.0,
                                target_fps_.load());
    const size_t window = static_cast<size_t>(
        std::min(2048.0, std::ceil(std::max(0.0, cfg_.catchup_window_s) * fps)));
    const size_t pool_size = ring_.capacity() + window + 8;
    pool_ = FramePool::create(pool_size, source_.resolution(), source_.format());
    const double mb = static_cast<double>(pool_size) * source_.resolution().area() *
                      channels(source_.format()) / (1024.0 * 1024.0);
    logInfo(cv::format("Frame pool: %zu frames (%.0f MB), catch-up window %zu frames", pool_size,
                       mb, window));
    recent_.clear();
    stop_ = false;
    finished_ = false;
    start_wall_ns_ = nowNs();
    end_wall_ns_ = 0;
    frame_lat_.clear();
    det_lat_.clear();
    proc_time_.clear();
    capture_thread_ = std::thread([this] { captureLoop(); });
    track_thread_ = std::thread([this] { trackLoop(); });
    if (detector_ && !cfg_.detect_every_frame) {
        detect_thread_ = std::thread([this] { detectLoop(); });
    }
    return true;
}

void Pipeline::joinAll() {
    if (capture_thread_.joinable()) {
        capture_thread_.join();
    }
    ring_.close();
    if (track_thread_.joinable()) {
        track_thread_.join();
    }
    detect_slot_.close();
    if (detect_thread_.joinable()) {
        detect_thread_.join();
    }
}

void Pipeline::stop() {
    stop_ = true;
    joinAll();
}

void Pipeline::wait() { joinAll(); }

void Pipeline::addSample(std::vector<float>& reservoir, size_t& next, float value) {
    if (reservoir.size() < kReservoir) {
        reservoir.push_back(value);
    } else {
        reservoir[next] = value;  // ring overwrite: keeps the most recent samples
        next = (next + 1) % kReservoir;
    }
}

// ---------------------------------------------------------------------------- capture

void Pipeline::captureLoop() {
    platform::setCurrentThreadName("ff-capture");
    if (cfg_.thread_priorities) {
        platform::setCurrentThreadPriority(platform::ThreadPriority::High);
    }
    const bool live = source_.isLive();
    Pacer pacer(cfg_.playback_speed);
    Frame scratch;  // used to keep a live source flowing when no pooled frame is free
    FpsCounter capture_rate;

    // Target frame rate (live sources): keep a frame when it reaches the next due time, then
    // move the due time on by one interval. A 30 fps camera with a 20 fps target keeps two
    // frames out of three. 0 = keep everything.
    const double opened_fps = source_.nominalFps();  // what 0 ("camera's own rate") restores
    double target = live ? target_fps_.load() : 0.0;
    int64_t next_due = -1;

    while (!stop_) {
        if (live && target_fps_changed_.exchange(false)) {
            target = target_fps_.load();
            const double ask = target > 0.0 ? target : opened_fps;
            if (ask > 0.0) {
                source_.requestFrameRate(ask);  // on this thread, between reads
            }
            next_due = -1;
        }
        FramePtr f = pool_->acquire();
        if (!f) {
            if (live && cfg_.drop_when_full) {
                if (!source_.read(scratch)) {
                    break;
                }
                ++captured_;
                capture_rate.tick(scratch.t_ns);
                capture_fps_now_ = capture_rate.fps();
                ++dropped_;
                ++dropped_no_buffer_;
                continue;
            }
            shortPause();
            continue;
        }
        if (!source_.read(*f)) {
            break;
        }
        ++captured_;
        capture_rate.tick(f->t_ns);
        capture_fps_now_ = capture_rate.fps();
        if (target > 0.0) {
            const int64_t interval = secondsToNs(1.0 / target);
            const int64_t t = f->t_ns;
            // Keep the frame nearest each due time: up to half a camera frame (or half the
            // target interval) early still counts, which also absorbs timestamp jitter.
            // Far before the last kept frame means the clock restarted, so start over.
            const double source_fps = capture_rate.fps() > 0.0 ? capture_rate.fps() : opened_fps;
            const int64_t period = source_fps > 0.0 ? secondsToNs(1.0 / source_fps) : interval;
            const int64_t early_ok = std::min(interval, period) / 2;
            if (next_due >= 0 && t < next_due - early_ok && t >= next_due - 2 * interval) {
                ++skipped_;
                continue;  // f goes back to the pool
            }
            next_due = (next_due < 0 || t < next_due - 2 * interval || t - next_due > interval)
                           ? t + interval   // first frame, restart, or a long gap: resync
                           : next_due + interval;
        }
        if (!live && cfg_.playback_speed > 0.0) {
            pacer.wait(f->t_ns);
        }
        if (mono_.load(std::memory_order_relaxed) && f->format != PixelFormat::Mono8) {
            convertImage(f->image, PixelFormat::Mono8, f->image);
            f->format = PixelFormat::Mono8;
        }
        Captured item{std::move(f), nowNs()};
        if (!ring_.tryPush(std::move(item))) {
            if (cfg_.drop_when_full) {
                ++dropped_;
            } else {
                while (!stop_ && !ring_.tryPush(std::move(item))) {
                    shortPause();
                }
            }
        }
        if (cfg_.max_frames > 0 && captured_.load() >= static_cast<uint64_t>(cfg_.max_frames)) {
            break;
        }
    }
    ring_.close();
}

// ---------------------------------------------------------------------------- tracking

void Pipeline::trackLoop() {
    platform::setCurrentThreadName("ff-track");
    if (cfg_.thread_priorities) {
        platform::setCurrentThreadPriority(platform::ThreadPriority::High);
    }
    const int64_t min_detect_interval =
        cfg_.max_detect_hz > 0.0 ? secondsToNs(1.0 / cfg_.max_detect_hz) : 0;
    const int64_t snapshot_interval =
        cfg_.snapshot_hz > 0.0 ? secondsToNs(1.0 / cfg_.snapshot_hz) : 0;
    int64_t last_detect_post = 0;
    int64_t last_snapshot = 0;
    std::vector<Detection> last_dets;
    std::vector<DetectResult> pending;

    FpsCounter process_rate;
    Captured item;
    while (ring_.popWait(item)) {
        const int64_t t0 = nowNs();
        const Frame& frame = *item.frame;

        // Time went backwards (looped file, restarted camera or stream): the tracker resets
        // itself, and frames and detections from the old timeline must go too. Otherwise
        // the catch-up window (trimmed by timestamp) would never release them and the
        // frame pool would run dry.
        const bool time_jumped = !recent_.empty() && frame.t_ns < recent_.back()->t_ns;
        if (time_jumped) {
            recent_.clear();
        }

        // 1. Fold in detections that finished since the last frame (computed on older frames).
        {
            const std::lock_guard<std::mutex> lock(results_m_);
            pending.swap(results_);
        }
        if (time_jumped) {
            pending.clear();
        }
        for (auto& r : pending) {
            if (r.frame->t_ns > frame.t_ns) {
                continue;  // computed on a frame from before a time jump
            }
            std::vector<const Frame*> newer;
            for (const auto& rf : recent_) {
                if (rf->t_ns > r.frame->t_ns) {
                    newer.push_back(rf.get());
                }
            }
            tracker_.mergeDetections(r.detections, *r.frame, newer);
            if (det_cb_) {
                det_cb_(*r.frame, r.detections);
            }
            const std::lock_guard<std::mutex> lock(stats_m_);
            addSample(det_lat_, det_lat_next_, static_cast<float>(nsToSeconds(nowNs() - r.wall_ns) * 1e3));
            last_dets = std::move(r.detections);
        }
        pending.clear();

        // 2. Advance every track to this frame and refine it.
        tracker_.step(frame);
        recent_.push_back(item.frame);
        const int64_t window_ns = secondsToNs(cfg_.catchup_window_s);
        while (!recent_.empty() && frame.t_ns - recent_.front()->t_ns > window_ns) {
            recent_.pop_front();
        }

        // 3. Detection: inline, or hand the newest frame to the detector thread.
        if (detector_ && cfg_.detect_every_frame) {
            auto dets = detector_->detect(frame);
            ++detector_runs_;
            tracker_.mergeDetections(dets, frame);
            if (det_cb_) {
                det_cb_(frame, dets);
            }
            last_dets = std::move(dets);
        } else if (detector_ && !detector_busy_.load() &&
                   (min_detect_interval == 0 || t0 - last_detect_post >= min_detect_interval)) {
            detector_busy_ = true;
            last_detect_post = t0;
            detect_slot_.put(DetectJob{item.frame, item.wall_ns});
        }

        if (frame_cb_) {
            frame_cb_(frame, tracker_);
        }

        const int64_t t1 = nowNs();
        if (snapshot_interval == 0 || t1 - last_snapshot >= snapshot_interval) {
            const std::lock_guard<std::mutex> lock(snap_m_);
            snapshot_.frame = item.frame;
            snapshot_.tracks = tracker_.tracks();
            snapshot_.detections = last_dets;
            last_snapshot = t1;
        }
        ++processed_;
        process_rate.tick(frame.t_ns);
        process_fps_now_ = process_rate.fps();
        {
            const std::lock_guard<std::mutex> lock(stats_m_);
            addSample(frame_lat_, frame_lat_next_, static_cast<float>(nsToSeconds(t1 - item.wall_ns) * 1e3));
            addSample(proc_time_, proc_time_next_, static_cast<float>(nsToSeconds(t1 - t0) * 1e3));
            refine_attempts_ += static_cast<uint64_t>(tracker_.lastRefineAttempts());
            refine_hits_ += static_cast<uint64_t>(tracker_.lastRefineHits());
        }
        item = Captured{};  // release the frame back to the pool promptly
    }
    end_wall_ns_ = nowNs();
    recent_.clear();
    {
        // Keep the final state visible.
        const std::lock_guard<std::mutex> lock(snap_m_);
        snapshot_.tracks = tracker_.tracks();
    }
    finished_ = true;
    detect_slot_.close();
}

// ---------------------------------------------------------------------------- detection

void Pipeline::detectLoop() {
    platform::setCurrentThreadName("ff-detect");
    DetectJob job;
    while (detect_slot_.take(job)) {
        auto dets = detector_->detect(*job.frame);
        ++detector_runs_;
        {
            const std::lock_guard<std::mutex> lock(results_m_);
            results_.push_back(DetectResult{std::move(job.frame), std::move(dets), job.wall_ns});
        }
        detector_busy_ = false;
        job = DetectJob{};
    }
}

// ---------------------------------------------------------------------------- queries

bool Pipeline::latest(Snapshot& out) const {
    const std::lock_guard<std::mutex> lock(snap_m_);
    if (!snapshot_.frame) {
        return false;
    }
    out = snapshot_;
    return true;
}

PipelineStats Pipeline::stats() const {
    PipelineStats s;
    s.captured = captured_.load();
    s.processed = processed_.load();
    s.dropped = dropped_.load();
    s.dropped_no_buffer = dropped_no_buffer_.load();
    s.detector_runs = detector_runs_.load();
    s.skipped = skipped_.load();
    s.capture_fps_now = capture_fps_now_.load();
    s.process_fps_now = process_fps_now_.load();
    const int64_t end = end_wall_ns_.load() > 0 ? end_wall_ns_.load() : nowNs();
    s.elapsed_s = start_wall_ns_ > 0 ? nsToSeconds(end - start_wall_ns_) : 0.0;
    if (s.elapsed_s > 0.0) {
        s.capture_fps = static_cast<double>(s.captured) / s.elapsed_s;
        s.process_fps = static_cast<double>(s.processed) / s.elapsed_s;
        s.detector_hz = static_cast<double>(s.detector_runs) / s.elapsed_s;
    }
    {
        const std::lock_guard<std::mutex> lock(stats_m_);
        s.frame_latency = summarize(frame_lat_);
        s.detector_latency = summarize(det_lat_);
        s.process_time = summarize(proc_time_);
        s.refine_hit_rate =
            refine_attempts_ > 0 ? static_cast<double>(refine_hits_) / static_cast<double>(refine_attempts_) : 0.0;
    }
    s.finished = finished_.load();
    return s;
}

}  // namespace fruitfinder
