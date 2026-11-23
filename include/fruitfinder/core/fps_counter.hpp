#pragma once

#include <cstddef>
#include <cstdint>
#include <deque>

namespace fruitfinder {

/// Measures frame rate from frame timestamps over a sliding time window.
///
/// Works from timestamps rather than wall-clock calls, so it gives the same
/// answer for live capture and for replayed recordings, at any frame rate.
class FpsCounter {
public:
    /// @param window_s  Length of the averaging window in seconds (must be > 0).
    explicit FpsCounter(double window_s = 1.0);

    /// Record one frame captured at @p t_ns (nanoseconds, monotonic).
    /// Timestamps earlier than the previous one reset the counter.
    void tick(int64_t t_ns);

    /// Frames per second over the current window; 0 until two frames are seen.
    [[nodiscard]] double fps() const;

    /// Number of timestamps currently inside the window.
    [[nodiscard]] std::size_t samples() const { return stamps_.size(); }

    void reset() { stamps_.clear(); }

private:
    int64_t window_ns_;
    std::deque<int64_t> stamps_;
};

}  // namespace fruitfinder
