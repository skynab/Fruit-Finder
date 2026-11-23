#pragma once

#include <chrono>
#include <cstdint>

namespace fruitfinder {

/// Monotonic timestamp in nanoseconds. Used for frames that have no hardware
/// timestamp (webcams, video files). Never goes backwards; not wall-clock time.
inline int64_t nowNs() {
    using namespace std::chrono;
    return duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count();
}

constexpr double nsToSeconds(int64_t ns) { return static_cast<double>(ns) * 1e-9; }

constexpr int64_t secondsToNs(double s) { return static_cast<int64_t>(s * 1e9); }

}  // namespace fruitfinder
