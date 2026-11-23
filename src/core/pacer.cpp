#include "fruitfinder/core/pacer.hpp"

#include <chrono>
#include <thread>

#include "fruitfinder/core/clock.hpp"

namespace fruitfinder {

int64_t Pacer::delayNs(int64_t frame_ns, int64_t wall_ns) {
    if (speed_ <= 0.0) {
        return 0;
    }
    if (!anchored_ || frame_ns < frame0_ns_) {
        anchored_ = true;
        frame0_ns_ = frame_ns;
        wall0_ns_ = wall_ns;
        return 0;
    }
    const auto due_ns =
        wall0_ns_ + static_cast<int64_t>(static_cast<double>(frame_ns - frame0_ns_) / speed_);
    if (due_ns <= wall_ns) {
        // Behind schedule. If badly behind (> 0.25 s), re-anchor so we don't race to
        // catch up after a pause or a slow frame.
        if (wall_ns - due_ns > secondsToNs(0.25)) {
            frame0_ns_ = frame_ns;
            wall0_ns_ = wall_ns;
        }
        return 0;
    }
    return due_ns - wall_ns;
}

void Pacer::wait(int64_t frame_ns) {
    const int64_t d = delayNs(frame_ns, nowNs());
    if (d > 0) {
        std::this_thread::sleep_for(std::chrono::nanoseconds(d));
    }
}

}  // namespace fruitfinder
