#pragma once

#include <cstdint>

namespace fruitfinder {

/// Plays file-like sources back at their recorded speed (or a multiple of it).
///
/// The first frame anchors frame time to wall time; later frames are released when
/// wall time catches up with (frame time - first frame time) / speed. If processing
/// falls behind, frames are released immediately (no sleeping) rather than drifting.
class Pacer {
public:
    explicit Pacer(double speed = 1.0) : speed_(speed) {}

    /// Nanoseconds to wait before showing a frame stamped @p frame_ns, given the current
    /// wall time @p wall_ns. Never negative. A speed <= 0 means "as fast as possible".
    [[nodiscard]] int64_t delayNs(int64_t frame_ns, int64_t wall_ns);

    /// Sleep as needed, then return. Uses the steady clock.
    void wait(int64_t frame_ns);

    /// Forget the anchor (call after seeking or pausing).
    void reset() { anchored_ = false; }

    void setSpeed(double speed) {
        speed_ = speed;
        reset();
    }
    [[nodiscard]] double speed() const { return speed_; }

private:
    double speed_;
    bool anchored_ = false;
    int64_t frame0_ns_ = 0;
    int64_t wall0_ns_ = 0;
};

}  // namespace fruitfinder
