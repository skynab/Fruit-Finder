#include "fruitfinder/core/fps_counter.hpp"

#include <stdexcept>

#include "fruitfinder/core/clock.hpp"

namespace fruitfinder {

FpsCounter::FpsCounter(double window_s) : window_ns_(secondsToNs(window_s)) {
    if (window_ns_ <= 0) {
        throw std::invalid_argument("FpsCounter window must be positive");
    }
}

void FpsCounter::tick(int64_t t_ns) {
    if (!stamps_.empty() && t_ns < stamps_.back()) {
        stamps_.clear();  // clock went backwards (e.g. replay restarted)
    }
    stamps_.push_back(t_ns);
    while (stamps_.size() > 1 && t_ns - stamps_.front() > window_ns_) {
        stamps_.pop_front();
    }
}

double FpsCounter::fps() const {
    if (stamps_.size() < 2) {
        return 0.0;
    }
    const int64_t span_ns = stamps_.back() - stamps_.front();
    if (span_ns <= 0) {
        return 0.0;
    }
    return static_cast<double>(stamps_.size() - 1) / nsToSeconds(span_ns);
}

}  // namespace fruitfinder
