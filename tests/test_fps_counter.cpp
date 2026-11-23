#include <gtest/gtest.h>

#include <stdexcept>

#include "fruitfinder/core/clock.hpp"
#include "fruitfinder/core/fps_counter.hpp"

using fruitfinder::FpsCounter;
using fruitfinder::secondsToNs;

namespace {

// Feed @p count frames spaced at @p fps starting at @p start_ns; returns last timestamp.
int64_t feed(FpsCounter& c, double fps, int count, int64_t start_ns = 0) {
    const double dt = 1.0 / fps;
    int64_t t = start_ns;
    for (int i = 0; i < count; ++i) {
        t = start_ns + secondsToNs(i * dt);
        c.tick(t);
    }
    return t;
}

}  // namespace

TEST(FpsCounter, ZeroUntilTwoFrames) {
    FpsCounter c;
    EXPECT_DOUBLE_EQ(c.fps(), 0.0);
    c.tick(0);
    EXPECT_DOUBLE_EQ(c.fps(), 0.0);
}

TEST(FpsCounter, MeasuresWebcamRate) {
    FpsCounter c(1.0);
    feed(c, 30.0, 90);
    EXPECT_NEAR(c.fps(), 30.0, 0.05);
}

TEST(FpsCounter, MeasuresHighSpeedRate) {
    FpsCounter c(0.5);
    feed(c, 1000.0, 2000);
    EXPECT_NEAR(c.fps(), 1000.0, 0.5);
}

TEST(FpsCounter, WindowDropsOldSamples) {
    FpsCounter c(1.0);
    feed(c, 100.0, 500);
    // Only samples within the last second (plus the boundary sample) remain.
    EXPECT_LE(c.samples(), 102u);
}

TEST(FpsCounter, TracksRateChange) {
    FpsCounter c(1.0);
    const int64_t t = feed(c, 30.0, 60);
    // Switch to 240 fps for longer than one window: old 30 fps samples must age out.
    feed(c, 240.0, 480, t + secondsToNs(1.0 / 240.0));
    EXPECT_NEAR(c.fps(), 240.0, 0.5);
}

TEST(FpsCounter, ResetsWhenTimeGoesBackwards) {
    FpsCounter c(1.0);
    feed(c, 60.0, 60, secondsToNs(10.0));
    c.tick(secondsToNs(1.0));
    EXPECT_EQ(c.samples(), 1u);
    EXPECT_DOUBLE_EQ(c.fps(), 0.0);
}

TEST(FpsCounter, RejectsNonPositiveWindow) {
    EXPECT_THROW(FpsCounter(0.0), std::invalid_argument);
    EXPECT_THROW(FpsCounter(-1.0), std::invalid_argument);
}
