#include <gtest/gtest.h>

#include <opencv2/core.hpp>

#include "fruitfinder/core/clock.hpp"
#include "fruitfinder/core/frame.hpp"
#include "fruitfinder/core/pacer.hpp"

using namespace fruitfinder;

// ---------------------------------------------------------------- PixelFormat / Frame

TEST(PixelFormat, RoundTripsNames) {
    for (PixelFormat f : {PixelFormat::Mono8, PixelFormat::BGR8}) {
        const auto parsed = parsePixelFormat(toString(f));
        ASSERT_TRUE(parsed.has_value());
        EXPECT_EQ(*parsed, f);
    }
    EXPECT_EQ(parsePixelFormat("gray"), PixelFormat::Mono8);
    EXPECT_EQ(parsePixelFormat("color"), PixelFormat::BGR8);
    EXPECT_FALSE(parsePixelFormat("RGB16").has_value());
    EXPECT_EQ(channels(PixelFormat::Mono8), 1);
    EXPECT_EQ(channels(PixelFormat::BGR8), 3);
    EXPECT_EQ(matType(PixelFormat::BGR8), CV_8UC3);
}

TEST(ConvertImage, ConvertsBetweenFormats) {
    const cv::Mat bgr(4, 5, CV_8UC3, cv::Scalar(10, 20, 30));
    cv::Mat out;
    convertImage(bgr, PixelFormat::Mono8, out);
    EXPECT_EQ(out.type(), CV_8UC1);
    EXPECT_EQ(out.size(), bgr.size());

    cv::Mat back;
    convertImage(out, PixelFormat::BGR8, back);
    EXPECT_EQ(back.type(), CV_8UC3);

    const cv::Mat bgra(4, 5, CV_8UC4, cv::Scalar(1, 2, 3, 255));
    convertImage(bgra, PixelFormat::BGR8, out);
    EXPECT_EQ(out.type(), CV_8UC3);
}

TEST(ConvertImage, NoCopyWhenAlreadyInFormat) {
    const cv::Mat mono(3, 3, CV_8UC1, cv::Scalar(7));
    cv::Mat out;
    convertImage(mono, PixelFormat::Mono8, out);
    EXPECT_EQ(out.data, mono.data);
}

TEST(ConvertImage, RejectsNon8Bit) {
    const cv::Mat f(2, 2, CV_32FC1);
    cv::Mat out;
    EXPECT_THROW(convertImage(f, PixelFormat::Mono8, out), std::invalid_argument);
}

// ---------------------------------------------------------------- Pacer

TEST(Pacer, FirstFrameIsImmediate) {
    Pacer p(1.0);
    EXPECT_EQ(p.delayNs(secondsToNs(5.0), secondsToNs(100.0)), 0);
}

TEST(Pacer, WaitsForFrameTime) {
    Pacer p(1.0);
    const int64_t wall0 = secondsToNs(100.0);
    (void)p.delayNs(0, wall0);
    // Frame 10 ms later, no time has passed: wait 10 ms.
    EXPECT_EQ(p.delayNs(secondsToNs(0.010), wall0), secondsToNs(0.010));
    // 4 ms of wall time already passed: wait 6 ms.
    EXPECT_EQ(p.delayNs(secondsToNs(0.010), wall0 + secondsToNs(0.004)), secondsToNs(0.006));
}

TEST(Pacer, SpeedScalesDelay) {
    Pacer p(2.0);
    const int64_t wall0 = secondsToNs(1.0);
    (void)p.delayNs(0, wall0);
    EXPECT_EQ(p.delayNs(secondsToNs(0.1), wall0), secondsToNs(0.05));
}

TEST(Pacer, ZeroSpeedNeverWaits) {
    Pacer p(0.0);
    (void)p.delayNs(0, 0);
    EXPECT_EQ(p.delayNs(secondsToNs(10.0), 0), 0);
}

TEST(Pacer, ReanchorsWhenFarBehind) {
    Pacer p(1.0);
    (void)p.delayNs(0, 0);
    // Frame at 0.1 s but wall clock already at 2 s (e.g. after a pause): no wait, and the
    // next frame is paced relative to now instead of racing.
    EXPECT_EQ(p.delayNs(secondsToNs(0.1), secondsToNs(2.0)), 0);
    EXPECT_EQ(p.delayNs(secondsToNs(0.2), secondsToNs(2.0)), secondsToNs(0.1));
}

TEST(Pacer, ReanchorsWhenTimeGoesBackwards) {
    Pacer p(1.0);
    (void)p.delayNs(secondsToNs(5.0), 0);
    EXPECT_EQ(p.delayNs(secondsToNs(1.0), secondsToNs(0.5)), 0);  // seeked back
    EXPECT_EQ(p.delayNs(secondsToNs(1.5), secondsToNs(0.5)), secondsToNs(0.5));
}
