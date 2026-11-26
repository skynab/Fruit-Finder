#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <numbers>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include "fruitfinder/detection/fruit_shape.hpp"
#include "fruitfinder/tracking/track_axes.hpp"

using namespace fruitfinder;

namespace {

/// A banana-like arc: centre line as points (like the synthetic scenes' bananas).
std::vector<cv::Point2f> arc(cv::Point2f c, float length, float angle_deg) {
    const float radius = length * 0.8f;
    const float sweep = length / radius;
    const float sag = radius * (1.f - std::cos(sweep / 2.f));
    const float a = angle_deg * static_cast<float>(std::numbers::pi) / 180.f;
    std::vector<cv::Point2f> pts;
    for (int i = 0; i <= 32; ++i) {
        const float s = -sweep / 2.f + sweep * static_cast<float>(i) / 32.f;
        const cv::Point2f l(radius * std::sin(s), radius * (1.f - std::cos(s)) - sag / 2.f);
        pts.push_back(c + cv::Point2f(l.x * std::cos(a) - l.y * std::sin(a),
                                      l.x * std::sin(a) + l.y * std::cos(a)));
    }
    return pts;
}

cv::Mat drawBanana(const std::vector<cv::Point2f>& spine, bool mono, int thickness = 26) {
    cv::Mat img(360, 480, CV_8UC3, cv::Scalar(70, 80, 90));
    std::vector<cv::Point> p;
    for (const auto& q : spine) p.emplace_back(cvRound(q.x), cvRound(q.y));
    cv::polylines(img, p, false, cv::Scalar(40, 220, 240), thickness, cv::LINE_AA);  // yellow
    if (mono) {
        cv::Mat g;
        cv::cvtColor(img, g, cv::COLOR_BGR2GRAY);
        return g;
    }
    return img;
}

cv::Rect2f boundsOf(const std::vector<cv::Point2f>& spine, float pad) {
    cv::Rect2f r = cv::boundingRect(spine);
    return {r.x - pad, r.y - pad, r.width + 2 * pad, r.height + 2 * pad};
}

/// Distance from @p p to the polyline.
float distToSpine(cv::Point2f p, const std::vector<cv::Point2f>& s) {
    float best = 1e9f;
    for (size_t i = 1; i < s.size(); ++i) {
        const cv::Point2f a = s[i - 1], d = s[i] - a;
        const float t = std::clamp((p - a).dot(d) / d.dot(d), 0.f, 1.f);
        best = std::min(best, static_cast<float>(cv::norm(p - (a + d * t))));
    }
    return best;
}

float angleDiff(float a, float b) {
    float d = std::fmod(std::abs(a - b), 360.f);
    return d > 180.f ? 360.f - d : d;
}

}  // namespace

// The points lie on the curved centre line, the ends near the tips, in colour and grey,
// at any rotation.
TEST(FruitAxis, FollowsACurvedBanana) {
    for (bool mono : {false, true}) {
        for (float angle : {0.f, 35.f, 90.f, 150.f, -60.f}) {
            SCOPED_TRACE(cv::format("mono %d angle %.0f", mono, angle));
            const auto spine = arc({240, 180}, 200, angle);
            const cv::Mat img = drawBanana(spine, mono);
            const auto axis = estimateAxis(img, boundsOf(spine, 13), FruitClass::Banana, 4);
            ASSERT_TRUE(axis.has_value());
            ASSERT_EQ(axis->points.size(), 4u);
            for (size_t i = 0; i < axis->points.size(); ++i) {
                // Inner points on the centre line; the tips may sit out on the stroke's round
                // caps (half the 26 px width past the line's ends).
                const bool tip = i == 0 || i + 1 == axis->points.size();
                EXPECT_LT(distToSpine(axis->points[i], spine), tip ? 16.f : 4.f) << "point " << i;
            }
            // Tips within a few px of the drawn ends (the stroke's round caps add ~half its width).
            const cv::Point2f e0 = spine.front(), e1 = spine.back();
            const cv::Point2f a = axis->points.front(), b = axis->points.back();
            const double tip_err = std::min(cv::norm(a - e0) + cv::norm(b - e1),
                                           cv::norm(a - e1) + cv::norm(b - e0));
            EXPECT_LT(tip_err, 2 * 16.0);
            // Direction tip to tip matches the drawn chord (either way round).
            const cv::Point2f chord = e1 - e0;
            const float truth = std::atan2(chord.y, chord.x) * 180.f / static_cast<float>(std::numbers::pi);
            EXPECT_LT(std::min(angleDiff(axis->angle_deg, truth), angleDiff(axis->angle_deg, truth + 180.f)), 5.f);
        }
    }
}

TEST(FruitAxis, NoAxisForRoundOrMissingFruit) {
    cv::Mat img(200, 200, CV_8UC3, cv::Scalar(70, 80, 90));
    cv::circle(img, {100, 100}, 40, cv::Scalar(40, 220, 240), cv::FILLED);
    EXPECT_FALSE(estimateAxis(img, {55, 55, 90, 90}, FruitClass::Banana).has_value());  // round
    EXPECT_FALSE(hasAxis(FruitClass::Apple));
    EXPECT_TRUE(hasAxis(FruitClass::Banana));
    EXPECT_FALSE(estimateAxis(cv::Mat(), {0, 0, 10, 10}, FruitClass::Banana).has_value());
    EXPECT_FALSE(estimateAxis(img, {500, 500, 20, 20}, FruitClass::Banana).has_value());  // off-image
}

TEST(FruitAxis, ThreePointsWork) {
    const auto spine = arc({240, 180}, 200, 20);
    const auto axis = estimateAxis(drawBanana(spine, false), boundsOf(spine, 13), FruitClass::Banana, 3);
    ASSERT_TRUE(axis.has_value());
    ASSERT_EQ(axis->points.size(), 3u);
    EXPECT_LT(distToSpine(axis->points[1], spine), 4.f);  // the middle point sits on the curve
}

// Turning the banana by 170 degrees in small steps must not flip which tip is first.
TEST(TrackAxes, KeepsTipOrderAcrossFrames) {
    TrackAxes axes(4);
    Track t;
    t.id = 5;
    t.cls = FruitClass::Banana;
    t.state = TrackState::Confirmed;
    for (int step = 0; step <= 17; ++step) {
        const float angle = 10.f * static_cast<float>(step);
        const auto spine = arc({240, 180}, 200, angle);
        t.box = boundsOf(spine, 13);
        const auto& out = axes.update(drawBanana(spine, false), {t});
        ASSERT_EQ(out.count(5), 1u) << "step " << step;
        const auto& pts = out.at(5).points;
        // Tip 1 always tracks the same end of the arc (spine.front()).
        EXPECT_LT(cv::norm(pts.front() - spine.front()), cv::norm(pts.front() - spine.back()))
            << "step " << step;
    }
    // A track that is not a banana gets nothing; a gone track is forgotten.
    Track apple = t;
    apple.id = 6;
    apple.cls = FruitClass::Apple;
    EXPECT_EQ(axes.update(cv::Mat(360, 480, CV_8UC3, cv::Scalar::all(0)), {apple}).count(6), 0u);
}
