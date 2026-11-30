#include <gtest/gtest.h>

#include <vector>

#include <opencv2/core.hpp>

#include "fruitfinder/tracking/tracker.hpp"
#include "fruitfinder/viz/overlay.hpp"
#include "fruitfinder/viz/roi_panel.hpp"

using namespace fruitfinder;

namespace {

Track makeTrack(uint32_t id, TrackState state, float x, float y) {
    Track t;
    t.id = id;
    t.state = state;
    t.cls = FruitClass::Apple;
    t.box = cv::Rect2f(x, y, 40.f, 40.f);
    return t;
}

}  // namespace

// A lost track coasts on its prediction; its trail must not follow that drift.
TEST(Trails, OnlyConfirmedPositionsAreRecorded) {
    TrailMap trails;
    updateTrails(trails, {makeTrack(1, TrackState::Confirmed, 100, 100)});
    updateTrails(trails, {makeTrack(1, TrackState::Confirmed, 110, 100)});
    ASSERT_EQ(trails[1].size(), 2u);

    updateTrails(trails, {makeTrack(1, TrackState::Lost, 400, 100)});  // drifting prediction
    ASSERT_EQ(trails.count(1), 1u);                                     // kept while lost...
    EXPECT_EQ(trails[1].size(), 2u);                                    // ...but not extended
    EXPECT_FLOAT_EQ(trails[1].back().x, 130.f);                         // centre of x=110, w=40

    updateTrails(trails, {makeTrack(2, TrackState::Tentative, 0, 0)});  // 1 gone, 2 not yet shown
    EXPECT_TRUE(trails.empty());
}

TEST(Trails, LengthIsCapped) {
    TrailMap trails;
    for (int i = 0; i < 10; ++i) {
        updateTrails(trails, {makeTrack(7, TrackState::Confirmed, static_cast<float>(i), 0)}, 4);
    }
    ASSERT_EQ(trails[7].size(), 4u);
    EXPECT_FLOAT_EQ(trails[7].front().x, 26.f);  // positions 6..9, centre = x + 20
}

// The minimal view draws confirmed fruit only: no lost or tentative tracks.
TEST(MinimalView, DrawsConfirmedTracksOnly) {
    const std::vector<Track> tracks = {makeTrack(1, TrackState::Confirmed, 20, 60),
                                       makeTrack(2, TrackState::Lost, 200, 60),
                                       makeTrack(3, TrackState::Tentative, 200, 140)};
    TrailMap trails;
    updateTrails(trails, tracks);
    cv::Mat img(240, 320, CV_8UC3, cv::Scalar::all(0));
    drawTracksMinimal(img, tracks, trails);
    EXPECT_GT(cv::countNonZero(img(cv::Rect(10, 30, 70, 80)).reshape(1)), 0);  // around #1
    EXPECT_EQ(cv::countNonZero(img(cv::Rect(180, 30, 100, 160)).reshape(1)), 0);  // #2, #3 area
}

// A jump of many box sizes in one step is a re-linked id: no line across the image.
TEST(MinimalView, TrailJumpLeavesAGap) {
    TrailMap trails;
    updateTrails(trails, {makeTrack(1, TrackState::Confirmed, 20, 100)});
    const std::vector<Track> now = {makeTrack(1, TrackState::Confirmed, 250, 100)};
    updateTrails(trails, now);
    cv::Mat img(240, 320, CV_8UC3, cv::Scalar::all(0));
    drawTracksMinimal(img, now, trails);
    EXPECT_EQ(cv::countNonZero(img(cv::Rect(100, 110, 120, 20)).reshape(1)), 0);  // between
    EXPECT_GT(cv::countNonZero(img(cv::Rect(250, 100, 40, 40)).reshape(1)), 0);   // the box
}

TEST(MinimalView, StatusBarStaysOnTheTopStrip) {
    cv::Mat img(120, 400, CV_8UC3, cv::Scalar::all(128));
    drawStatusBar(img, "webcam 0  |  30 fps  |  2 fruit tracked");
    EXPECT_NE(cv::mean(img.rowRange(0, 20))[0], 128.0);  // darkened strip with text
    EXPECT_EQ(cv::mean(img.rowRange(40, 120))[0], 128.0);  // rest untouched
}

// With a fruit chosen, other classes' tracks are not drawn (they linger until timeout).
TEST(MinimalView, OnlyTheChosenClassIsDrawn) {
    Track apple = makeTrack(1, TrackState::Confirmed, 20, 60);
    Track pear = makeTrack(2, TrackState::Confirmed, 200, 60);
    pear.cls = FruitClass::Pear;
    const std::vector<Track> tracks = {apple, pear};
    TrailMap trails;
    cv::Mat img(240, 320, CV_8UC3, cv::Scalar::all(0));
    drawTracksMinimal(img, tracks, trails, TrackFilter{FruitClass::Pear});
    EXPECT_EQ(cv::countNonZero(img(cv::Rect(10, 70, 60, 40)).reshape(1)), 0);   // apple box area
    EXPECT_GT(cv::countNonZero(img(cv::Rect(190, 70, 60, 40)).reshape(1)), 0);  // pear box area
}

// "Max fruit": the most confident confirmed tracks; 0 = unlimited.
TEST(MinimalView, ShownTracksAreLimitedToTheMostConfident) {
    std::vector<Track> tracks;
    const float conf[] = {0.4f, 0.9f, 0.6f, 0.8f};
    for (uint32_t i = 0; i < 4; ++i) {
        tracks.push_back(makeTrack(i + 1, TrackState::Confirmed, 50.f * static_cast<float>(i), 0));
        tracks.back().confidence = conf[i];
    }
    tracks.push_back(makeTrack(9, TrackState::Lost, 0, 100));  // never counted
    tracks.back().confidence = 1.f;

    const auto all = shownTracks(tracks, {});
    ASSERT_EQ(all.size(), 4u);
    EXPECT_EQ(all.front()->id, 2u);  // most confident first

    const auto two = shownTracks(tracks, TrackFilter{std::nullopt, 2});
    ASSERT_EQ(two.size(), 2u);
    EXPECT_EQ(two[0]->id, 2u);
    EXPECT_EQ(two[1]->id, 4u);

    tracks[1].cls = FruitClass::Pear;  // class first, then the limit
    const auto apples = shownTracks(tracks, TrackFilter{FruitClass::Apple, 2});
    ASSERT_EQ(apples.size(), 2u);
    EXPECT_EQ(apples[0]->id, 4u);
    EXPECT_EQ(apples[1]->id, 3u);
}

// ---------------------------------------------------------------------------
// Zoom panel (RoiPanel)

TEST(RoiPanel, WindowIsASquareAroundTheBoxWithAMinimumSize) {
    const cv::Rect2f w = roiWindow(cv::Rect2f(100, 50, 40, 20));
    EXPECT_FLOAT_EQ(w.width, w.height);
    EXPECT_FLOAT_EQ(w.width, 64.f);                  // longer side 40 + 30 % margin each side
    EXPECT_FLOAT_EQ(w.x + w.width / 2.f, 120.f);     // centred on the box
    EXPECT_FLOAT_EQ(w.y + w.height / 2.f, 60.f);
    EXPECT_FLOAT_EQ(roiWindow(cv::Rect2f(0, 0, 5, 5)).width, 48.f);  // distant fruit: minimum
}

TEST(RoiPanel, PanelIsASquareOnTheRight) {
    const cv::Mat view(120, 160, CV_8UC3, cv::Scalar(0, 0, 0));
    const cv::Mat image(120, 160, CV_8UC1, cv::Scalar(255));
    RoiPanel panel;
    const cv::Mat out = panel.compose(view, image, {makeTrack(3, TrackState::Confirmed, 60, 40)});
    ASSERT_EQ(out.rows, 120);
    ASSERT_EQ(out.cols, 160 + 120);
    EXPECT_EQ(out.type(), CV_8UC3);
    EXPECT_EQ(panel.primaryId(), 3u);
    // The white (grey) image fills the middle of the panel.
    EXPECT_EQ(out.at<cv::Vec3b>(60, 160 + 60), cv::Vec3b(255, 255, 255));
}

TEST(RoiPanel, NoTrackGivesAnEmptyPanel) {
    const cv::Mat view(100, 100, CV_8UC3, cv::Scalar(0, 0, 0));
    RoiPanel panel;
    const cv::Mat out = panel.compose(view, view, {makeTrack(1, TrackState::Tentative, 10, 10)});
    EXPECT_EQ(out.cols, 200);
    EXPECT_EQ(panel.primaryId(), 0u);
    EXPECT_TRUE(panel.window().empty());
}

TEST(RoiPanel, FruitAtTheEdgeIsPaddedNotClipped) {
    const cv::Mat view(100, 100, CV_8UC3, cv::Scalar(0, 0, 0));
    RoiPanel panel;
    const cv::Mat out = panel.compose(view, view, {makeTrack(1, TrackState::Confirmed, -20, 80)});
    EXPECT_EQ(out.size(), cv::Size(200, 100));
    EXPECT_LT(panel.window().x, 0.f);
}

TEST(RoiPanel, KeepsFollowingTheSameFruitWhileItIsShown) {
    const cv::Mat view(200, 200, CV_8UC3, cv::Scalar(0, 0, 0));
    RoiPanel panel;
    Track a = makeTrack(1, TrackState::Confirmed, 20, 20);
    Track b = makeTrack(2, TrackState::Confirmed, 120, 120);
    a.confidence = 0.8f;
    b.confidence = 0.6f;
    (void)panel.compose(view, view, {a, b});
    EXPECT_EQ(panel.primaryId(), 1u);  // most confident first

    a.confidence = 0.5f;               // b overtakes, but a is still shown: stay on a
    (void)panel.compose(view, view, {a, b});
    EXPECT_EQ(panel.primaryId(), 1u);

    a.state = TrackState::Lost;        // a gone: switch to the best remaining
    (void)panel.compose(view, view, {a, b});
    EXPECT_EQ(panel.primaryId(), 2u);
}

TEST(RoiPanel, WindowIsSmoothedButJumpsToANewFruit) {
    const cv::Mat view(200, 200, CV_8UC3, cv::Scalar(0, 0, 0));
    RoiPanel panel;
    (void)panel.compose(view, view, {makeTrack(1, TrackState::Confirmed, 20, 20)});
    const float x0 = panel.window().x;
    (void)panel.compose(view, view, {makeTrack(1, TrackState::Confirmed, 60, 20)});
    const float moved = panel.window().x - x0;
    EXPECT_GT(moved, 0.f);
    EXPECT_LT(moved, 40.f);            // part of the way only

    (void)panel.compose(view, view, {makeTrack(7, TrackState::Confirmed, 140, 140)});
    EXPECT_EQ(panel.primaryId(), 7u);
    EXPECT_FLOAT_EQ(panel.window().x, roiWindow(cv::Rect2f(140, 140, 40, 40)).x);
}
