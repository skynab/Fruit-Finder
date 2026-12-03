#include <gtest/gtest.h>

#include <algorithm>
#include <vector>

#include <opencv2/imgproc.hpp>

#include "fruitfinder/detection/detector_factory.hpp"
#include "fruitfinder/detection/tiled_detector.hpp"

using namespace fruitfinder;

namespace {

/// Reports every bright rectangle in the image it is given as an apple, the way a model
/// would see it in a tile: a rectangle cut by the image border gets the box of the visible
/// part. With @p shrink, sides on the image border stop that many pixels short (a model's
/// box of a cut fruit often does).
class BrightBoxes final : public IDetector {
public:
    explicit BrightBoxes(float shrink = 0.f) : shrink_(shrink) {}

    std::vector<Detection> detect(const Frame& frame) override {
        ++calls;
        sizes.push_back(frame.image.size());
        cv::Mat mask = frame.image > 128;
        cv::Mat labels, stats, centroids;
        const int n = cv::connectedComponentsWithStats(mask, labels, stats, centroids);
        std::vector<Detection> out;
        for (int i = 1; i < n; ++i) {
            const int x = stats.at<int>(i, cv::CC_STAT_LEFT);
            const int y = stats.at<int>(i, cv::CC_STAT_TOP);
            const int w = stats.at<int>(i, cv::CC_STAT_WIDTH);
            const int h = stats.at<int>(i, cv::CC_STAT_HEIGHT);
            float x0 = static_cast<float>(x), y0 = static_cast<float>(y);
            float x1 = static_cast<float>(x + w), y1 = static_cast<float>(y + h);
            if (x == 0) x0 += shrink_;
            if (y == 0) y0 += shrink_;
            if (x + w == frame.image.cols) x1 -= shrink_;
            if (y + h == frame.image.rows) y1 -= shrink_;
            Detection d;
            d.box = cv::Rect2f(x0, y0, x1 - x0, y1 - y0);
            d.cls = FruitClass::Apple;
            d.score = 0.9f;
            out.push_back(d);
        }
        return out;
    }
    [[nodiscard]] bool supports(PixelFormat) const override { return true; }
    [[nodiscard]] std::string name() const override { return "bright"; }

    int calls = 0;
    std::vector<cv::Size> sizes;

private:
    float shrink_;
};

Frame monoFrame(cv::Size size, const std::vector<cv::Rect>& rects) {
    Frame f;
    f.format = PixelFormat::Mono8;
    f.image = cv::Mat(size, CV_8UC1, cv::Scalar(20));
    for (const auto& r : rects) {
        cv::rectangle(f.image, r, cv::Scalar(255), cv::FILLED);
    }
    return f;
}

std::vector<cv::Rect> boxes(std::vector<Detection> dets) {
    std::vector<cv::Rect> out;
    for (const auto& d : dets) {
        out.push_back(cv::Rect(d.box));
    }
    std::sort(out.begin(), out.end(), [](const cv::Rect& a, const cv::Rect& b) {
        return a.x != b.x ? a.x < b.x : a.y < b.y;
    });
    return out;
}

}  // namespace

TEST(TiledDetector, SpreadsTilesEvenlyWithTheOverlap) {
    EXPECT_EQ(TiledDetector::tileStarts(640, 640, 160), (std::vector<int>{0}));
    EXPECT_EQ(TiledDetector::tileStarts(500, 640, 160), (std::vector<int>{0}));
    EXPECT_EQ(TiledDetector::tileStarts(1280, 640, 160), (std::vector<int>{0, 320, 640}));
    EXPECT_EQ(TiledDetector::tileStarts(1024, 640, 160), (std::vector<int>{0, 384}));
    for (int length : {700, 1000, 1281, 1920, 4000}) {
        const auto s = TiledDetector::tileStarts(length, 640, 160);
        EXPECT_EQ(s.front(), 0);
        EXPECT_EQ(s.back(), length - 640) << length;
        for (size_t i = 1; i < s.size(); ++i) {
            EXPECT_GE(s[i - 1] + 640 - s[i], 160) << length;  // neighbours share >= overlap
        }
        // As few as that allows: one tile fewer would not keep the overlap.
        const int n = static_cast<int>(s.size());
        EXPECT_LT((n - 2) * (640 - 160), length - 640) << length;
    }
}

TEST(TiledDetector, TilesCoverTheRegionOfInterest) {
    const auto t = TiledDetector::tiles(cv::Rect(100, 200, 1000, 300), 640, 160);
    ASSERT_EQ(t.size(), 2u);
    EXPECT_EQ(t[0], cv::Rect(100, 200, 640, 300));  // clipped to the region's height
    EXPECT_EQ(t[1], cv::Rect(460, 200, 640, 300));
}

TEST(TiledDetector, OnlyInnerTileEdgesCut) {
    const cv::Size frame(1280, 1024);
    const cv::Rect tile(0, 0, 640, 640);  // left and top edges are the frame's
    EXPECT_FALSE(TiledDetector::cutByTile({0, 0, 50, 50}, tile, frame, 2.f));
    EXPECT_TRUE(TiledDetector::cutByTile({600, 100, 40, 50}, tile, frame, 2.f));   // right edge
    EXPECT_TRUE(TiledDetector::cutByTile({100, 590, 40, 49}, tile, frame, 2.f));   // within margin
    EXPECT_FALSE(TiledDetector::cutByTile({100, 590, 40, 40}, tile, frame, 2.f));
    const cv::Rect corner(640, 384, 640, 640);  // right and bottom edges are the frame's
    EXPECT_FALSE(TiledDetector::cutByTile({1200, 980, 80, 44}, corner, frame, 2.f));
    EXPECT_TRUE(TiledDetector::cutByTile({640, 980, 80, 44}, corner, frame, 2.f));
}

TEST(TiledDetector, FindsSmallFruitOnceAndBigFruitWhole) {
    // 1000x800 at tile 640 (non-DNN inner detector), overlap 160: tiles at x 0/360, y 0/160.
    const cv::Rect small_on_seam(630, 400, 20, 20);  // across the first tile's right edge
    const cv::Rect small_corner(10, 760, 16, 16);
    const cv::Rect big(200, 100, 700, 200);          // bigger than the overlap: cut in every tile
    const Frame f = monoFrame({1000, 800}, {small_on_seam, small_corner, big});
    auto inner = std::make_unique<BrightBoxes>();
    BrightBoxes* raw = inner.get();
    TiledDetector det(std::move(inner));
    const auto found = boxes(det.detect(f));
    EXPECT_EQ(found, (std::vector<cv::Rect>{small_corner, big, small_on_seam}));
    EXPECT_EQ(raw->calls, 5);  // full frame + 4 tiles
    EXPECT_EQ(raw->sizes[1], cv::Size(640, 640));
    const auto st = det.lastStats();
    EXPECT_EQ(st.tiles, 4);
    EXPECT_GT(st.cut, 0);
}

TEST(TiledDetector, DropsPiecesWhoseBoxStopsShortOfTheCut) {
    // The inner boxes stop 30 px short of a tile's inner edge: beyond the 2 % edge margin,
    // but the piece lies inside the full-frame box of the same fruit.
    const cv::Rect big(200, 100, 700, 200);
    const cv::Rect small(100, 500, 24, 24);
    const Frame f = monoFrame({1000, 800}, {big, small});
    TiledDetector det(std::make_unique<BrightBoxes>(30.f));
    const auto found = boxes(det.detect(f));
    ASSERT_EQ(found.size(), 2u);
    EXPECT_EQ(found[0], small);
    EXPECT_EQ(found[1], big);
}

TEST(TiledDetector, ZoomMakesSmallerTilesAndSmallFramesGetOnePass) {
    auto inner = std::make_unique<BrightBoxes>();
    BrightBoxes* raw = inner.get();
    TiledDetector::Options o;
    o.zoom = 2.f;  // tiles of 320 frame pixels
    TiledDetector det(std::move(inner), o);
    (void)det.detect(monoFrame({640, 480}, {{10, 10, 8, 8}}));
    EXPECT_EQ(det.lastStats().tiles, 3 * 2);  // x 0/160/320, y 0/160
    EXPECT_EQ(raw->sizes.back(), cv::Size(320, 320));

    o.zoom = 1.f;
    det.setOptions(o);
    raw->calls = 0;
    const auto found = det.detect(monoFrame({640, 480}, {{10, 10, 8, 8}}));
    EXPECT_EQ(raw->calls, 1);  // fits one tile: a plain pass
    EXPECT_EQ(det.lastStats().tiles, 0);
    EXPECT_EQ(found.size(), 1u);

    o.roi = cv::Rect(0, 400, 640, 80);  // a region: tiled even though the frame would fit
    det.setOptions(o);
    raw->calls = 0;
    (void)det.detect(monoFrame({640, 480}, {{10, 410, 8, 8}}));
    EXPECT_EQ(raw->calls, 2);
    EXPECT_EQ(raw->sizes.back(), cv::Size(640, 80));
}

TEST(TiledDetector, OneFruitKeepsOneClass) {
    // Two passes give the same small fruit different classes: only the better one stays.
    class TwoNames final : public IDetector {
    public:
        std::vector<Detection> detect(const Frame& frame) override {
            Detection d;
            const bool whole = frame.image.cols == 1000;
            d.box = whole ? cv::Rect2f(100, 100, 20, 20) : cv::Rect2f(101, 100, 20, 20);
            d.cls = whole ? FruitClass::Orange : FruitClass::Apple;
            d.score = whole ? 0.4f : 0.8f;
            if (!whole && frame.image.data != first_tile_) {
                return {};  // only the first tile (which holds the fruit) reports it
            }
            return {d};
        }
        [[nodiscard]] bool supports(PixelFormat) const override { return true; }
        [[nodiscard]] std::string name() const override { return "two names"; }
        const uchar* first_tile_ = nullptr;
    };
    const Frame f = monoFrame({1000, 800}, {});
    auto inner = std::make_unique<TwoNames>();
    inner->first_tile_ = f.image.data;  // the tile at (0, 0) starts at the frame's first pixel
    TiledDetector det(std::move(inner));
    const auto found = det.detect(f);
    ASSERT_EQ(found.size(), 1u);
    EXPECT_EQ(found[0].cls, FruitClass::Apple);
}

TEST(TiledDetector, FactorySpec) {
    bool ok = false;
    auto det = makeDetector("tiled:classical", defaultFruitCatalog(), ok);
    ASSERT_TRUE(ok);
    ASSERT_NE(det, nullptr);
    EXPECT_EQ(det->name(), "tiled + classical");
    ASSERT_NE(dynamic_cast<TiledDetector*>(det.get()), nullptr);
    det = makeDetector("tiled:none", defaultFruitCatalog(), ok);
    EXPECT_FALSE(ok);
    det = makeDetector("motion:tiled:classical", defaultFruitCatalog(), ok);
    EXPECT_TRUE(ok);
}
