#include <gtest/gtest.h>

#include <filesystem>

#include <opencv2/core.hpp>

#include "fruitfinder/detection/detection_filter.hpp"
#include "fruitfinder/detection/classical_detector.hpp"
#include "fruitfinder/detection/detection.hpp"
#include "fruitfinder/detection/detector_factory.hpp"
#include "fruitfinder/detection/eval.hpp"
#include "fruitfinder/detection/fruit.hpp"
#include "fruitfinder/detection/mono_switch_detector.hpp"
#include "fruitfinder/sources/synthetic_source.hpp"
#include "fruitfinder/tracking/track_eval.hpp"

using namespace fruitfinder;
namespace fs = std::filesystem;

namespace {

const fs::path kSourceDir = FRUIT_SOURCE_DIR;

Detection det(float x, float y, float w, float h, FruitClass c, float score) {
    Detection d;
    d.box = {x, y, w, h};
    d.cls = c;
    d.score = score;
    return d;
}

/// One object on a plain background, rendered by the synthetic source.
Frame renderSingle(const SynthObject& obj, std::vector<GroundTruth>* truth = nullptr) {
    SynthScene s;
    s.width = 320;
    s.height = 240;
    s.background = {70, 80, 75};
    s.noise_sigma = 2.0;
    s.objects = {obj};
    SyntheticSource src(s);
    EXPECT_TRUE(src.open());
    Frame f;
    EXPECT_TRUE(src.read(f));
    if (truth) {
        *truth = src.groundTruth();
    }
    return f;
}

SynthObject object(const char* label, SynthShape shape, cv::Size2f size, cv::Scalar color) {
    SynthObject o;
    o.label = label;
    o.shape = shape;
    o.size = size;
    o.color = color;
    o.position = {160, 120};
    o.velocity = {0, 0};
    return o;
}

}  // namespace

// ---------------------------------------------------------------- fruit classes

TEST(FruitClass, NamesRoundTrip) {
    for (int i = 0; i < kFruitClassCount; ++i) {
        const auto c = static_cast<FruitClass>(i);
        EXPECT_EQ(parseFruitClass(toString(c)), c);
    }
    EXPECT_EQ(parseFruitClass("Grapes"), FruitClass::Grape);
    EXPECT_EQ(parseFruitClass("blueberries"), FruitClass::Blueberry);
    EXPECT_FALSE(parseFruitClass("broccoli").has_value());
    EXPECT_FALSE(parseFruitClass("person").has_value());
}

TEST(FruitCatalog, ShippedYamlMatchesBuiltIn) {
    const auto loaded = loadFruitCatalog(kSourceDir / "config" / "fruit_catalog.yaml");
    ASSERT_TRUE(loaded.has_value());
    const FruitCatalog def = defaultFruitCatalog();
    ASSERT_EQ(loaded->fruits.size(), def.fruits.size());
    for (size_t i = 0; i < def.fruits.size(); ++i) {
        const auto& a = loaded->fruits[i];
        const auto& b = def.fruits[i];
        SCOPED_TRACE(toString(b.cls));
        EXPECT_EQ(a.cls, b.cls);
        EXPECT_EQ(a.size_mm, b.size_mm);
        EXPECT_EQ(a.classical.enabled, b.classical.enabled);
        ASSERT_EQ(a.classical.hue.size(), b.classical.hue.size());
        for (size_t h = 0; h < a.classical.hue.size(); ++h) {
            EXPECT_EQ(a.classical.hue[h].lo, b.classical.hue[h].lo);
            EXPECT_EQ(a.classical.hue[h].hi, b.classical.hue[h].hi);
        }
        EXPECT_EQ(a.classical.s_min, b.classical.s_min);
        EXPECT_EQ(a.classical.v_min, b.classical.v_min);
        EXPECT_FLOAT_EQ(a.classical.aspect_min, b.classical.aspect_min);
        EXPECT_FLOAT_EQ(a.classical.aspect_max, b.classical.aspect_max);
        EXPECT_FLOAT_EQ(a.classical.circularity_min, b.classical.circularity_min);
        EXPECT_FLOAT_EQ(a.classical.circularity_max, b.classical.circularity_max);
        EXPECT_FLOAT_EQ(a.classical.solidity_min, b.classical.solidity_min);
        EXPECT_FLOAT_EQ(a.classical.solidity_max, b.classical.solidity_max);
    }
}

// ---------------------------------------------------------------- IoU / NMS

TEST(Iou, BasicCases) {
    EXPECT_FLOAT_EQ(iou({0, 0, 10, 10}, {0, 0, 10, 10}), 1.f);
    EXPECT_FLOAT_EQ(iou({0, 0, 10, 10}, {20, 20, 5, 5}), 0.f);
    EXPECT_NEAR(iou({0, 0, 10, 10}, {5, 0, 10, 10}), 50.f / 150.f, 1e-6);
    EXPECT_FLOAT_EQ(iou({0, 0, 0, 0}, {0, 0, 0, 0}), 0.f);
}

TEST(Nms, KeepsBestOfOverlappingSameClass) {
    const auto kept = nonMaxSuppression(
        {det(0, 0, 10, 10, FruitClass::Apple, 0.6f), det(1, 1, 10, 10, FruitClass::Apple, 0.9f),
         det(50, 50, 10, 10, FruitClass::Apple, 0.5f)},
        0.5f);
    ASSERT_EQ(kept.size(), 2u);
    EXPECT_FLOAT_EQ(kept[0].score, 0.9f);
    EXPECT_FLOAT_EQ(kept[1].score, 0.5f);
}

TEST(Nms, ClassAwareVsAgnostic) {
    const std::vector<Detection> dets = {det(0, 0, 10, 10, FruitClass::Apple, 0.9f),
                                         det(0, 0, 10, 10, FruitClass::Orange, 0.8f)};
    EXPECT_EQ(nonMaxSuppression(dets, 0.5f, false).size(), 2u);
    EXPECT_EQ(nonMaxSuppression(dets, 0.5f, true).size(), 1u);
}

// ---------------------------------------------------------------- classical detector

struct SingleFruitCase {
    const char* label;
    SynthShape shape;
    cv::Size2f size;
    cv::Scalar color;
    FruitClass expected;
    float min_iou = 0.75f;  // small fruit lose a pixel or two to blur + morphology
};

void PrintTo(const SingleFruitCase& c, std::ostream* os) { *os << c.label; }

class ClassicalSingleFruit : public ::testing::TestWithParam<SingleFruitCase> {};

TEST_P(ClassicalSingleFruit, FindsTheFruitWithTheRightClass) {
    const SingleFruitCase& c = GetParam();
    std::vector<GroundTruth> truth;
    const Frame f = renderSingle(object(c.label, c.shape, c.size, c.color), &truth);
    ClassicalDetector detector(defaultFruitCatalog());
    const auto dets = detector.detect(f);
    ASSERT_EQ(dets.size(), 1u) << c.label;
    EXPECT_EQ(dets[0].cls, c.expected) << c.label << " detected as " << toString(dets[0].cls);
    EXPECT_GT(iou(dets[0].box, truth[0].box), c.min_iou) << c.label;
}

// Colours and sizes match config/scenes/fruit_mix.yaml.
INSTANTIATE_TEST_SUITE_P(
    FruitMix, ClassicalSingleFruit,
    ::testing::Values(
        SingleFruitCase{"apple", SynthShape::Ellipse, {70, 66}, {40, 40, 190}, FruitClass::Apple},
        SingleFruitCase{"orange", SynthShape::Ellipse, {68, 68}, {20, 140, 250}, FruitClass::Orange},
        SingleFruitCase{"lemon", SynthShape::Ellipse, {70, 52}, {60, 230, 245}, FruitClass::Lemon},
        SingleFruitCase{"banana", SynthShape::Banana, {170, 38}, {40, 220, 240}, FruitClass::Banana},
        SingleFruitCase{"grape", SynthShape::Cluster, {100, 125}, {110, 40, 100}, FruitClass::Grape},
        SingleFruitCase{"blueberry", SynthShape::Ellipse, {18, 18}, {120, 50, 40},
                        FruitClass::Blueberry, 0.6f},
        SingleFruitCase{"watermelon", SynthShape::Ellipse, {220, 170}, {50, 120, 40},
                        FruitClass::Watermelon}),
    [](const auto& info) { return std::string(info.param.label); });

TEST(ClassicalDetector, IgnoresPlainBackgroundAndGrayscale) {
    SynthScene s;
    s.width = 320;
    s.height = 240;
    s.noise_sigma = 4.0;
    SyntheticSource src(s);
    ASSERT_TRUE(src.open());
    Frame f;
    ASSERT_TRUE(src.read(f));
    ClassicalDetector detector(defaultFruitCatalog());
    EXPECT_TRUE(detector.detect(f).empty());

    const Frame apple = renderSingle(object("apple", SynthShape::Ellipse, {70, 66}, {40, 40, 190}));
    Frame mono = apple;
    convertImage(apple.image, PixelFormat::Mono8, mono.image);
    mono.format = PixelFormat::Mono8;
    EXPECT_FALSE(detector.supports(PixelFormat::Mono8));
    EXPECT_TRUE(detector.detect(mono).empty());
}

TEST(ClassicalDetector, FruitMixSceneScoresWell) {
    const auto scene = loadScene(kSourceDir / "config" / "scenes" / "fruit_mix.yaml");
    ASSERT_TRUE(scene.has_value());
    SyntheticSource src(*scene);
    ASSERT_TRUE(src.open());
    ClassicalDetector detector(defaultFruitCatalog());
    DetectionEvaluator eval;
    Frame f;
    for (int i = 0; i < 90; ++i) {
        ASSERT_TRUE(src.seek(i * 10));  // sample 30 s of motion, every 10th frame
        ASSERT_TRUE(src.read(f));
        eval.add(detector.detect(f), truthFromSynthetic(src.groundTruth(), f.image.size()));
    }
    // Known limits of colour rules: strawberries (red) are reported as apples, pineapple
    // and strawberry are never found, and occlusion costs recall: the watermelon is often
    // half hidden (its box then covers only the visible part), and a partly hidden banana
    // can look like a lemon.
    struct Expect {
        FruitClass cls;
        double precision, recall;
    };
    for (const Expect& e : {Expect{FruitClass::Orange, 0.9, 0.75}, Expect{FruitClass::Grape, 0.9, 0.9},
                            Expect{FruitClass::Blueberry, 0.9, 0.9}, Expect{FruitClass::Lemon, 0.85, 0.8},
                            Expect{FruitClass::Banana, 0.8, 0.65}, Expect{FruitClass::Watermelon, 0.8, 0.5}}) {
        EXPECT_GT(eval.counts(e.cls).precision(), e.precision) << toString(e.cls) << "\n" << eval.report();
        EXPECT_GT(eval.counts(e.cls).recall(), e.recall) << toString(e.cls) << "\n" << eval.report();
    }
    EXPECT_GT(eval.counts(FruitClass::Apple).recall(), 0.8) << eval.report();
    EXPECT_GT(eval.total().recall(), 0.6) << eval.report();
}

// ---------------------------------------------------------------- evaluation

TEST(DetectionEvaluator, CountsHitsMissesAndWrongClasses) {
    DetectionEvaluator eval(0.5f);
    const std::vector<TruthBox> truth = {{{0, 0, 10, 10}, FruitClass::Apple, false},
                                         {{50, 50, 10, 10}, FruitClass::Banana, false},
                                         {{90, 90, 10, 10}, FruitClass::Orange, false}};
    const std::vector<Detection> dets = {
        det(1, 1, 10, 10, FruitClass::Apple, 0.9f),    // TP
        det(0, 0, 10, 10, FruitClass::Apple, 0.5f),    // duplicate -> FP
        det(50, 50, 10, 10, FruitClass::Orange, 0.8f), // wrong class -> FP (+ banana FN)
    };
    eval.add(dets, truth);
    EXPECT_EQ(eval.counts(FruitClass::Apple).tp, 1);
    EXPECT_EQ(eval.counts(FruitClass::Apple).fp, 1);
    EXPECT_EQ(eval.counts(FruitClass::Orange).fp, 1);
    EXPECT_EQ(eval.counts(FruitClass::Orange).fn, 1);
    EXPECT_EQ(eval.counts(FruitClass::Banana).fn, 1);
    EXPECT_EQ(eval.total().tp, 1);
    EXPECT_EQ(eval.total().fp, 2);
    EXPECT_EQ(eval.total().fn, 2);
}

TEST(DetectionEvaluator, IgnoredTruthIsNeitherHitNorMiss) {
    DetectionEvaluator eval(0.5f);
    eval.add({det(0, 0, 10, 10, FruitClass::Apple, 0.9f)},
             {{{0, 0, 10, 10}, FruitClass::Apple, true}, {{40, 40, 10, 10}, FruitClass::Lemon, true}});
    EXPECT_EQ(eval.total().tp, 0);
    EXPECT_EQ(eval.total().fp, 0);
    EXPECT_EQ(eval.total().fn, 0);
}

TEST(DetectionEvaluator, CountsHitsWithoutAClass) {
    DetectionEvaluator eval(0.5f);
    eval.add({det(0, 0, 10, 10, FruitClass::Unknown, 0.9f), det(50, 50, 10, 10, FruitClass::Pear, 0.9f)},
             {{{0, 0, 10, 10}, FruitClass::Apple, false}, {{50, 50, 10, 10}, FruitClass::Pear, false}});
    EXPECT_EQ(eval.total().tp, 2);
    EXPECT_EQ(eval.counts(FruitClass::Apple).tp, 1);  // counted for the fruit it found
    EXPECT_EQ(eval.unnamedHits(), 1);
    EXPECT_NE(eval.report().find("not named (class unknown): 1 of 2 TP"), std::string::npos);
}

TEST(TruthFromSynthetic, ClipsAndIgnoresOffscreen) {
    std::vector<GroundTruth> gt(3);
    gt[0].label = "apple";
    gt[0].box = {10, 10, 20, 20};
    gt[1].label = "banana";
    gt[1].box = {-30, 10, 40, 20};  // 25% visible
    gt[2].label = "rock";           // not a fruit
    gt[2].box = {50, 50, 10, 10};
    const auto t = truthFromSynthetic(gt, {100, 100});
    ASSERT_EQ(t.size(), 2u);
    EXPECT_FALSE(t[0].ignore);
    EXPECT_TRUE(t[1].ignore);
    EXPECT_FLOAT_EQ(t[1].box.x, 0.f);
}

TEST(TruthFromSynthetic, UsesVisiblePartAndIgnoresHiddenFruit) {
    std::vector<GroundTruth> gt(2);
    gt[0].label = "apple";
    gt[0].box = {10, 10, 40, 40};
    gt[0].visible = 0.6f;               // right part behind something
    gt[0].visible_box = {10, 10, 25, 40};
    gt[1].label = "orange";
    gt[1].box = {60, 10, 30, 30};
    gt[1].visible = 0.2f;               // mostly hidden
    gt[1].visible_box = {60, 10, 8, 30};
    const auto t = truthFromSynthetic(gt, {100, 100});
    ASSERT_EQ(t.size(), 2u);
    EXPECT_FALSE(t[0].ignore);
    EXPECT_EQ(t[0].box, gt[0].visible_box);  // detectors see the visible part
    EXPECT_TRUE(t[1].ignore);
    // Trackers are scored on where the whole fruit is.
    const auto tt = trackingTruthFromSynthetic(gt, {100, 100});
    ASSERT_EQ(tt.size(), 2u);
    EXPECT_EQ(tt[0].box, gt[0].box);
    EXPECT_FALSE(tt[0].ignore);
    EXPECT_TRUE(tt[1].ignore);
}

// ---------------------------------------------------------------- factory

TEST(DetectorFactory, ParsesSpecs) {
    const FruitCatalog cat = defaultFruitCatalog();
    bool ok = false;
    EXPECT_EQ(makeDetector("none", cat, ok), nullptr);
    EXPECT_TRUE(ok);
    auto classical = makeDetector("classical", cat, ok);
    ASSERT_NE(classical, nullptr);
    EXPECT_TRUE(ok);
    EXPECT_EQ(classical->name(), "classical");
    EXPECT_EQ(makeDetector("magic", cat, ok), nullptr);
    EXPECT_FALSE(ok);
    EXPECT_EQ(makeDetector("dnn:does/not/exist.onnx", cat, ok), nullptr);
    EXPECT_FALSE(ok);
}

namespace {

/// Returns a fixed list of detections: one per (class, score) pair given.
class FixedDetector final : public IDetector {
public:
    explicit FixedDetector(std::vector<std::pair<FruitClass, float>> dets) : dets_(std::move(dets)) {}
    std::vector<Detection> detect(const Frame&) override {
        std::vector<Detection> out;
        for (const auto& [c, s] : dets_) {
            out.push_back({cv::Rect2f(0, 0, 10, 10), c, s});
        }
        return out;
    }
    bool supports(PixelFormat) const override { return true; }
    std::string name() const override { return "fixed"; }

private:
    std::vector<std::pair<FruitClass, float>> dets_;
};

DetectionFilter makeFilter() {
    return DetectionFilter(std::make_unique<FixedDetector>(std::vector<std::pair<FruitClass, float>>{
        {FruitClass::Apple, 0.9f}, {FruitClass::Banana, 0.4f}, {FruitClass::Apple, 0.6f},
        {FruitClass::Pear, 0.2f}, {FruitClass::Apple, 0.35f}}));
}

}  // namespace

TEST(DetectionFilter, PassesAllByDefault) {
    DetectionFilter f = makeFilter();
    EXPECT_EQ(f.detect(Frame{}).size(), 5u);
    EXPECT_EQ(f.name(), "fixed");
}

TEST(DetectionFilter, OneClassAndCanChange) {
    DetectionFilter f = makeFilter();
    f.setOnly(FruitClass::Apple);
    auto dets = f.detect(Frame{});
    ASSERT_EQ(dets.size(), 3u);
    for (const auto& d : dets) EXPECT_EQ(d.cls, FruitClass::Apple);
    f.setOnly(FruitClass::Grape);
    EXPECT_TRUE(f.detect(Frame{}).empty());
    f.setOnly(std::nullopt);
    EXPECT_EQ(f.detect(Frame{}).size(), 5u);
}

TEST(DetectionFilter, ConfidenceCutoff) {
    DetectionFilter f = makeFilter();
    f.setMinScore(0.4f);  // inclusive
    auto dets = f.detect(Frame{});
    ASSERT_EQ(dets.size(), 3u);
    for (const auto& d : dets) EXPECT_GE(d.score, 0.4f);
    f.setMinScore(2.f);  // clamped to 1
    EXPECT_FLOAT_EQ(f.minScore(), 1.f);
    EXPECT_TRUE(f.detect(Frame{}).empty());
}

TEST(DetectionFilter, MaxCountKeepsTheMostConfident) {
    DetectionFilter f = makeFilter();
    f.setMaxCount(2);
    auto dets = f.detect(Frame{});
    ASSERT_EQ(dets.size(), 2u);
    EXPECT_FLOAT_EQ(dets[0].score, 0.9f);
    EXPECT_FLOAT_EQ(dets[1].score, 0.6f);

    f.setOnly(FruitClass::Apple);  // the limit applies after the class and cutoff
    f.setMinScore(0.5f);
    f.setMaxCount(5);
    EXPECT_EQ(f.detect(Frame{}).size(), 2u);
    f.setMaxCount(0);  // unlimited
    f.setMinScore(0.f);
    EXPECT_EQ(f.detect(Frame{}).size(), 3u);
}

TEST(DetectionFilter, SliderIndexMapping) {
    EXPECT_FALSE(fruitChoiceFromIndex(0).has_value());
    EXPECT_EQ(fruitChoiceFromIndex(1), FruitClass::Banana);
    EXPECT_EQ(fruitChoiceFromIndex(kFruitClassCount), FruitClass::Pear);
    EXPECT_FALSE(fruitChoiceFromIndex(kFruitClassCount + 1).has_value());
    for (int i = 0; i <= kFruitClassCount; ++i) {
        EXPECT_EQ(fruitChoiceToIndex(fruitChoiceFromIndex(i)), i);
    }
}

namespace {

/// Returns one detection of its class; supports one pixel format only.
class FormatDetector final : public IDetector {
public:
    FormatDetector(FruitClass cls, PixelFormat fmt, std::string name)
        : cls_(cls), fmt_(fmt), name_(std::move(name)) {}
    std::vector<Detection> detect(const Frame&) override {
        return {det(0, 0, 10, 10, cls_, 0.9f)};
    }
    [[nodiscard]] bool supports(PixelFormat f) const override { return f == fmt_; }
    [[nodiscard]] std::string name() const override { return name_; }

private:
    FruitClass cls_;
    PixelFormat fmt_;
    std::string name_;
};

}  // namespace

TEST(MonoSwitchDetector, GrayscaleFramesGoToTheMonoDetector) {
    MonoSwitchDetector sw(
        std::make_unique<FormatDetector>(FruitClass::Apple, PixelFormat::BGR8, "colour"),
        std::make_unique<FormatDetector>(FruitClass::Banana, PixelFormat::Mono8, "grey"));
    EXPECT_TRUE(sw.supports(PixelFormat::BGR8));
    EXPECT_TRUE(sw.supports(PixelFormat::Mono8));

    Frame colour;
    colour.format = PixelFormat::BGR8;
    Frame mono;
    mono.format = PixelFormat::Mono8;
    auto d = sw.detect(colour);
    ASSERT_EQ(d.size(), 1u);
    EXPECT_EQ(d[0].cls, FruitClass::Apple);
    EXPECT_EQ(sw.name(), "colour");
    d = sw.detect(mono);
    ASSERT_EQ(d.size(), 1u);
    EXPECT_EQ(d[0].cls, FruitClass::Banana);
    EXPECT_EQ(sw.name(), "grey (mono)");
    d = sw.detect(colour);  // switching back (the viewer's m key)
    ASSERT_EQ(d.size(), 1u);
    EXPECT_EQ(d[0].cls, FruitClass::Apple);
}
