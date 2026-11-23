#include <gtest/gtest.h>

#include <fstream>

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/videoio.hpp>

#include "fruitfinder/io/recording.hpp"
#include "fruitfinder/sources/opencv_sources.hpp"
#include "fruitfinder/sources/replay_source.hpp"
#include "fruitfinder/sources/source_factory.hpp"
#include "fruitfinder/sources/synthetic_source.hpp"
#include "test_utils.hpp"

using namespace fruitfinder;
namespace fs = std::filesystem;

namespace {

bool sameImage(const cv::Mat& a, const cv::Mat& b) {
    if (a.size() != b.size() || a.type() != b.type()) {
        return false;
    }
    cv::Mat diff;
    cv::absdiff(a, b, diff);
    return cv::countNonZero(diff.reshape(1)) == 0;
}

}  // namespace

// ---------------------------------------------------------------- source specs

TEST(SourceSpec, ParsesPrefixes) {
    auto s = parseSourceSpec("webcam");
    ASSERT_TRUE(s);
    EXPECT_EQ(s->kind, SourceSpec::Kind::Webcam);
    EXPECT_EQ(s->arg, "0");

    s = parseSourceSpec("webcam:2");
    ASSERT_TRUE(s);
    EXPECT_EQ(s->arg, "2");

    s = parseSourceSpec("video:C:\\clips\\apples.mp4");  // keeps the drive-letter colon
    ASSERT_TRUE(s);
    EXPECT_EQ(s->kind, SourceSpec::Kind::Video);
    EXPECT_EQ(s->arg, "C:\\clips\\apples.mp4");

    s = parseSourceSpec("synthetic");
    ASSERT_TRUE(s);
    EXPECT_EQ(s->kind, SourceSpec::Kind::Synthetic);
    EXPECT_TRUE(s->arg.empty());

    s = parseSourceSpec("replay:recordings/rec_1");
    ASSERT_TRUE(s);
    EXPECT_EQ(s->kind, SourceSpec::Kind::Replay);
}

TEST(SourceSpec, RejectsBadInput) {
    EXPECT_FALSE(parseSourceSpec(""));
    EXPECT_FALSE(parseSourceSpec("video:"));
    EXPECT_FALSE(parseSourceSpec("webcam:front"));
    EXPECT_FALSE(parseSourceSpec("definitely/not/a/real/path.xyz"));
}

TEST(SourceSpec, GuessesFromBareValues) {
    test::TempDir tmp;
    EXPECT_EQ(parseSourceSpec("1")->kind, SourceSpec::Kind::Webcam);
    EXPECT_EQ(parseSourceSpec(tmp.path().string())->kind, SourceSpec::Kind::Images);

    std::ofstream(tmp.path() / "recording.yaml") << "%YAML:1.0\n---\n";
    EXPECT_EQ(parseSourceSpec(tmp.path().string())->kind, SourceSpec::Kind::Replay);

    std::ofstream(tmp.path() / "scene.yaml") << "%YAML:1.0\n---\n";
    EXPECT_EQ(parseSourceSpec((tmp.path() / "scene.yaml").string())->kind,
              SourceSpec::Kind::Synthetic);

    std::ofstream(tmp.path() / "clip.mp4") << "x";
    EXPECT_EQ(parseSourceSpec((tmp.path() / "clip.mp4").string())->kind,
              SourceSpec::Kind::Video);
}

TEST(SourceSpec, BackendNames) {
    EXPECT_EQ(parseCaptureBackend("any"), cv::CAP_ANY);
    EXPECT_EQ(parseCaptureBackend("v4l2"), cv::CAP_V4L2);
    EXPECT_EQ(parseCaptureBackend("avfoundation"), cv::CAP_AVFOUNDATION);
    EXPECT_FALSE(parseCaptureBackend("firewire").has_value());
}

TEST(SourceFactory, MakesSyntheticSource) {
    const auto spec = parseSourceSpec("synthetic");
    ASSERT_TRUE(spec);
    auto src = makeSource(*spec, {});
    ASSERT_NE(src, nullptr);
    ASSERT_TRUE(src->open());
    Frame f;
    EXPECT_TRUE(src->read(f));
    EXPECT_FALSE(src->isLive());
}

// ---------------------------------------------------------------- image folders

TEST(NaturalSort, OrdersNumbersByValue) {
    EXPECT_TRUE(naturalLess("frame2.png", "frame10.png"));
    EXPECT_FALSE(naturalLess("frame10.png", "frame2.png"));
    EXPECT_TRUE(naturalLess("img_007.png", "img_08.png"));
    EXPECT_TRUE(naturalLess("a.png", "b.png"));
    EXPECT_TRUE(naturalLess("Apple1", "apple2"));
}

TEST(ImageSequenceSource, ReadsInNaturalOrderWithTimestamps) {
    test::TempDir tmp;
    for (int i : {10, 2, 1}) {
        const cv::Mat img(8, 12, CV_8UC1, cv::Scalar(i * 10));
        ASSERT_TRUE(cv::imwrite((tmp.path() / cv::format("frame%d.png", i)).string(), img));
    }
    std::ofstream(tmp.path() / "notes.txt") << "ignored";

    ImageSequenceSource src(tmp.path(), 50.0);
    ASSERT_TRUE(src.open());
    EXPECT_EQ(src.frameCount(), 3);
    EXPECT_EQ(src.format(), PixelFormat::Mono8);
    EXPECT_EQ(src.resolution(), cv::Size(12, 8));

    Frame f;
    const int expected[] = {10, 20, 100};
    for (int i = 0; i < 3; ++i) {
        ASSERT_TRUE(src.read(f));
        EXPECT_EQ(f.image.at<uint8_t>(0, 0), expected[i]);
        EXPECT_EQ(f.t_ns, static_cast<int64_t>(i) * 20'000'000);
    }
    EXPECT_FALSE(src.read(f));

    ASSERT_TRUE(src.seek(1));
    ASSERT_TRUE(src.read(f));
    EXPECT_EQ(f.image.at<uint8_t>(0, 0), 20);
}

TEST(ImageSequenceSource, FailsOnEmptyFolder) {
    test::TempDir tmp;
    ImageSequenceSource src(tmp.path(), 30.0);
    EXPECT_FALSE(src.open());
}

// ---------------------------------------------------------------- recording / replay

TEST(Recording, RoundTripIsExact) {
    test::TempDir tmp;
    const fs::path dir = tmp.path() / "rec";

    SynthScene scene = defaultScene();
    scene.fps = 240;
    scene.frames = 12;
    scene.noise_sigma = 3.0;
    SyntheticSource src(scene);
    ASSERT_TRUE(src.open());

    std::vector<Frame> original;
    {
        Recorder rec;
        ASSERT_TRUE(rec.open(dir, {src.resolution(), src.format(), src.nominalFps(),
                                   src.describe()}));
        Frame f;
        while (src.read(f)) {
            f.id += 1000;  // make sure ids are carried, not re-numbered
            f.camera = 3;
            ASSERT_TRUE(rec.write(f));
            original.push_back(f);
        }
        EXPECT_EQ(rec.framesWritten(), 12);
    }

    ReplaySource replay(dir);
    ASSERT_TRUE(replay.open());
    EXPECT_EQ(replay.frameCount(), 12);
    EXPECT_EQ(replay.format(), PixelFormat::BGR8);
    EXPECT_EQ(replay.resolution(), cv::Size(scene.width, scene.height));
    EXPECT_DOUBLE_EQ(replay.nominalFps(), 240.0);

    Frame f;
    for (const Frame& o : original) {
        ASSERT_TRUE(replay.read(f));
        EXPECT_EQ(f.id, o.id);
        EXPECT_EQ(f.camera, 3);
        EXPECT_EQ(f.t_ns, o.t_ns);
        EXPECT_TRUE(sameImage(f.image, o.image));
    }
    EXPECT_FALSE(replay.read(f));

    ASSERT_TRUE(replay.seek(5));
    ASSERT_TRUE(replay.read(f));
    EXPECT_EQ(f.t_ns, original[5].t_ns);
}

TEST(Recording, MonoRoundTrip) {
    test::TempDir tmp;
    SynthScene scene = defaultScene();
    scene.format = PixelFormat::Mono8;
    scene.frames = 3;
    SyntheticSource src(scene);
    ASSERT_TRUE(src.open());
    Frame f;
    std::vector<cv::Mat> imgs;
    {
        Recorder rec;
        ASSERT_TRUE(rec.open(tmp.path() / "mono", {src.resolution(), PixelFormat::Mono8,
                                                   src.nominalFps(), "test"}));
        while (src.read(f)) {
            ASSERT_TRUE(rec.write(f));
            imgs.push_back(f.image);
        }
    }
    ReplaySource replay(tmp.path() / "mono");
    ASSERT_TRUE(replay.open());
    EXPECT_EQ(replay.format(), PixelFormat::Mono8);
    for (const auto& img : imgs) {
        ASSERT_TRUE(replay.read(f));
        EXPECT_EQ(f.image.type(), CV_8UC1);
        EXPECT_TRUE(sameImage(f.image, img));
    }
}

TEST(Recording, RefusesToOverwrite) {
    test::TempDir tmp;
    const RecordingInfo info{{4, 4}, PixelFormat::Mono8, 30.0, "test"};
    {
        Recorder rec;
        ASSERT_TRUE(rec.open(tmp.path() / "rec", info));
    }
    Recorder again;
    EXPECT_FALSE(again.open(tmp.path() / "rec", info));
}

TEST(Recording, TimestampedDirIsUnique) {
    test::TempDir tmp;
    const fs::path a = timestampedRecordingDir(tmp.path());
    fs::create_directories(a);
    const fs::path b = timestampedRecordingDir(tmp.path());
    EXPECT_NE(a, b);
    EXPECT_EQ(a.parent_path(), tmp.path());
}

TEST(ReplaySource, FailsOnNonRecording) {
    test::TempDir tmp;
    ReplaySource replay(tmp.path());
    EXPECT_FALSE(replay.open());
}

// ---------------------------------------------------------------- video files

TEST(VideoFileSource, ReadsFramesWithDeterministicTimestamps) {
    test::TempDir tmp;
    const fs::path path = tmp.path() / "clip.avi";
    const cv::Size size(64, 48);
    {
        // OpenCV's built-in MJPEG writer works on every platform without FFmpeg.
        cv::VideoWriter writer(path.string(), cv::CAP_OPENCV_MJPEG,
                               cv::VideoWriter::fourcc('M', 'J', 'P', 'G'), 25.0, size);
        if (!writer.isOpened()) {
            GTEST_SKIP() << "No MJPEG writer available";
        }
        for (int i = 0; i < 10; ++i) {
            writer.write(cv::Mat(size, CV_8UC3, cv::Scalar(i * 20, 100, 200)));
        }
    }
    VideoFileSource src(path);
    if (!src.open()) {
        GTEST_SKIP() << "No backend can read MJPEG AVI here";
    }
    EXPECT_FALSE(src.isLive());
    EXPECT_NEAR(src.nominalFps(), 25.0, 0.01);
    Frame f;
    int n = 0;
    while (src.read(f)) {
        EXPECT_EQ(f.image.size(), size);
        EXPECT_EQ(f.t_ns, static_cast<int64_t>(n) * 40'000'000);
        ++n;
    }
    EXPECT_EQ(n, 10);
}

TEST(VideoFileSource, FailsOnMissingFile) {
    VideoFileSource src("this/file/does/not/exist.mp4");
    EXPECT_FALSE(src.open());
}
