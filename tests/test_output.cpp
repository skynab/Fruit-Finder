#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>

#include <opencv2/core.hpp>

#include "fruitfinder/output/track_output.hpp"
#include "fruitfinder/platform/udp_socket.hpp"
#include "test_utils.hpp"

using namespace fruitfinder;
namespace fs = std::filesystem;

namespace {

TrackFrame sampleFrame(size_t n) {
    TrackFrame f;
    f.frame_id = 123456789012ull;
    f.t_ns = 9'876'543'210'123ll;
    f.image_size = {1280, 1024};
    for (size_t i = 0; i < n; ++i) {
        TrackRecord r;
        r.id = static_cast<uint32_t>(i + 1);
        r.cls = static_cast<FruitClass>(i % (kFruitClassCount + 1));
        r.state = TrackState::Confirmed;
        r.box = {10.25f + static_cast<float>(i), 20.5f, 30.f, 31.75f};
        r.velocity = {-120.5f, 3.25f};
        r.confidence = 0.875f;
        f.tracks.push_back(r);
    }
    return f;
}

void expectSameRecord(const TrackRecord& a, const TrackRecord& b) {
    EXPECT_EQ(a.id, b.id);
    EXPECT_EQ(a.cls, b.cls);
    EXPECT_EQ(a.state, b.state);
    EXPECT_EQ(a.box, b.box);  // floats travel bit-exact
    EXPECT_EQ(a.velocity, b.velocity);
    EXPECT_EQ(a.confidence, b.confidence);
}

std::string readFile(const fs::path& p) {
    std::ifstream in(p);
    std::stringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

}  // namespace

TEST(HostPort, Parses) {
    auto hp = platform::parseHostPort("127.0.0.1:9870");
    ASSERT_TRUE(hp);
    EXPECT_EQ(hp->host, "127.0.0.1");
    EXPECT_EQ(hp->port, 9870);
    hp = platform::parseHostPort("[::1]:5000");
    ASSERT_TRUE(hp);
    EXPECT_EQ(hp->host, "::1");
    EXPECT_EQ(hp->port, 5000);
    hp = platform::parseHostPort("robot.local:1");
    ASSERT_TRUE(hp);
    EXPECT_EQ(hp->host, "robot.local");
    hp = platform::parseHostPort(":9870");
    ASSERT_TRUE(hp);
    EXPECT_TRUE(hp->host.empty());

    for (const char* bad : {"", "host", "host:", "host:0", "host:65536", "host:12x", "::1:80",
                            "[::1]80", "[::1]:"}) {
        EXPECT_FALSE(platform::parseHostPort(bad)) << bad;
    }
}

TEST(TrackPacket, RoundTripsOneDatagram) {
    const TrackFrame f = sampleFrame(5);
    uint32_t seq = 41;
    const auto pkts = encodeTrackPackets(f, seq);
    ASSERT_EQ(pkts.size(), 1u);
    EXPECT_EQ(seq, 42u);
    EXPECT_EQ(pkts[0].size(), kTrackPacketHeaderBytes + 5 * kTrackPacketRecordBytes);
    // Little-endian, fixed layout: magic, then version 1, and the u16 width at offset 12.
    EXPECT_EQ(static_cast<char>(pkts[0][0]), 'F');
    EXPECT_EQ(static_cast<char>(pkts[0][3]), 'K');
    EXPECT_EQ(static_cast<int>(pkts[0][4]), 1);
    EXPECT_EQ(static_cast<int>(pkts[0][12]) | (static_cast<int>(pkts[0][13]) << 8), 1280);

    const auto pkt = decodeTrackPacket(pkts[0]);
    ASSERT_TRUE(pkt);
    EXPECT_EQ(pkt->seq, 41u);
    EXPECT_EQ(pkt->part, 0);
    EXPECT_EQ(pkt->parts, 1);
    EXPECT_EQ(pkt->frame.frame_id, f.frame_id);
    EXPECT_EQ(pkt->frame.t_ns, f.t_ns);
    EXPECT_EQ(pkt->frame.image_size, f.image_size);
    ASSERT_EQ(pkt->frame.tracks.size(), 5u);
    for (size_t i = 0; i < 5; ++i) {
        expectSameRecord(pkt->frame.tracks[i], f.tracks[i]);
    }
}

TEST(TrackPacket, SplitsLargeFramesBelowMtu) {
    const TrackFrame f = sampleFrame(100);
    uint32_t seq = 0;
    const auto pkts = encodeTrackPackets(f, seq);
    ASSERT_EQ(pkts.size(), 3u);  // 38 + 38 + 24
    EXPECT_EQ(seq, 3u);
    std::vector<TrackRecord> all;
    for (size_t p = 0; p < pkts.size(); ++p) {
        EXPECT_LE(pkts[p].size(), kTrackPacketMaxBytes);
        const auto pkt = decodeTrackPacket(pkts[p]);
        ASSERT_TRUE(pkt);
        EXPECT_EQ(pkt->part, static_cast<int>(p));
        EXPECT_EQ(pkt->parts, 3);
        EXPECT_EQ(pkt->seq, static_cast<uint32_t>(p));
        all.insert(all.end(), pkt->frame.tracks.begin(), pkt->frame.tracks.end());
    }
    ASSERT_EQ(all.size(), f.tracks.size());
    for (size_t i = 0; i < all.size(); ++i) {
        expectSameRecord(all[i], f.tracks[i]);
    }
}

TEST(TrackPacket, EmptyFrameIsAHeartbeat) {
    uint32_t seq = 0;
    const auto pkts = encodeTrackPackets(sampleFrame(0), seq);
    ASSERT_EQ(pkts.size(), 1u);
    EXPECT_EQ(pkts[0].size(), kTrackPacketHeaderBytes);
    const auto pkt = decodeTrackPacket(pkts[0]);
    ASSERT_TRUE(pkt);
    EXPECT_TRUE(pkt->frame.tracks.empty());
}

TEST(TrackPacket, RejectsInvalidData) {
    uint32_t seq = 0;
    const auto good = encodeTrackPackets(sampleFrame(2), seq)[0];
    auto bad = good;
    bad[0] = std::byte{'X'};
    EXPECT_FALSE(decodeTrackPacket(bad));  // magic
    bad = good;
    bad[4] = std::byte{2};
    EXPECT_FALSE(decodeTrackPacket(bad));  // version
    bad = good;
    bad.pop_back();
    EXPECT_FALSE(decodeTrackPacket(bad));  // size does not match the record count
    bad = good;
    bad[5] = std::byte{1};                 // part 1 of 1
    EXPECT_FALSE(decodeTrackPacket(bad));
    EXPECT_FALSE(decodeTrackPacket(std::span(good.data(), 10)));
}

TEST(TrackJson, IsValidJsonWithAllFields) {
    TrackFrame f = sampleFrame(2);
    f.tracks[1].velocity.x = std::numeric_limits<float>::quiet_NaN();  // must not leak into JSON
    const std::string s = toJson(f);
    EXPECT_EQ(s.find('\n'), std::string::npos);
    EXPECT_EQ(s.find(":nan"), std::string::npos);
    EXPECT_EQ(s.find(":-nan"), std::string::npos);

    cv::FileStorage fs(s, cv::FileStorage::READ | cv::FileStorage::MEMORY | cv::FileStorage::FORMAT_JSON);
    ASSERT_TRUE(fs.isOpened());
    EXPECT_EQ(static_cast<int>(fs["width"]), 1280);
    EXPECT_EQ(static_cast<int>(fs["height"]), 1024);
    // 64-bit integers are checked in the text: OpenCV 4.6's JSON reader (Linux distro
    // package) parses integers as 32-bit and would truncate them.
    EXPECT_NE(s.find("\"frame\":123456789012,\"t_ns\":9876543210123,"), std::string::npos) << s;
    const cv::FileNode tracks = fs["tracks"];
    ASSERT_TRUE(tracks.isSeq());
    ASSERT_EQ(tracks.size(), 2u);
    EXPECT_EQ(static_cast<int>(tracks[0]["id"]), 1);
    EXPECT_EQ(static_cast<std::string>(tracks[0]["class"]), "banana");
    EXPECT_EQ(static_cast<std::string>(tracks[1]["class"]), "apple");
    EXPECT_EQ(static_cast<std::string>(tracks[0]["state"]), "confirmed");
    EXPECT_NEAR(static_cast<double>(tracks[0]["x"]), 10.25, 1e-6);
    EXPECT_NEAR(static_cast<double>(tracks[0]["h"]), 31.75, 1e-6);
    EXPECT_NEAR(static_cast<double>(tracks[0]["vx"]), -120.5, 1e-6);
    EXPECT_NEAR(static_cast<double>(tracks[0]["confidence"]), 0.875, 1e-6);
    EXPECT_DOUBLE_EQ(static_cast<double>(tracks[1]["vx"]), 0.0);
}

// Banana centre-line points: JSON "angle_deg" + "points", CSV columns; absent for others.
TEST(TrackOutput, BananaPointsInJsonAndCsv) {
    TrackFrame f = sampleFrame(2);  // track 1 banana, track 2 apple
    f.tracks[0].points = {{10.f, 20.f}, {20.5f, 25.f}, {31.f, 25.f}, {40.f, 20.f}};
    f.tracks[0].angle_deg = 0.f;

    const std::string s = toJson(f);
    cv::FileStorage fs(s, cv::FileStorage::READ | cv::FileStorage::MEMORY | cv::FileStorage::FORMAT_JSON);
    ASSERT_TRUE(fs.isOpened()) << s;
    const cv::FileNode pts = fs["tracks"][0]["points"];
    ASSERT_TRUE(pts.isSeq());
    ASSERT_EQ(pts.size(), 4u);
    EXPECT_NEAR(static_cast<double>(pts[1][0]), 20.5, 1e-6);
    EXPECT_NEAR(static_cast<double>(pts[3][1]), 20.0, 1e-6);
    EXPECT_TRUE(fs["tracks"][0]["angle_deg"].isReal() || fs["tracks"][0]["angle_deg"].isInt());
    EXPECT_TRUE(fs["tracks"][1]["points"].empty());  // apple: no points key

    test::TempDir dir;
    {
        CsvTrackSink csv;
        ASSERT_TRUE(csv.open(dir.path() / "t.csv", 4));
        csv.write(f);
    }
    const std::string text = readFile(dir.path() / "t.csv");
    EXPECT_NE(text.find(",0.875,0.0,10.0,20.0,20.5,25.0,31.0,25.0,40.0,20.0\n"), std::string::npos) << text;
    EXPECT_NE(text.find(",0.875,,,,,,,,,\n"), std::string::npos) << text;

    {
        CsvTrackSink csv;  // axis points off: the original columns only
        ASSERT_TRUE(csv.open(dir.path() / "t0.csv", 0));
        csv.write(f);
    }
    const std::string plain = readFile(dir.path() / "t0.csv");
    EXPECT_EQ(plain.rfind("frame_id,t_ns,track_id,class,state,x,y,w,h,vx,vy,confidence\n", 0), 0u);
    EXPECT_NE(plain.find(",0.875\n"), std::string::npos);
}

TEST(TrackSinks, WriteCsvAndJsonLines) {
    const test::TempDir dir;
    {
        CsvTrackSink csv;
        JsonLinesTrackSink json;
        ASSERT_TRUE(csv.open(dir.path() / "tracks.csv"));
        ASSERT_TRUE(json.open(dir.path() / "tracks.jsonl"));
        TrackOutputs outs;
        outs.add(std::make_unique<CsvTrackSink>(std::move(csv)));
        outs.add(std::make_unique<JsonLinesTrackSink>(std::move(json)));
        outs.write(sampleFrame(2));
        outs.write(sampleFrame(0));
        outs.write(sampleFrame(1));
    }
    const std::string csv = readFile(dir.path() / "tracks.csv");
    EXPECT_EQ(csv.rfind("frame_id,t_ns,track_id,class,state,x,y,w,h,vx,vy,confidence,angle_deg,"
                        "p1x,p1y,p2x,p2y,p3x,p3y,p4x,p4y\n", 0),
              0u);
    EXPECT_NE(csv.find("123456789012,9876543210123,2,apple,confirmed,11.25,20.50,30.00,31.75,"
                       "-120.50,3.25,0.875,,,,,,,,,\n"),  // no points: empty cells
              std::string::npos);
    EXPECT_EQ(std::count(csv.begin(), csv.end(), '\n'), 4);  // header + 3 tracks

    const std::string jsonl = readFile(dir.path() / "tracks.jsonl");
    EXPECT_EQ(std::count(jsonl.begin(), jsonl.end(), '\n'), 3);  // one line per frame
    EXPECT_NE(jsonl.find("\"tracks\":[]"), std::string::npos);
}

TEST(UdpSocket, LoopbackBinaryAndJson) {
    platform::UdpSocket rx;
    ASSERT_TRUE(rx.bind(0, "127.0.0.1")) << rx.lastError();
    const uint16_t port = rx.localPort();
    ASSERT_NE(port, 0);

    std::array<std::byte, 65536> buf{};
    EXPECT_EQ(rx.receive(buf, 10), 0);  // nothing yet: times out

    UdpTrackSink bin;
    ASSERT_TRUE(bin.open("127.0.0.1", port, UdpFormat::Binary));
    const TrackFrame f = sampleFrame(40);  // 2 datagrams
    bin.write(f);
    EXPECT_EQ(bin.datagramsSent(), 2u);
    EXPECT_EQ(bin.sendErrors(), 0u);
    size_t got = 0;
    for (int i = 0; i < 2; ++i) {
        const int n = rx.receive(buf, 2000);
        ASSERT_GT(n, 0) << rx.lastError();
        const auto pkt = decodeTrackPacket(std::span(buf.data(), static_cast<size_t>(n)));
        ASSERT_TRUE(pkt);
        EXPECT_EQ(pkt->frame.frame_id, f.frame_id);
        got += pkt->frame.tracks.size();
    }
    EXPECT_EQ(got, 40u);

    UdpTrackSink json;
    ASSERT_TRUE(json.open("127.0.0.1", port, UdpFormat::Json));
    json.write(sampleFrame(3));  // fits one datagram: no part fields
    const int n = rx.receive(buf, 2000);
    ASSERT_GT(n, 0);
    const std::string text(reinterpret_cast<const char*>(buf.data()), static_cast<size_t>(n));
    EXPECT_EQ(text, toJson(sampleFrame(3)));

    json.write(sampleFrame(kJsonTracksPerDatagram + 1));  // two datagrams with part/parts
    for (int part = 0; part < 2; ++part) {
        const int m = rx.receive(buf, 2000);
        ASSERT_GT(m, 0);
        const std::string t(reinterpret_cast<const char*>(buf.data()), static_cast<size_t>(m));
        EXPECT_LE(t.size(), 1400u);
        EXPECT_NE(t.find(cv::format("\"part\":%d,\"parts\":2", part)), std::string::npos);
        cv::FileStorage fs(t, cv::FileStorage::READ | cv::FileStorage::MEMORY |
                                  cv::FileStorage::FORMAT_JSON);
        EXPECT_TRUE(fs.isOpened());
    }
}

TEST(UdpSocket, SendWithoutReceiverDoesNotFail) {
    // Nobody listens on this port; UDP sends still succeed (or at worst count an error),
    // and must never block or throw.
    platform::UdpSocket probe;
    ASSERT_TRUE(probe.bind(0, "127.0.0.1"));
    const uint16_t port = probe.localPort();
    probe.close();
    UdpTrackSink sink;
    ASSERT_TRUE(sink.open("127.0.0.1", port, UdpFormat::Binary));
    for (int i = 0; i < 5; ++i) {
        sink.write(sampleFrame(1));
    }
    EXPECT_EQ(sink.datagramsSent() + sink.sendErrors(), 5u);
}

TEST(UdpTrackSink, RejectsUnresolvableHost) {
    UdpTrackSink sink;
    EXPECT_FALSE(sink.open("no-such-host.invalid", 9870, UdpFormat::Binary));
}
