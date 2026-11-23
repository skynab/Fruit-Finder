#include <gtest/gtest.h>

#include <array>
#include <chrono>
#include <thread>
#include <vector>

#include <opencv2/core.hpp>

#include "fruitfinder/core/clock.hpp"
#include "fruitfinder/io/frame_stream.hpp"
#include "fruitfinder/platform/tcp_socket.hpp"
#include "fruitfinder/sources/network_source.hpp"
#include "fruitfinder/sources/source_factory.hpp"

using namespace fruitfinder;
using platform::IoResult;

namespace {

/// Poll @p pred for up to @p seconds.
template <class Pred>
bool waitFor(Pred pred, double seconds = 3.0) {
    const int64_t end = nowNs() + secondsToNs(seconds);
    while (nowNs() < end) {
        if (pred()) {
            return true;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    return pred();
}

Frame makeFrame(uint64_t id, PixelFormat fmt, cv::Size size) {
    Frame f;
    f.id = id;
    f.t_ns = static_cast<int64_t>(id) * 2'000'000 + 123;
    f.format = fmt;
    f.image.create(size, matType(fmt));
    cv::RNG rng(id);
    rng.fill(f.image, cv::RNG::UNIFORM, 0, 256);
    return f;
}

bool sameImage(const cv::Mat& a, const cv::Mat& b) {
    return a.size() == b.size() && a.type() == b.type() && cv::norm(a, b, cv::NORM_INF) == 0.0;
}

StreamHello testHello() {
    StreamHello h;
    h.format = PixelFormat::Mono8;
    h.size = {64, 48};
    h.nominal_fps = 240.0;
    h.description = "test source";
    return h;
}

}  // namespace

TEST(TcpSocket, LoopbackSendReceiveAndClose) {
    platform::TcpListener listener;
    ASSERT_TRUE(listener.listen(0, "127.0.0.1")) << listener.lastError();
    const uint16_t port = listener.localPort();
    ASSERT_NE(port, 0);

    platform::TcpStream client;
    ASSERT_TRUE(client.connect("127.0.0.1", port, 2000)) << client.lastError();
    auto server = listener.accept(2000);
    ASSERT_TRUE(server);
    EXPECT_FALSE(server->peer().empty());

    // 3 MB in one call: exercises partial sends/receives on non-blocking sockets.
    std::vector<std::byte> big(3 << 20);
    for (size_t i = 0; i < big.size(); ++i) {
        big[i] = static_cast<std::byte>(i * 31 + 7);
    }
    std::thread sender([&] { EXPECT_EQ(client.sendAll(big, 5000), IoResult::Ok); });
    std::vector<std::byte> got(big.size());
    EXPECT_EQ(server->recvAll(got, 5000), IoResult::Ok);
    sender.join();
    EXPECT_EQ(got, big);

    std::array<std::byte, 4> small{};
    EXPECT_EQ(server->recvAll(small, 50), IoResult::Timeout);  // nothing sent
    client.close();
    EXPECT_EQ(server->recvAll(small, 2000), IoResult::Closed);
}

TEST(TcpSocket, ConnectFailsWhenNobodyListens) {
    platform::TcpListener probe;
    ASSERT_TRUE(probe.listen(0, "127.0.0.1"));
    const uint16_t port = probe.localPort();
    probe.close();
    platform::TcpStream s;
    const int64_t t0 = nowNs();
    EXPECT_FALSE(s.connect("127.0.0.1", port, 3000));
    EXPECT_FALSE(s.lastError().empty());
    EXPECT_LT(nsToSeconds(nowNs() - t0), 3.5);
    EXPECT_FALSE(platform::TcpStream().connect("no-such-host.invalid", 1, 500));
}

TEST(FrameStream, HeaderRoundTripsAndRejectsBadData) {
    StreamFrameHeader h;
    h.format = PixelFormat::BGR8;
    h.size = {1280, 1024};
    h.id = 0x123456789ull;
    h.t_ns = -42;
    h.payload_bytes = 1280 * 1024 * 3;
    const auto bytes = encodeStreamFrameHeader(h);
    ASSERT_EQ(bytes.size(), kStreamFrameHeaderBytes);
    const auto back = decodeStreamFrameHeader(bytes);
    ASSERT_TRUE(back);
    EXPECT_EQ(back->format, h.format);
    EXPECT_EQ(back->size, h.size);
    EXPECT_EQ(back->id, h.id);
    EXPECT_EQ(back->t_ns, h.t_ns);
    EXPECT_EQ(back->payload_bytes, h.payload_bytes);

    auto bad = bytes;
    bad[0] = std::byte{'X'};
    EXPECT_FALSE(decodeStreamFrameHeader(bad));
    StreamFrameHeader wrong = h;
    wrong.payload_bytes = 100;  // does not match width x height x channels
    EXPECT_FALSE(decodeStreamFrameHeader(encodeStreamFrameHeader(wrong)));
    wrong = h;
    wrong.encoding = 1;  // unknown encoding
    EXPECT_FALSE(decodeStreamFrameHeader(encodeStreamFrameHeader(wrong)));

    const auto hello_bytes = encodeStreamHello(testHello());
    size_t desc_len = 0;
    const auto hello = decodeStreamHelloFixed(hello_bytes, desc_len);
    ASSERT_TRUE(hello);
    EXPECT_EQ(hello->size, cv::Size(64, 48));
    EXPECT_EQ(hello->nominal_fps, 240.0);
    EXPECT_EQ(desc_len, std::string("test source").size());
    EXPECT_EQ(hello_bytes.size(), kStreamHelloFixedBytes + desc_len);
}

TEST(FrameStream, ServerToNetworkSourceIsLossless) {
    FrameServer server;
    ASSERT_TRUE(server.open(0, testHello(), "127.0.0.1"));
    EXPECT_FALSE(server.send(makeFrame(0, PixelFormat::Mono8, {64, 48})));  // no client yet

    NetworkSourceOptions o;
    o.port = server.port();
    NetworkSource src(o);
    ASSERT_TRUE(src.open());
    EXPECT_EQ(src.resolution(), cv::Size(64, 48));
    EXPECT_EQ(src.nominalFps(), 240.0);
    EXPECT_TRUE(src.isLive());
    EXPECT_NE(src.describe().find("test source"), std::string::npos);
    ASSERT_TRUE(waitFor([&] { return server.hasClient(); }));

    // Mixed formats and sizes, and an id gap (frame 4 missing).
    const std::vector<Frame> frames = {makeFrame(1, PixelFormat::Mono8, {64, 48}),
                                       makeFrame(2, PixelFormat::Mono8, {64, 48}),
                                       makeFrame(3, PixelFormat::BGR8, {33, 17}),
                                       makeFrame(5, PixelFormat::Mono8, {1280, 1024})};
    for (const Frame& f : frames) {
        // Never more than the queue holds at once, so nothing is dropped.
        ASSERT_TRUE(waitFor([&] { return server.send(f); }));
        Frame got;
        ASSERT_TRUE(src.read(got));
        EXPECT_EQ(got.id, f.id);
        EXPECT_EQ(got.t_ns, f.t_ns);
        EXPECT_EQ(got.format, f.format);
        EXPECT_TRUE(sameImage(got.image, f.image));
    }
    EXPECT_EQ(src.framesMissing(), 1u);
    EXPECT_EQ(src.resolution(), cv::Size(1280, 1024));
    EXPECT_EQ(server.framesSent(), 4u);

    server.close();  // the source sees the end of the stream promptly
    Frame f;
    const int64_t t0 = nowNs();
    EXPECT_FALSE(src.read(f));
    EXPECT_LT(nsToSeconds(nowNs() - t0), 2.0);
}

TEST(FrameStream, SlowClientCausesDropsNotStalls) {
    FrameServer server;
    ASSERT_TRUE(server.open(0, testHello(), "127.0.0.1", 4));
    NetworkSourceOptions o;
    o.port = server.port();
    NetworkSource src(o);  // connects, then never reads
    ASSERT_TRUE(src.open());
    ASSERT_TRUE(waitFor([&] { return server.hasClient(); }));

    const Frame f = makeFrame(1, PixelFormat::Mono8, {1280, 1024});
    const int64_t t0 = nowNs();
    for (int i = 0; i < 300; ++i) {  // ~390 MB: far more than socket buffers hold
        (void)server.send(f);
    }
    const double elapsed = nsToSeconds(nowNs() - t0);
    EXPECT_GT(server.framesDropped(), 0u);
    EXPECT_LT(elapsed / 300.0, 0.005);  // send() stays cheap (a copy), never waits
    src.close();
}

TEST(FrameStream, NewClientReplacesOld) {
    FrameServer server;
    ASSERT_TRUE(server.open(0, testHello(), "127.0.0.1"));
    NetworkSourceOptions o;
    o.port = server.port();
    o.stall_timeout_s = 2.0;
    NetworkSource first(o);
    ASSERT_TRUE(first.open());
    ASSERT_TRUE(waitFor([&] { return server.clientsServed() == 1; }));
    NetworkSource second(o);
    ASSERT_TRUE(second.open());
    ASSERT_TRUE(waitFor([&] { return server.clientsServed() == 2; }));

    const Frame f = makeFrame(7, PixelFormat::Mono8, {64, 48});
    ASSERT_TRUE(waitFor([&] { return server.send(f); }));
    Frame got;
    ASSERT_TRUE(second.read(got));
    EXPECT_EQ(got.id, 7u);
    Frame none;
    EXPECT_FALSE(first.read(none));  // dropped by the server
}

TEST(FrameStream, SourceSpecParsing) {
    auto spec = parseSourceSpec("net:192.168.1.20:9871");
    ASSERT_TRUE(spec);
    EXPECT_EQ(spec->kind, SourceSpec::Kind::Network);
    EXPECT_EQ(spec->arg, "192.168.1.20:9871");
    spec = parseSourceSpec("net:[::1]:9871");
    ASSERT_TRUE(spec);
    EXPECT_FALSE(parseSourceSpec("net:capture-pc"));
    EXPECT_FALSE(parseSourceSpec("net:"));
    EXPECT_FALSE(parseSourceSpec("net::9871"));

    // Nobody listening: open() fails cleanly.
    platform::TcpListener probe;
    ASSERT_TRUE(probe.listen(0, "127.0.0.1"));
    const uint16_t port = probe.localPort();
    probe.close();
    auto src = makeSource(*parseSourceSpec("net:127.0.0.1:" + std::to_string(port)), {});
    ASSERT_TRUE(src);
    EXPECT_FALSE(src->open());
}
