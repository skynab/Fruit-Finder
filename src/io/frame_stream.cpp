#include "fruitfinder/io/frame_stream.hpp"

#include <algorithm>
#include <cstring>
#include <utility>

#include "fruitfinder/core/byte_io.hpp"
#include "fruitfinder/core/log.hpp"
#include "fruitfinder/platform/thread_util.hpp"

namespace fruitfinder {

namespace {

constexpr std::byte kHelloMagic[4] = {std::byte{'F'}, std::byte{'F'}, std::byte{'S'}, std::byte{'T'}};
constexpr std::byte kFrameMagic[4] = {std::byte{'F'}, std::byte{'F'}, std::byte{'F'}, std::byte{'R'}};
constexpr int kMaxDimension = 16384;
constexpr int kClientTimeoutMs = 2000;  // a client that accepts nothing this long is dropped

std::optional<PixelFormat> formatFromByte(uint8_t v) {
    if (v == static_cast<uint8_t>(PixelFormat::Mono8)) return PixelFormat::Mono8;
    if (v == static_cast<uint8_t>(PixelFormat::BGR8)) return PixelFormat::BGR8;
    return std::nullopt;
}

}  // namespace

std::vector<std::byte> encodeStreamHello(const StreamHello& h) {
    std::vector<std::byte> buf;
    const size_t n = std::min<size_t>(h.description.size(), 65535);
    buf.reserve(kStreamHelloFixedBytes + n);
    ByteWriter w(buf);
    w.bytes(kHelloMagic);
    w.u8(kStreamVersion);
    w.u8(static_cast<uint8_t>(h.format));
    w.u16(0);
    w.u32(static_cast<uint32_t>(std::max(0, h.size.width)));
    w.u32(static_cast<uint32_t>(std::max(0, h.size.height)));
    w.f64(h.nominal_fps);
    w.u16(static_cast<uint16_t>(n));
    w.bytes(std::as_bytes(std::span(h.description.data(), n)));
    return buf;
}

std::optional<StreamHello> decodeStreamHelloFixed(std::span<const std::byte> data, size_t& desc_len) {
    if (data.size() < kStreamHelloFixedBytes || std::memcmp(data.data(), kHelloMagic, 4) != 0) {
        return std::nullopt;
    }
    ByteReader r(data.subspan(4));
    if (r.u8() != kStreamVersion) {
        return std::nullopt;
    }
    const auto fmt = formatFromByte(r.u8());
    (void)r.u16();
    StreamHello h;
    const uint32_t w = r.u32();
    const uint32_t ht = r.u32();
    h.nominal_fps = r.f64();
    desc_len = r.u16();
    if (!fmt || w > kMaxDimension || ht > kMaxDimension) {
        return std::nullopt;
    }
    h.format = *fmt;
    h.size = {static_cast<int>(w), static_cast<int>(ht)};
    return h;
}

std::vector<std::byte> encodeStreamFrameHeader(const StreamFrameHeader& h) {
    std::vector<std::byte> buf;
    buf.reserve(kStreamFrameHeaderBytes);
    ByteWriter w(buf);
    w.bytes(kFrameMagic);
    w.u8(static_cast<uint8_t>(h.format));
    w.u8(h.encoding);
    w.u16(0);
    w.u32(static_cast<uint32_t>(h.size.width));
    w.u32(static_cast<uint32_t>(h.size.height));
    w.u64(h.id);
    w.i64(h.t_ns);
    w.u32(h.payload_bytes);
    return buf;
}

std::optional<StreamFrameHeader> decodeStreamFrameHeader(std::span<const std::byte> data) {
    if (data.size() < kStreamFrameHeaderBytes || std::memcmp(data.data(), kFrameMagic, 4) != 0) {
        return std::nullopt;
    }
    ByteReader r(data.subspan(4));
    const auto fmt = formatFromByte(r.u8());
    StreamFrameHeader h;
    h.encoding = r.u8();
    (void)r.u16();
    const uint32_t w = r.u32();
    const uint32_t ht = r.u32();
    h.id = r.u64();
    h.t_ns = r.i64();
    h.payload_bytes = r.u32();
    if (!fmt || h.encoding != 0 || w == 0 || ht == 0 || w > kMaxDimension || ht > kMaxDimension) {
        return std::nullopt;
    }
    h.format = *fmt;
    h.size = {static_cast<int>(w), static_cast<int>(ht)};
    const uint64_t expected = static_cast<uint64_t>(w) * ht * static_cast<uint64_t>(channels(*fmt));
    if (h.payload_bytes != expected) {
        return std::nullopt;
    }
    return h;
}

// ---------------------------------------------------------------------------- FrameServer

bool FrameServer::open(uint16_t port, const StreamHello& hello, const std::string& bind_host,
                       size_t queue_frames) {
    close();
    if (!listener_.listen(port, bind_host)) {
        logError("Frame server: cannot listen on port " + std::to_string(port) + ": " +
                 listener_.lastError());
        return false;
    }
    hello_ = hello;
    port_ = listener_.localPort();
    queue_ = std::make_unique<SpscRing<Frame>>(std::max<size_t>(2, queue_frames));
    spare_ = std::make_unique<SpscRing<cv::Mat>>(queue_->capacity());
    stop_ = false;
    sent_ = 0;
    dropped_ = 0;
    clients_ = 0;
    open_ = true;
    accept_thread_ = std::thread([this] { acceptLoop(); });
    send_thread_ = std::thread([this] { sendLoop(); });
    return true;
}

bool FrameServer::send(const Frame& frame) {
    if (!open_ || !has_client_.load(std::memory_order_relaxed) || frame.image.empty() ||
        frame.image.depth() != CV_8U || frame.image.channels() != channels(frame.format)) {
        return false;
    }
    Frame copy;
    copy.id = frame.id;
    copy.t_ns = frame.t_ns;
    copy.camera = frame.camera;
    copy.format = frame.format;
    cv::Mat buf;
    if (spare_->tryPop(buf) && buf.size() == frame.image.size() && buf.type() == frame.image.type()) {
        frame.image.copyTo(buf);
        copy.image = buf;
    } else {
        copy.image = frame.image.clone();  // clone() is always continuous
    }
    if (!queue_->tryPush(std::move(copy))) {
        dropped_.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    return true;
}

void FrameServer::acceptLoop() {
    platform::setCurrentThreadName("ff-stream-accept");
    const std::vector<std::byte> hello = encodeStreamHello(hello_);
    while (!stop_.load()) {
        std::unique_ptr<platform::TcpStream> s = listener_.accept(100);
        if (!s) {
            continue;
        }
        s->setBufferSizes(8 << 20, 1 << 16);
        if (s->sendAll(hello, kClientTimeoutMs, [this] { return stop_.load(); }) != platform::IoResult::Ok) {
            logWarn("Frame server: handshake with " + s->peer() + " failed: " + s->lastError());
            continue;
        }
        auto c = std::make_shared<Client>();
        const std::string peer = s->peer();
        c->stream = std::move(s);
        std::shared_ptr<Client> old;
        {
            std::lock_guard lock(client_m_);
            old = std::exchange(client_, c);
            has_client_ = true;
        }
        clients_.fetch_add(1);
        if (old) {
            old->replaced = true;  // its sender aborts; the socket closes when released
            logInfo("Frame server: client " + peer + " connected (replaces " + old->stream->peer() + ")");
        } else {
            logInfo("Frame server: client " + peer + " connected");
        }
    }
}

void FrameServer::dropClient(const std::shared_ptr<Client>& c, const std::string& why) {
    {
        std::lock_guard lock(client_m_);
        if (client_ == c) {
            client_.reset();
            has_client_ = false;
        }
    }
    if (!c->replaced) {
        logInfo("Frame server: client " + c->stream->peer() + " disconnected (" + why + ")");
    }
}

void FrameServer::sendLoop() {
    platform::setCurrentThreadName("ff-stream-send");
    Frame f;
    while (queue_->popWait(f)) {
        std::shared_ptr<Client> c;
        {
            std::lock_guard lock(client_m_);
            c = client_;
        }
        if (c && !c->replaced) {
            StreamFrameHeader h;
            h.format = f.format;
            h.size = f.image.size();
            h.id = f.id;
            h.t_ns = f.t_ns;
            h.payload_bytes = static_cast<uint32_t>(f.image.total() * f.image.elemSize());
            const auto header = encodeStreamFrameHeader(h);
            const auto cancelled = [this, &c] { return stop_.load() || c->replaced.load(); };
            platform::IoResult r = c->stream->sendAll(header, kClientTimeoutMs, cancelled);
            if (r == platform::IoResult::Ok) {
                r = c->stream->sendAll(std::span(reinterpret_cast<const std::byte*>(f.image.data),
                                                 h.payload_bytes),
                                       kClientTimeoutMs, cancelled);
            }
            if (r == platform::IoResult::Ok) {
                sent_.fetch_add(1, std::memory_order_relaxed);
            } else {
                dropClient(c, r == platform::IoResult::Timeout ? "not reading" : c->stream->lastError());
            }
        }
        cv::Mat buf = f.image;
        f = Frame{};
        spare_->tryPush(std::move(buf));
    }
}

void FrameServer::close() {
    if (!open_) {
        return;
    }
    stop_ = true;
    queue_->close();
    if (accept_thread_.joinable()) accept_thread_.join();
    if (send_thread_.joinable()) send_thread_.join();
    {
        std::lock_guard lock(client_m_);
        client_.reset();
        has_client_ = false;
    }
    listener_.close();
    open_ = false;
    if (dropped_.load() > 0) {
        logInfo(cv::format("Frame server: sent %llu frames, dropped %llu (network or client too slow)",
                           static_cast<unsigned long long>(sent_.load()),
                           static_cast<unsigned long long>(dropped_.load())));
    }
    queue_.reset();
    spare_.reset();
}

}  // namespace fruitfinder
