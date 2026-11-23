#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <thread>
#include <vector>

#include <opencv2/core.hpp>

#include "fruitfinder/core/frame.hpp"
#include "fruitfinder/core/spsc_ring.hpp"
#include "fruitfinder/platform/tcp_socket.hpp"

namespace fruitfinder {

// ---------------------------------------------------------------------------
// Live frame stream over TCP: lets a Windows PC with OptiTrack cameras feed Fruit-Finder
// on another machine (any OS). The capture side listens (`fruitfinder --serve=PORT`); the
// processing side connects (`--source=net:HOST:PORT`).
//
// Protocol version 1, little-endian. After connecting, the server sends once:
//
//   offset size  field
//   0      4     magic "FFST"
//   4      1     version (1)
//   5      1     pixel format of the source (0 Mono8, 1 BGR8)
//   6      2     reserved (0)
//   8      4     u32 width
//   12     4     u32 height
//   16     8     f64 nominal frames per second (0 = unknown)
//   24     2     u16 description length n
//   26     n     description of the source (UTF-8)
//
// then for every frame:
//
//   0      4     magic "FFFR"
//   4      1     pixel format (0 Mono8, 1 BGR8)
//   5      1     encoding (0 = raw pixels)
//   6      2     reserved (0)
//   8      4     u32 width
//   12     4     u32 height
//   16     8     u64 frame id (gaps = frames dropped by the camera or the server)
//   24     8     i64 capture timestamp, ns (source clock)
//   32     4     u32 payload bytes (raw: width x height x channels)
//   36     ...   payload: rows top to bottom, no padding
//
// Bandwidth for raw frames: width x height x channels x fps, e.g. 1280x1024 Mono8 at
// 240 fps = 315 MB/s (needs 10 GbE; gigabit Ethernet carries ~115 MB/s).
// ---------------------------------------------------------------------------
inline constexpr uint16_t kDefaultStreamPort = 9871;
inline constexpr uint8_t kStreamVersion = 1;
inline constexpr size_t kStreamHelloFixedBytes = 26;
inline constexpr size_t kStreamFrameHeaderBytes = 36;

struct StreamHello {
    PixelFormat format = PixelFormat::Mono8;
    cv::Size size;
    double nominal_fps = 0.0;
    std::string description;
};

struct StreamFrameHeader {
    PixelFormat format = PixelFormat::Mono8;
    uint8_t encoding = 0;
    cv::Size size;
    uint64_t id = 0;
    int64_t t_ns = 0;
    uint32_t payload_bytes = 0;
};

[[nodiscard]] std::vector<std::byte> encodeStreamHello(const StreamHello& hello);
/// Decodes the fixed part; returns the description length in @p desc_len.
[[nodiscard]] std::optional<StreamHello> decodeStreamHelloFixed(std::span<const std::byte> data,
                                                                size_t& desc_len);
[[nodiscard]] std::vector<std::byte> encodeStreamFrameHeader(const StreamFrameHeader& h);
/// nullopt if the magic, version-1 fields or sizes are invalid.
[[nodiscard]] std::optional<StreamFrameHeader> decodeStreamFrameHeader(std::span<const std::byte> data);

/// Serves frames to one TCP client at a time (a new connection replaces the old one).
///
/// send() is cheap when nobody is connected (nothing is copied) and otherwise copies the
/// frame into a recycled buffer for the sender thread. When the network or the client
/// cannot keep up, frames are dropped (and counted) instead of stalling the caller, so it
/// is safe to call from a capture or tracking thread. Call send() from one thread only.
class FrameServer {
public:
    FrameServer() = default;
    ~FrameServer() { close(); }
    FrameServer(const FrameServer&) = delete;
    FrameServer& operator=(const FrameServer&) = delete;

    /// Listen on @p port (0 = any free port) on all interfaces, or on @p bind_host.
    /// @param queue_frames  frames that may wait for the network before new ones drop;
    ///                      small, so a slow link adds little latency.
    bool open(uint16_t port, const StreamHello& hello, const std::string& bind_host = {},
              size_t queue_frames = 4);
    bool send(const Frame& frame);
    void close();

    [[nodiscard]] bool isOpen() const { return open_; }
    [[nodiscard]] bool hasClient() const { return has_client_.load(); }
    [[nodiscard]] uint16_t port() const { return port_; }
    [[nodiscard]] uint64_t framesSent() const { return sent_.load(); }
    /// Frames dropped while a client was connected (network or client too slow).
    [[nodiscard]] uint64_t framesDropped() const { return dropped_.load(); }
    [[nodiscard]] uint64_t clientsServed() const { return clients_.load(); }

private:
    struct Client {
        std::unique_ptr<platform::TcpStream> stream;
        std::atomic<bool> replaced{false};
    };

    void acceptLoop();
    void sendLoop();
    void dropClient(const std::shared_ptr<Client>& c, const std::string& why);

    StreamHello hello_;
    bool open_ = false;
    uint16_t port_ = 0;
    platform::TcpListener listener_;
    std::unique_ptr<SpscRing<Frame>> queue_;    // send() -> sender thread
    std::unique_ptr<SpscRing<cv::Mat>> spare_;  // sender thread -> send() (recycled buffers)
    std::mutex client_m_;
    std::shared_ptr<Client> client_;
    std::atomic<bool> has_client_{false};
    std::atomic<bool> stop_{false};
    std::atomic<uint64_t> sent_{0}, dropped_{0}, clients_{0};
    std::thread accept_thread_, send_thread_;
};

}  // namespace fruitfinder
