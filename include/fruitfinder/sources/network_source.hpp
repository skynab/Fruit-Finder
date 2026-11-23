#pragma once

#include <cstdint>
#include <string>
#include <utility>

#include "fruitfinder/io/frame_stream.hpp"
#include "fruitfinder/platform/tcp_socket.hpp"
#include "fruitfinder/sources/frame_source.hpp"

namespace fruitfinder {

struct NetworkSourceOptions {
    std::string host = "127.0.0.1";
    uint16_t port = kDefaultStreamPort;
    double connect_timeout_s = 5.0;
    double stall_timeout_s = 3.0;  ///< end the stream when no data arrives for this long
};

/// Live frames from a FrameServer on another machine (`--source=net:HOST:PORT`), e.g. a
/// Windows PC running OptiTrack cameras with `fruitfinder --serve=PORT`. See
/// frame_stream.hpp for the protocol. Frame ids and timestamps are the capture side's.
class NetworkSource final : public IFrameSource {
public:
    explicit NetworkSource(NetworkSourceOptions opts) : opts_(std::move(opts)) {}

    bool open() override;
    bool read(Frame& out) override;
    void close() override;

    [[nodiscard]] double nominalFps() const override { return hello_.nominal_fps; }
    [[nodiscard]] cv::Size resolution() const override { return size_; }
    [[nodiscard]] PixelFormat format() const override { return format_; }
    [[nodiscard]] bool isLive() const override { return true; }
    [[nodiscard]] std::string describe() const override;

    /// Frames missing from the stream (gaps in frame ids: dropped by camera or server).
    [[nodiscard]] uint64_t framesMissing() const { return missing_; }

private:
    NetworkSourceOptions opts_;
    platform::TcpStream stream_;
    StreamHello hello_;
    cv::Size size_;
    PixelFormat format_ = PixelFormat::Mono8;
    bool have_id_ = false;
    uint64_t last_id_ = 0;
    uint64_t missing_ = 0;
};

}  // namespace fruitfinder
