#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>

namespace fruitfinder::platform {

/// "HOST:PORT", "[IPv6]:PORT" or ":PORT" (host empty). Port must be 1..65535.
struct HostPort {
    std::string host;
    uint16_t port = 0;
};
[[nodiscard]] std::optional<HostPort> parseHostPort(std::string_view spec);

/// Minimal portable UDP socket (Winsock on Windows, BSD sockets elsewhere), IPv4 and IPv6.
/// Sending is fire-and-forget; broadcast is enabled so subnet broadcast addresses work.
/// Not thread-safe: use one socket per thread.
class UdpSocket {
public:
    UdpSocket();
    ~UdpSocket();
    UdpSocket(const UdpSocket&) = delete;
    UdpSocket& operator=(const UdpSocket&) = delete;
    UdpSocket(UdpSocket&&) noexcept;
    UdpSocket& operator=(UdpSocket&&) noexcept;

    /// Resolve @p host (name or address) and open a socket for sending to it.
    bool connectTo(const std::string& host, uint16_t port);
    /// Open a socket listening on @p port (0 = any free port) on all interfaces, or on
    /// @p host if given. IPv4 unless @p host is an IPv6 address.
    bool bind(uint16_t port, const std::string& host = {});

    /// Send one datagram to the connectTo() destination. False on error.
    bool send(std::span<const std::byte> data);
    /// Wait up to @p timeout_ms for a datagram (-1 = forever). Returns its size, 0 on
    /// timeout, -1 on error. Datagrams larger than @p buf are truncated.
    int receive(std::span<std::byte> buf, int timeout_ms);

    [[nodiscard]] bool isOpen() const;
    /// Port the socket is bound to (useful after bind(0)); 0 if unknown.
    [[nodiscard]] uint16_t localPort() const;
    /// Text of the last error, for logging.
    [[nodiscard]] const std::string& lastError() const { return error_; }
    void close();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    std::string error_;
};

}  // namespace fruitfinder::platform
