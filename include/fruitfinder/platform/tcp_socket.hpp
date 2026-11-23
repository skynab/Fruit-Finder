#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>

namespace fruitfinder::platform {

enum class IoResult { Ok, Timeout, Closed, Error, Cancelled };
[[nodiscard]] const char* toString(IoResult r);

/// Portable TCP connection (Winsock on Windows, BSD sockets elsewhere), IPv4 and IPv6.
/// Non-blocking underneath: every call waits at most its timeout, so threads using it can
/// always be stopped. One thread may send while another receives.
class TcpStream {
public:
    TcpStream();
    ~TcpStream();
    TcpStream(const TcpStream&) = delete;
    TcpStream& operator=(const TcpStream&) = delete;
    TcpStream(TcpStream&&) noexcept;
    TcpStream& operator=(TcpStream&&) noexcept;

    /// Connect to @p host (name or address) within @p timeout_ms.
    bool connect(const std::string& host, uint16_t port, int timeout_ms);

    /// Send all of @p data. Waits for buffer space in short steps; returns Timeout if no
    /// progress is possible for @p timeout_ms (-1 = no limit), Cancelled as soon as
    /// @p cancelled returns true (the stream is then mid-message: close it).
    IoResult sendAll(std::span<const std::byte> data, int timeout_ms = -1,
                     const std::function<bool()>& cancelled = {});
    /// Receive exactly data.size() bytes. Timeout if nothing arrives for @p timeout_ms
    /// (-1 = no limit); Closed if the peer closed the connection.
    IoResult recvAll(std::span<std::byte> data, int timeout_ms,
                     const std::function<bool()>& cancelled = {});

    /// Socket buffer sizes in bytes (large buffers help high-bandwidth streams).
    void setBufferSizes(int send_bytes, int recv_bytes);

    [[nodiscard]] bool isOpen() const;
    /// "address:port" of the other end, for logging.
    [[nodiscard]] const std::string& peer() const { return peer_; }
    [[nodiscard]] const std::string& lastError() const { return error_; }
    void close();

private:
    friend class TcpListener;
    struct Impl;
    std::unique_ptr<Impl> impl_;
    std::string peer_;
    std::string error_;
};

/// Listening TCP socket.
class TcpListener {
public:
    TcpListener();
    ~TcpListener();
    TcpListener(const TcpListener&) = delete;
    TcpListener& operator=(const TcpListener&) = delete;

    /// Listen on @p port (0 = any free port), all interfaces (IPv4) or @p host.
    bool listen(uint16_t port, const std::string& host = {});
    /// Wait up to @p timeout_ms for a connection. nullptr on timeout or error.
    [[nodiscard]] std::unique_ptr<TcpStream> accept(int timeout_ms);

    [[nodiscard]] bool isOpen() const;
    [[nodiscard]] uint16_t localPort() const;
    [[nodiscard]] const std::string& lastError() const { return error_; }
    void close();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    std::string error_;
};

}  // namespace fruitfinder::platform
