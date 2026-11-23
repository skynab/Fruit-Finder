#include "fruitfinder/platform/tcp_socket.hpp"

#include <algorithm>
#include <chrono>

#include "socket_common.hpp"

namespace fruitfinder::platform {

using namespace detail;

namespace {

using Clock = std::chrono::steady_clock;
constexpr int kStepMs = 100;  // longest single wait, so cancellation is noticed quickly

#if defined(__linux__)
constexpr int kSendFlags = MSG_NOSIGNAL;  // a closed peer must not raise SIGPIPE
#else
constexpr int kSendFlags = 0;
#endif

/// Settings every connected socket gets: no Nagle delay (frames go out immediately), no
/// SIGPIPE on macOS, non-blocking I/O.
void configureConnected(NativeSocket s) {
    const int on = 1;
    setsockopt(s, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&on), sizeof(on));
#if defined(__APPLE__)
    setsockopt(s, SOL_SOCKET, SO_NOSIGPIPE, &on, sizeof(on));
#endif
    setNonBlocking(s);
}

std::string addressText(const sockaddr* addr, SockLen len) {
    char host[NI_MAXHOST] = {};
    char serv[NI_MAXSERV] = {};
    if (getnameinfo(addr, len, host, sizeof(host), serv, sizeof(serv),
                    NI_NUMERICHOST | NI_NUMERICSERV) != 0) {
        return "?";
    }
    const std::string h(host);
    return (h.find(':') != std::string::npos ? "[" + h + "]" : h) + ":" + serv;
}

/// Wait for a non-blocking connect to finish. Uses select() on Windows, where WSAPoll
/// did not report failed connects on older versions.
bool waitConnected(NativeSocket s, int timeout_ms, std::string& error) {
#if defined(_WIN32)
    fd_set wr, ex;
    FD_ZERO(&wr);
    FD_ZERO(&ex);
    FD_SET(s, &wr);
    FD_SET(s, &ex);
    timeval tv{timeout_ms / 1000, (timeout_ms % 1000) * 1000};
    const int r = select(0, nullptr, &wr, &ex, timeout_ms < 0 ? nullptr : &tv);
#else
    const int r = pollSocket(s, kPollOut, timeout_ms);
#endif
    if (r == 0) {
        error = "connect: timed out";
        return false;
    }
    if (r < 0) {
        error = socketErrorText("connect", lastSocketError());
        return false;
    }
    int so_error = 0;
    SockLen len = sizeof(so_error);
    getsockopt(s, SOL_SOCKET, SO_ERROR, reinterpret_cast<char*>(&so_error), &len);
    if (so_error != 0) {
        error = socketErrorText("connect", so_error);
        return false;
    }
    return true;
}

int remainingMs(Clock::time_point last_progress, int timeout_ms) {
    if (timeout_ms < 0) {
        return kStepMs;
    }
    const auto waited = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - last_progress).count();
    return static_cast<int>(std::max<long long>(0, timeout_ms - waited));
}

}  // namespace

const char* toString(IoResult r) {
    switch (r) {
        case IoResult::Ok: return "ok";
        case IoResult::Timeout: return "timed out";
        case IoResult::Closed: return "connection closed";
        case IoResult::Error: return "error";
        case IoResult::Cancelled: return "cancelled";
    }
    return "?";
}

// ---------------------------------------------------------------------------- TcpStream

struct TcpStream::Impl {
    NativeSocket sock = kInvalidSocket;
    explicit Impl(NativeSocket s) : sock(s) {}
    ~Impl() {
        if (sock != kInvalidSocket) {
            closeSocket(sock);
        }
    }
    Impl(const Impl&) = delete;
    Impl& operator=(const Impl&) = delete;
};

TcpStream::TcpStream() = default;
TcpStream::~TcpStream() = default;
TcpStream::TcpStream(TcpStream&&) noexcept = default;
TcpStream& TcpStream::operator=(TcpStream&&) noexcept = default;

bool TcpStream::isOpen() const { return impl_ && impl_->sock != kInvalidSocket; }

void TcpStream::close() { impl_.reset(); }

bool TcpStream::connect(const std::string& host, uint16_t port, int timeout_ms) {
    close();
    if (!ensureSockets()) {
        error_ = "WSAStartup failed";
        return false;
    }
    addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_protocol = IPPROTO_TCP;
    addrinfo* result = nullptr;
    const std::string port_text = std::to_string(port);
    if (getaddrinfo(host.c_str(), port_text.c_str(), &hints, &result) != 0 || result == nullptr) {
        error_ = "Cannot resolve '" + host + "'";
        return false;
    }
    for (addrinfo* ai = result; ai != nullptr; ai = ai->ai_next) {
        const NativeSocket s = ::socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
        if (s == kInvalidSocket) {
            error_ = socketErrorText("socket", lastSocketError());
            continue;
        }
        configureConnected(s);
        bool ok = ::connect(s, ai->ai_addr, static_cast<SockLen>(ai->ai_addrlen)) == 0;
        if (!ok) {
            const int code = lastSocketError();
            if (connectInProgress(code)) {
                ok = waitConnected(s, timeout_ms, error_);
            } else {
                error_ = socketErrorText("connect", code);
            }
        }
        if (!ok) {
            closeSocket(s);
            continue;
        }
        impl_ = std::make_unique<Impl>(s);
        peer_ = addressText(ai->ai_addr, static_cast<SockLen>(ai->ai_addrlen));
        error_.clear();
        break;
    }
    freeaddrinfo(result);
    return isOpen();
}

void TcpStream::setBufferSizes(int send_bytes, int recv_bytes) {
    if (!isOpen()) {
        return;
    }
    setsockopt(impl_->sock, SOL_SOCKET, SO_SNDBUF, reinterpret_cast<const char*>(&send_bytes), sizeof(send_bytes));
    setsockopt(impl_->sock, SOL_SOCKET, SO_RCVBUF, reinterpret_cast<const char*>(&recv_bytes), sizeof(recv_bytes));
}

IoResult TcpStream::sendAll(std::span<const std::byte> data, int timeout_ms,
                            const std::function<bool()>& cancelled) {
    if (!isOpen()) {
        error_ = "not connected";
        return IoResult::Error;
    }
    size_t done = 0;
    auto last_progress = Clock::now();
    while (done < data.size()) {
        if (cancelled && cancelled()) {
            return IoResult::Cancelled;
        }
        const size_t chunk = std::min<size_t>(data.size() - done, size_t{1} << 30);
        const auto* p = reinterpret_cast<const char*>(data.data() + done);
#if defined(_WIN32)
        const int n = ::send(impl_->sock, p, static_cast<int>(chunk), kSendFlags);
#else
        const ssize_t n = ::send(impl_->sock, p, chunk, kSendFlags);
#endif
        if (n > 0) {
            done += static_cast<size_t>(n);
            last_progress = Clock::now();
            continue;
        }
        const int code = lastSocketError();
        if (n < 0 && !wouldBlock(code)) {
            error_ = socketErrorText("send", code);
            return IoResult::Error;
        }
        const int left = remainingMs(last_progress, timeout_ms);
        if (left == 0) {
            error_ = "send: timed out";
            return IoResult::Timeout;
        }
        pollSocket(impl_->sock, kPollOut, std::min(left, kStepMs));
    }
    return IoResult::Ok;
}

IoResult TcpStream::recvAll(std::span<std::byte> data, int timeout_ms,
                            const std::function<bool()>& cancelled) {
    if (!isOpen()) {
        error_ = "not connected";
        return IoResult::Error;
    }
    size_t done = 0;
    auto last_progress = Clock::now();
    while (done < data.size()) {
        if (cancelled && cancelled()) {
            return IoResult::Cancelled;
        }
        const size_t chunk = std::min<size_t>(data.size() - done, size_t{1} << 30);
        auto* p = reinterpret_cast<char*>(data.data() + done);
#if defined(_WIN32)
        const int n = ::recv(impl_->sock, p, static_cast<int>(chunk), 0);
#else
        const ssize_t n = ::recv(impl_->sock, p, chunk, 0);
#endif
        if (n > 0) {
            done += static_cast<size_t>(n);
            last_progress = Clock::now();
            continue;
        }
        if (n == 0) {
            error_ = "connection closed by peer";
            return IoResult::Closed;
        }
        const int code = lastSocketError();
        if (!wouldBlock(code)) {
            error_ = socketErrorText("recv", code);
            return IoResult::Error;
        }
        const int left = remainingMs(last_progress, timeout_ms);
        if (left == 0) {
            error_ = "recv: timed out";
            return IoResult::Timeout;
        }
        pollSocket(impl_->sock, kPollIn, std::min(left, kStepMs));
    }
    return IoResult::Ok;
}

// ---------------------------------------------------------------------------- TcpListener

struct TcpListener::Impl {
    NativeSocket sock = kInvalidSocket;
    ~Impl() {
        if (sock != kInvalidSocket) {
            closeSocket(sock);
        }
    }
};

TcpListener::TcpListener() = default;
TcpListener::~TcpListener() = default;

bool TcpListener::isOpen() const { return impl_ && impl_->sock != kInvalidSocket; }

void TcpListener::close() { impl_.reset(); }

bool TcpListener::listen(uint16_t port, const std::string& host) {
    close();
    if (!ensureSockets()) {
        error_ = "WSAStartup failed";
        return false;
    }
    addrinfo hints{};
    hints.ai_family = host.empty() ? AF_INET : AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_protocol = IPPROTO_TCP;
    hints.ai_flags = AI_PASSIVE;
    addrinfo* result = nullptr;
    const std::string port_text = std::to_string(port);
    if (getaddrinfo(host.empty() ? nullptr : host.c_str(), port_text.c_str(), &hints, &result) != 0 ||
        result == nullptr) {
        error_ = "Cannot resolve '" + host + "'";
        return false;
    }
    auto impl = std::make_unique<Impl>();
    for (addrinfo* ai = result; ai != nullptr; ai = ai->ai_next) {
        const NativeSocket s = ::socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
        if (s == kInvalidSocket) {
            error_ = socketErrorText("socket", lastSocketError());
            continue;
        }
#if !defined(_WIN32)
        // Allow restarting the server right away (port in TIME_WAIT). On Windows the same
        // option would let another program take over the port, so it is not set there.
        const int on = 1;
        setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &on, sizeof(on));
#endif
        if (::bind(s, ai->ai_addr, static_cast<SockLen>(ai->ai_addrlen)) != 0 || ::listen(s, 4) != 0) {
            error_ = socketErrorText("bind/listen", lastSocketError());
            closeSocket(s);
            continue;
        }
        setNonBlocking(s);
        impl->sock = s;
        break;
    }
    freeaddrinfo(result);
    if (impl->sock == kInvalidSocket) {
        return false;
    }
    impl_ = std::move(impl);
    return true;
}

std::unique_ptr<TcpStream> TcpListener::accept(int timeout_ms) {
    if (!isOpen()) {
        error_ = "not listening";
        return nullptr;
    }
    if (pollSocket(impl_->sock, kPollIn, timeout_ms) <= 0) {
        return nullptr;
    }
    sockaddr_storage addr{};
    SockLen len = sizeof(addr);
    const NativeSocket s = ::accept(impl_->sock, reinterpret_cast<sockaddr*>(&addr), &len);
    if (s == kInvalidSocket) {
        const int code = lastSocketError();
        if (!wouldBlock(code)) {
            error_ = socketErrorText("accept", code);
        }
        return nullptr;
    }
    configureConnected(s);
    auto stream = std::make_unique<TcpStream>();
    stream->impl_ = std::make_unique<TcpStream::Impl>(s);
    stream->peer_ = addressText(reinterpret_cast<const sockaddr*>(&addr), len);
    return stream;
}

uint16_t TcpListener::localPort() const {
    if (!isOpen()) {
        return 0;
    }
    sockaddr_storage addr{};
    SockLen len = sizeof(addr);
    if (getsockname(impl_->sock, reinterpret_cast<sockaddr*>(&addr), &len) != 0) {
        return 0;
    }
    if (addr.ss_family == AF_INET) {
        return ntohs(reinterpret_cast<const sockaddr_in*>(&addr)->sin_port);
    }
    if (addr.ss_family == AF_INET6) {
        return ntohs(reinterpret_cast<const sockaddr_in6*>(&addr)->sin6_port);
    }
    return 0;
}

}  // namespace fruitfinder::platform
