#include "fruitfinder/platform/udp_socket.hpp"

#include <charconv>
#include <cstring>
#include <system_error>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <arpa/inet.h>
#include <cerrno>
#include <netdb.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <unistd.h>
#endif

namespace fruitfinder::platform {

namespace {

#if defined(_WIN32)
using NativeSocket = SOCKET;
using SockLen = int;
constexpr NativeSocket kInvalid = INVALID_SOCKET;
int lastSocketError() { return WSAGetLastError(); }
void closeNative(NativeSocket s) { closesocket(s); }
int pollOne(NativeSocket s, int timeout_ms) {
    WSAPOLLFD p{};
    p.fd = s;
    p.events = POLLRDNORM;
    return WSAPoll(&p, 1, timeout_ms);
}
/// Winsock needs WSAStartup once per process; done on first use, never cleaned up.
bool ensureWinsock() {
    static const bool ok = [] {
        WSADATA data;
        return WSAStartup(MAKEWORD(2, 2), &data) == 0;
    }();
    return ok;
}
#else
using NativeSocket = int;
using SockLen = socklen_t;
constexpr NativeSocket kInvalid = -1;
int lastSocketError() { return errno; }
void closeNative(NativeSocket s) { ::close(s); }
int pollOne(NativeSocket s, int timeout_ms) {
    pollfd p{};
    p.fd = s;
    p.events = POLLIN;
    int r = 0;
    do {
        r = ::poll(&p, 1, timeout_ms);
    } while (r < 0 && errno == EINTR);
    return r;
}
bool ensureWinsock() { return true; }
#endif

std::string errorText(const char* what, int code) {
    return std::string(what) + ": " + std::system_category().message(code);
}

}  // namespace

std::optional<HostPort> parseHostPort(std::string_view spec) {
    HostPort hp;
    std::string_view port_text;
    if (!spec.empty() && spec.front() == '[') {  // [IPv6]:PORT
        const size_t close = spec.find(']');
        if (close == std::string_view::npos || close + 1 >= spec.size() || spec[close + 1] != ':') {
            return std::nullopt;
        }
        hp.host = std::string(spec.substr(1, close - 1));
        port_text = spec.substr(close + 2);
    } else {
        const size_t colon = spec.rfind(':');
        if (colon == std::string_view::npos) {
            return std::nullopt;
        }
        hp.host = std::string(spec.substr(0, colon));
        if (hp.host.find(':') != std::string::npos) {
            return std::nullopt;  // bare IPv6 needs brackets
        }
        port_text = spec.substr(colon + 1);
    }
    unsigned value = 0;
    const auto [end, ec] = std::from_chars(port_text.data(), port_text.data() + port_text.size(), value);
    if (ec != std::errc{} || end != port_text.data() + port_text.size() || value == 0 ||
        value > 65535) {
        return std::nullopt;
    }
    hp.port = static_cast<uint16_t>(value);
    return hp;
}

struct UdpSocket::Impl {
    NativeSocket sock = kInvalid;
    sockaddr_storage dest{};
    int dest_len = 0;

    ~Impl() {
        if (sock != kInvalid) {
            closeNative(sock);
        }
    }
};

UdpSocket::UdpSocket() = default;
UdpSocket::~UdpSocket() = default;
UdpSocket::UdpSocket(UdpSocket&&) noexcept = default;
UdpSocket& UdpSocket::operator=(UdpSocket&&) noexcept = default;

bool UdpSocket::isOpen() const { return impl_ && impl_->sock != kInvalid; }

void UdpSocket::close() { impl_.reset(); }

bool UdpSocket::connectTo(const std::string& host, uint16_t port) {
    close();
    if (!ensureWinsock()) {
        error_ = "WSAStartup failed";
        return false;
    }
    addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_DGRAM;
    hints.ai_protocol = IPPROTO_UDP;
    addrinfo* result = nullptr;
    const std::string port_text = std::to_string(port);
    const int rc = getaddrinfo(host.empty() ? "127.0.0.1" : host.c_str(), port_text.c_str(),
                               &hints, &result);
    if (rc != 0 || result == nullptr) {
        error_ = "Cannot resolve '" + host + "'";
        return false;
    }
    auto impl = std::make_unique<Impl>();
    for (addrinfo* ai = result; ai != nullptr; ai = ai->ai_next) {
        const NativeSocket s = ::socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
        if (s == kInvalid) {
            error_ = errorText("socket", lastSocketError());
            continue;
        }
        const int on = 1;
        setsockopt(s, SOL_SOCKET, SO_BROADCAST, reinterpret_cast<const char*>(&on), sizeof(on));
        impl->sock = s;
        std::memcpy(&impl->dest, ai->ai_addr, ai->ai_addrlen);
        impl->dest_len = static_cast<int>(ai->ai_addrlen);
        break;
    }
    freeaddrinfo(result);
    if (impl->sock == kInvalid) {
        return false;
    }
    impl_ = std::move(impl);
    return true;
}

bool UdpSocket::bind(uint16_t port, const std::string& host) {
    close();
    if (!ensureWinsock()) {
        error_ = "WSAStartup failed";
        return false;
    }
    addrinfo hints{};
    hints.ai_family = host.empty() ? AF_INET : AF_UNSPEC;
    hints.ai_socktype = SOCK_DGRAM;
    hints.ai_protocol = IPPROTO_UDP;
    hints.ai_flags = AI_PASSIVE;
    addrinfo* result = nullptr;
    const std::string port_text = std::to_string(port);
    const int rc = getaddrinfo(host.empty() ? nullptr : host.c_str(), port_text.c_str(), &hints,
                               &result);
    if (rc != 0 || result == nullptr) {
        error_ = "Cannot resolve '" + host + "'";
        return false;
    }
    auto impl = std::make_unique<Impl>();
    for (addrinfo* ai = result; ai != nullptr; ai = ai->ai_next) {
        const NativeSocket s = ::socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
        if (s == kInvalid) {
            error_ = errorText("socket", lastSocketError());
            continue;
        }
        const int on = 1;
        setsockopt(s, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&on), sizeof(on));
        if (::bind(s, ai->ai_addr, static_cast<SockLen>(ai->ai_addrlen)) != 0) {
            error_ = errorText("bind", lastSocketError());
            closeNative(s);
            continue;
        }
        impl->sock = s;
        break;
    }
    freeaddrinfo(result);
    if (impl->sock == kInvalid) {
        return false;
    }
    impl_ = std::move(impl);
    return true;
}

bool UdpSocket::send(std::span<const std::byte> data) {
    if (!isOpen() || impl_->dest_len == 0) {
        error_ = "socket not open for sending";
        return false;
    }
    const auto* bytes = reinterpret_cast<const char*>(data.data());
#if defined(_WIN32)
    const int sent = ::sendto(impl_->sock, bytes, static_cast<int>(data.size()), 0,
                              reinterpret_cast<const sockaddr*>(&impl_->dest), impl_->dest_len);
#else
    const ssize_t sent = ::sendto(impl_->sock, bytes, data.size(), 0,
                                  reinterpret_cast<const sockaddr*>(&impl_->dest),
                                  static_cast<socklen_t>(impl_->dest_len));
#endif
    if (sent < 0 || static_cast<size_t>(sent) != data.size()) {
        error_ = errorText("sendto", lastSocketError());
        return false;
    }
    return true;
}

int UdpSocket::receive(std::span<std::byte> buf, int timeout_ms) {
    if (!isOpen()) {
        error_ = "socket not open";
        return -1;
    }
    const int ready = pollOne(impl_->sock, timeout_ms);
    if (ready == 0) {
        return 0;
    }
    if (ready < 0) {
        error_ = errorText("poll", lastSocketError());
        return -1;
    }
    auto* bytes = reinterpret_cast<char*>(buf.data());
#if defined(_WIN32)
    const int n = ::recvfrom(impl_->sock, bytes, static_cast<int>(buf.size()), 0, nullptr, nullptr);
    if (n == SOCKET_ERROR) {
        const int code = WSAGetLastError();
        if (code == WSAEMSGSIZE) {
            return static_cast<int>(buf.size());  // truncated, buffer is full
        }
        if (code == WSAECONNRESET) {
            return 0;  // ICMP "port unreachable" from an earlier send; not a real error
        }
        error_ = errorText("recvfrom", code);
        return -1;
    }
    return n;
#else
    const ssize_t n = ::recvfrom(impl_->sock, bytes, buf.size(), 0, nullptr, nullptr);
    if (n < 0) {
        const int code = errno;
        if (code == EINTR || code == EAGAIN || code == ECONNREFUSED) {
            return 0;
        }
        error_ = errorText("recvfrom", code);
        return -1;
    }
    return static_cast<int>(n);
#endif
}

uint16_t UdpSocket::localPort() const {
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
