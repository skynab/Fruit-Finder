#pragma once
// Private helpers shared by the UDP and TCP socket implementations: the per-OS socket
// types, Winsock start-up, error text and poll(). Not part of the public API.

#include <string>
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
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <unistd.h>
#endif

namespace fruitfinder::platform::detail {

#if defined(_WIN32)
using NativeSocket = SOCKET;
using SockLen = int;
inline constexpr NativeSocket kInvalidSocket = INVALID_SOCKET;
inline constexpr short kPollIn = POLLRDNORM;
inline constexpr short kPollOut = POLLWRNORM;
inline int lastSocketError() { return WSAGetLastError(); }
inline void closeSocket(NativeSocket s) { closesocket(s); }
inline bool wouldBlock(int code) { return code == WSAEWOULDBLOCK; }
inline bool connectInProgress(int code) { return code == WSAEWOULDBLOCK || code == WSAEINPROGRESS; }
inline int pollSocket(NativeSocket s, short events, int timeout_ms) {
    WSAPOLLFD p{};
    p.fd = s;
    p.events = events;
    const int r = WSAPoll(&p, 1, timeout_ms);
    if (r > 0 && (p.revents & (POLLERR | POLLHUP | POLLNVAL)) != 0 && (p.revents & events) == 0) {
        return 1;  // let the following send/recv report the error
    }
    return r;
}
inline bool setNonBlocking(NativeSocket s) {
    u_long on = 1;
    return ioctlsocket(s, FIONBIO, &on) == 0;
}
/// Winsock needs WSAStartup once per process; done on first use, never cleaned up.
inline bool ensureSockets() {
    static const bool ok = [] {
        WSADATA data;
        return WSAStartup(MAKEWORD(2, 2), &data) == 0;
    }();
    return ok;
}
#else
using NativeSocket = int;
using SockLen = socklen_t;
inline constexpr NativeSocket kInvalidSocket = -1;
inline constexpr short kPollIn = POLLIN;
inline constexpr short kPollOut = POLLOUT;
inline int lastSocketError() { return errno; }
inline void closeSocket(NativeSocket s) { ::close(s); }
inline bool wouldBlock(int code) { return code == EAGAIN || code == EWOULDBLOCK || code == EINTR; }
inline bool connectInProgress(int code) { return code == EINPROGRESS || code == EINTR; }
inline int pollSocket(NativeSocket s, short events, int timeout_ms) {
    pollfd p{};
    p.fd = s;
    p.events = events;
    int r = 0;
    do {
        r = ::poll(&p, 1, timeout_ms);
    } while (r < 0 && errno == EINTR);
    return r;
}
inline bool setNonBlocking(NativeSocket s) {
    const int flags = fcntl(s, F_GETFL, 0);
    return flags >= 0 && fcntl(s, F_SETFL, flags | O_NONBLOCK) == 0;
}
inline bool ensureSockets() { return true; }
#endif

inline std::string socketErrorText(const char* what, int code) {
    return std::string(what) + ": " + std::system_category().message(code);
}

}  // namespace fruitfinder::platform::detail
