// fruitfinder_listen: receive and print the track stream sent by `fruitfinder --udp=...`.
// Also a reference for decoding the binary format in your own program (see
// include/fruitfinder/output/track_output.hpp, or tools/receive_tracks.py for Python).
//
//   fruitfinder_listen --port=9870
//   fruitfinder_listen --port=9870 --quiet        (statistics only)

#include <array>
#include <cstdio>
#include <cstdlib>
#include <string>

#include <opencv2/core.hpp>

#include "fruitfinder/core/clock.hpp"
#include "fruitfinder/core/log.hpp"
#include "fruitfinder/output/track_output.hpp"
#include "fruitfinder/platform/udp_socket.hpp"

using namespace fruitfinder;

int main(int argc, char** argv) {
    const char* keys =
        "{help h ? |      | show this help}"
        "{port p   | 9870 | UDP port to listen on}"
        "{host     |      | local address to bind (default: all interfaces, IPv4)}"
        "{frames n | 0    | exit after this many frames (0 = no limit)}"
        "{timeout  | 0    | exit after this many seconds without data (0 = wait forever)}"
        "{quiet q  |      | print statistics only, not every frame}";
    cv::CommandLineParser args(argc, argv, keys);
    args.about("Fruit-Finder track stream receiver");
    if (args.has("help")) {
        args.printMessage();
        return 0;
    }
    const int port = args.get<int>("port");
    const std::string host = args.get<std::string>("host");
    const long long max_frames = args.get<int>("frames");
    const double timeout_s = args.get<double>("timeout");
    const bool quiet = args.has("quiet");
    if (!args.check()) {
        args.printErrors();
        return 2;
    }
    if (port <= 0 || port > 65535) {
        logError("--port must be 1..65535");
        return 2;
    }

    platform::UdpSocket sock;
    if (!sock.bind(static_cast<uint16_t>(port), host)) {
        logError("Cannot listen on port " + std::to_string(port) + ": " + sock.lastError());
        return 1;
    }
    logInfo(cv::format("Listening for tracks on UDP port %u (Ctrl+C to stop)", sock.localPort()));

    std::array<std::byte, 65536> buf{};
    long long frames = 0;
    unsigned long long datagrams = 0, lost = 0, invalid = 0;
    bool have_seq = false;
    uint32_t next_seq = 0;
    int64_t last_data = nowNs();
    int64_t last_stats = nowNs();
    unsigned long long stats_datagrams = 0;

    while (max_frames <= 0 || frames < max_frames) {
        const int n = sock.receive(buf, 200);
        const int64_t now = nowNs();
        if (n < 0) {
            logError(sock.lastError());
            return 1;
        }
        if (n > 0) {
            last_data = now;
            ++datagrams;
            ++stats_datagrams;
            const std::span<const std::byte> data(buf.data(), static_cast<size_t>(n));
            if (static_cast<char>(data[0]) == '{') {
                // JSON format: print as received. Count a frame on its last part.
                const std::string text(reinterpret_cast<const char*>(data.data()), data.size());
                if (!quiet) {
                    std::printf("%s\n", text.c_str());
                }
                const size_t parts_at = text.find("\"parts\":");
                const size_t part_at = text.find("\"part\":");
                if (parts_at == std::string::npos ||
                    std::atoi(text.c_str() + part_at + 7) + 1 == std::atoi(text.c_str() + parts_at + 8)) {
                    ++frames;
                }
            } else if (const auto pkt = decodeTrackPacket(data)) {
                if (have_seq && pkt->seq != next_seq) {
                    lost += static_cast<uint32_t>(pkt->seq - next_seq);  // wraps correctly
                }
                have_seq = true;
                next_seq = pkt->seq + 1;
                if (pkt->part + 1 == pkt->parts) {
                    ++frames;
                }
                if (!quiet) {
                    const TrackFrame& f = pkt->frame;
                    std::printf("frame %llu  t=%.4f s  %zu track(s)%s\n",
                                static_cast<unsigned long long>(f.frame_id), nsToSeconds(f.t_ns),
                                f.tracks.size(),
                                pkt->parts > 1 ? cv::format("  [part %d/%d]", pkt->part + 1,
                                                            pkt->parts).c_str()
                                               : "");
                    for (const TrackRecord& t : f.tracks) {
                        std::printf("  #%-4u %-10s centre (%7.1f, %7.1f)  size %5.1f x %5.1f  "
                                    "v (%7.1f, %7.1f) px/s  conf %.2f\n",
                                    t.id, toString(t.cls), t.box.x + t.box.width / 2,
                                    t.box.y + t.box.height / 2, t.box.width, t.box.height,
                                    t.velocity.x, t.velocity.y, t.confidence);
                    }
                }
            } else {
                ++invalid;
            }
        }
        if (now - last_stats >= secondsToNs(1.0)) {
            if (quiet && stats_datagrams > 0) {
                logInfo(cv::format("%llu frames  %llu datagrams/s  lost %llu  invalid %llu", frames,
                                   stats_datagrams, lost, invalid));
            }
            stats_datagrams = 0;
            last_stats = now;
        }
        if (timeout_s > 0 && now - last_data >= secondsToNs(timeout_s)) {
            logInfo("No data for " + cv::format("%.1f", timeout_s) + " s, stopping");
            break;
        }
    }
    logInfo(cv::format("Received %lld frames in %llu datagrams; lost %llu, invalid %llu", frames,
                       datagrams, lost, invalid));
    return 0;
}
