#include "fruitfinder/output/track_output.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "fruitfinder/core/byte_io.hpp"
#include "fruitfinder/core/log.hpp"

namespace fruitfinder {

TrackFrame makeTrackFrame(const Frame& frame, const Tracker& tracker, const TrackAxisMap* axes) {
    TrackFrame out;
    out.frame_id = frame.id;
    out.t_ns = frame.t_ns;
    out.image_size = frame.image.size();
    const auto active = tracker.activeTracks();
    out.tracks.reserve(active.size());
    for (const Track* t : active) {
        TrackRecord r{t->id, t->cls, t->state, t->box, t->velocity, t->confidence, {}, 0.f};
        if (axes) {
            if (const auto a = axes->find(t->id); a != axes->end()) {
                r.points = a->second.points;
                r.angle_deg = a->second.angle_deg;
            }
        }
        out.tracks.push_back(std::move(r));
    }
    return out;
}

// ---------------------------------------------------------------------------
// Binary
// ---------------------------------------------------------------------------
namespace {

constexpr std::byte kMagic[4] = {std::byte{'F'}, std::byte{'F'}, std::byte{'T'}, std::byte{'K'}};

uint16_t clampU16(int v) { return static_cast<uint16_t>(std::clamp(v, 0, 65535)); }

}  // namespace

std::vector<std::vector<std::byte>> encodeTrackPackets(const TrackFrame& frame, uint32_t& seq) {
    const size_t n = frame.tracks.size();
    const size_t parts = std::max<size_t>(1, (n + kTrackPacketMaxRecords - 1) / kTrackPacketMaxRecords);
    // Part index and count are single bytes; frames with > 255 * 38 tracks are cut off.
    const size_t sent_parts = std::min<size_t>(parts, 255);
    std::vector<std::vector<std::byte>> out(sent_parts);
    for (size_t p = 0; p < sent_parts; ++p) {
        const size_t begin = p * kTrackPacketMaxRecords;
        const size_t count = std::min(kTrackPacketMaxRecords, n - std::min(n, begin));
        auto& buf = out[p];
        buf.reserve(kTrackPacketHeaderBytes + count * kTrackPacketRecordBytes);
        buf.insert(buf.end(), std::begin(kMagic), std::end(kMagic));
        ByteWriter w(buf);
        w.u8(kTrackPacketVersion);
        w.u8(static_cast<uint8_t>(p));
        w.u8(static_cast<uint8_t>(sent_parts));
        w.u8(static_cast<uint8_t>(count));
        w.u32(seq++);
        w.u16(clampU16(frame.image_size.width));
        w.u16(clampU16(frame.image_size.height));
        w.u64(frame.frame_id);
        w.i64(frame.t_ns);
        for (size_t i = begin; i < begin + count; ++i) {
            const TrackRecord& r = frame.tracks[i];
            w.u32(r.id);
            w.u8(static_cast<uint8_t>(r.cls));
            w.u8(static_cast<uint8_t>(r.state));
            w.u16(0);
            w.f32(r.box.x);
            w.f32(r.box.y);
            w.f32(r.box.width);
            w.f32(r.box.height);
            w.f32(r.velocity.x);
            w.f32(r.velocity.y);
            w.f32(r.confidence);
        }
    }
    return out;
}

std::optional<TrackPacket> decodeTrackPacket(std::span<const std::byte> data) {
    if (data.size() < kTrackPacketHeaderBytes || std::memcmp(data.data(), kMagic, 4) != 0) {
        return std::nullopt;
    }
    ByteReader r(data.subspan(4));
    if (r.u8() != kTrackPacketVersion) {
        return std::nullopt;
    }
    TrackPacket pkt;
    pkt.part = r.u8();
    pkt.parts = r.u8();
    const size_t count = r.u8();
    if (pkt.parts == 0 || pkt.part >= pkt.parts ||
        data.size() != kTrackPacketHeaderBytes + count * kTrackPacketRecordBytes) {
        return std::nullopt;
    }
    pkt.seq = r.u32();
    pkt.frame.image_size.width = r.u16();
    pkt.frame.image_size.height = r.u16();
    pkt.frame.frame_id = r.u64();
    pkt.frame.t_ns = r.i64();
    pkt.frame.tracks.resize(count);
    for (TrackRecord& t : pkt.frame.tracks) {
        t.id = r.u32();
        const uint8_t cls = r.u8();
        const uint8_t state = r.u8();
        (void)r.u16();
        t.cls = cls <= static_cast<uint8_t>(FruitClass::Unknown) ? static_cast<FruitClass>(cls)
                                                                 : FruitClass::Unknown;
        t.state = state <= static_cast<uint8_t>(TrackState::Lost) ? static_cast<TrackState>(state)
                                                                  : TrackState::Lost;
        t.box.x = r.f32();
        t.box.y = r.f32();
        t.box.width = r.f32();
        t.box.height = r.f32();
        t.velocity.x = r.f32();
        t.velocity.y = r.f32();
        t.confidence = r.f32();
    }
    return pkt;
}

// ---------------------------------------------------------------------------
// JSON
// ---------------------------------------------------------------------------
namespace {

/// JSON has no NaN/Inf.
double finite(float v) { return std::isfinite(v) ? static_cast<double>(v) : 0.0; }

void appendTrackJson(std::string& s, const TrackRecord& t) {
    s += cv::format(
        "{\"id\":%u,\"class\":\"%s\",\"state\":\"%s\",\"x\":%.2f,\"y\":%.2f,\"w\":%.2f,"
        "\"h\":%.2f,\"vx\":%.2f,\"vy\":%.2f,\"confidence\":%.3f}",
        t.id, toString(t.cls), toString(t.state), finite(t.box.x), finite(t.box.y),
        finite(t.box.width), finite(t.box.height), finite(t.velocity.x), finite(t.velocity.y),
        finite(t.confidence));
    if (!t.points.empty()) {
        s.pop_back();  // reopen the object
        s += cv::format(",\"angle_deg\":%.1f,\"points\":[", finite(t.angle_deg));
        for (size_t i = 0; i < t.points.size(); ++i) {
            s += cv::format("%s[%.1f,%.1f]", i ? "," : "", finite(t.points[i].x),
                            finite(t.points[i].y));
        }
        s += "]}";
    }
}

std::string jsonRange(const TrackFrame& f, size_t begin, size_t end, int part, int parts) {
    std::string s = cv::format("{\"frame\":%llu,\"t_ns\":%lld,\"width\":%d,\"height\":%d,",
                               static_cast<unsigned long long>(f.frame_id),
                               static_cast<long long>(f.t_ns), f.image_size.width,
                               f.image_size.height);
    if (parts > 1) {
        s += cv::format("\"part\":%d,\"parts\":%d,", part, parts);
    }
    s += "\"tracks\":[";
    for (size_t i = begin; i < end; ++i) {
        if (i > begin) {
            s += ',';
        }
        appendTrackJson(s, f.tracks[i]);
    }
    s += "]}";
    return s;
}

}  // namespace

std::string toJson(const TrackFrame& frame) {
    return jsonRange(frame, 0, frame.tracks.size(), 0, 1);
}

// ---------------------------------------------------------------------------
// Sinks
// ---------------------------------------------------------------------------
bool CsvTrackSink::open(const std::filesystem::path& path, int num_points) {
    path_ = path;
    num_points_ = std::max(0, num_points);
    out_.open(path, std::ios::out | std::ios::trunc);
    if (!out_) {
        logError("Could not write " + path.string());
        return false;
    }
    out_ << "frame_id,t_ns,track_id,class,state,x,y,w,h,vx,vy,confidence";
    if (num_points_ > 0) {
        out_ << ",angle_deg";
        for (int i = 1; i <= num_points_; ++i) {
            out_ << ",p" << i << "x,p" << i << "y";
        }
    }
    out_ << '\n';
    return true;
}

void CsvTrackSink::write(const TrackFrame& f) {
    for (const TrackRecord& t : f.tracks) {
        out_ << cv::format("%llu,%lld,%u,%s,%s,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.3f",
                           static_cast<unsigned long long>(f.frame_id),
                           static_cast<long long>(f.t_ns), t.id, toString(t.cls),
                           toString(t.state), finite(t.box.x), finite(t.box.y),
                           finite(t.box.width), finite(t.box.height), finite(t.velocity.x),
                           finite(t.velocity.y), finite(t.confidence));
        if (num_points_ > 0) {
            const bool has = static_cast<int>(t.points.size()) == num_points_;
            out_ << (has ? cv::format(",%.1f", finite(t.angle_deg)) : std::string(","));
            for (int i = 0; i < num_points_; ++i) {
                out_ << (has ? cv::format(",%.1f,%.1f", finite(t.points[static_cast<size_t>(i)].x),
                                          finite(t.points[static_cast<size_t>(i)].y))
                             : std::string(",,"));
            }
        }
        out_ << '\n';
    }
}

bool JsonLinesTrackSink::open(const std::filesystem::path& path) {
    path_ = path;
    out_.open(path, std::ios::out | std::ios::trunc);
    if (!out_) {
        logError("Could not write " + path.string());
        return false;
    }
    return true;
}

void JsonLinesTrackSink::write(const TrackFrame& f) { out_ << toJson(f) << '\n'; }

std::optional<UdpFormat> parseUdpFormat(std::string_view name) {
    if (name == "binary" || name == "bin") return UdpFormat::Binary;
    if (name == "json") return UdpFormat::Json;
    return std::nullopt;
}

bool UdpTrackSink::open(const std::string& host, uint16_t port, UdpFormat format) {
    format_ = format;
    dest_ = (host.find(':') != std::string::npos ? "[" + host + "]" : host) + ":" +
            std::to_string(port);
    if (!socket_.connectTo(host, port)) {
        logError("UDP output to " + dest_ + ": " + socket_.lastError());
        return false;
    }
    return true;
}

std::string UdpTrackSink::describe() const {
    return std::string("UDP ") + (format_ == UdpFormat::Binary ? "binary" : "JSON") + " -> " +
           dest_;
}

void UdpTrackSink::write(const TrackFrame& f) {
    const auto sendOne = [&](std::span<const std::byte> data) {
        if (socket_.send(data)) {
            ++sent_;
        } else {
            ++errors_;
            if (!error_logged_) {  // log once; a missing receiver must not flood the log
                logWarn("UDP output to " + dest_ + ": " + socket_.lastError());
                error_logged_ = true;
            }
        }
    };
    if (format_ == UdpFormat::Binary) {
        for (const auto& pkt : encodeTrackPackets(f, seq_)) {
            sendOne(pkt);
        }
        return;
    }
    const size_t n = f.tracks.size();
    const size_t parts = std::max<size_t>(1, (n + kJsonTracksPerDatagram - 1) / kJsonTracksPerDatagram);
    for (size_t p = 0; p < parts; ++p) {
        const size_t begin = p * kJsonTracksPerDatagram;
        const std::string s = jsonRange(f, begin, std::min(n, begin + kJsonTracksPerDatagram),
                                        static_cast<int>(p), static_cast<int>(parts));
        sendOne(std::as_bytes(std::span(s.data(), s.size())));
    }
}

}  // namespace fruitfinder
