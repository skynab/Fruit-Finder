#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <opencv2/core.hpp>

#include "fruitfinder/core/frame.hpp"
#include "fruitfinder/detection/fruit.hpp"
#include "fruitfinder/platform/udp_socket.hpp"
#include "fruitfinder/tracking/track_axes.hpp"
#include "fruitfinder/tracking/tracker.hpp"

namespace fruitfinder {

// ---------------------------------------------------------------------------
// Track output: what leaves Fruit-Finder for other programs.
// ---------------------------------------------------------------------------

/// One track in the output, independent of the tracker's internal state.
struct TrackRecord {
    uint32_t id = 0;
    FruitClass cls = FruitClass::Unknown;
    TrackState state = TrackState::Confirmed;
    cv::Rect2f box;        ///< px, image coordinates (top-left origin)
    cv::Point2f velocity;  ///< px/s
    float confidence = 0.f;
    /// Elongated fruit (banana): points along the centre line, tip to tip, and the angle
    /// first -> last point in degrees (x right, y down). Empty when not available. In CSV
    /// and JSON; not in the binary UDP format (its records have a fixed size).
    std::vector<cv::Point2f> points;
    float angle_deg = 0.f;
};

/// All output tracks for one frame.
struct TrackFrame {
    uint64_t frame_id = 0;
    int64_t t_ns = 0;      ///< frame timestamp (source clock)
    cv::Size image_size;
    std::vector<TrackRecord> tracks;
};

/// Confirmed tracks of @p tracker at @p frame, with centre-line points from @p axes if given.
[[nodiscard]] TrackFrame makeTrackFrame(const Frame& frame, const Tracker& tracker,
                                        const TrackAxisMap* axes = nullptr);

// ---------------------------------------------------------------------------
// Binary wire format (UDP). Little-endian, one or more datagrams per frame, each at most
// kTrackPacketMaxBytes so it fits a standard Ethernet MTU without IP fragmentation.
//
//   offset size  field
//   0      4     magic "FFTK"
//   4      1     version (1)
//   5      1     part index (0-based)
//   6      1     part count
//   7      1     records in this datagram
//   8      4     u32 datagram sequence number (increments per datagram; gaps = loss)
//   12     2     u16 image width
//   14     2     u16 image height
//   16     8     u64 frame id
//   24     8     i64 frame timestamp, ns
//   32     36*n  records: u32 id, u8 class, u8 state, u16 reserved (0),
//                f32 x, y, w, h, vx, vy, confidence
//
// class: 0 banana, 1 apple, 2 orange, 3 lemon, 4 grape, 5 blueberry, 6 strawberry,
//        7 pineapple, 8 watermelon, 9 pear, 10 unknown.
// state: 0 tentative, 1 confirmed, 2 lost.
// A frame with no tracks is still sent (one datagram, 0 records) as a heartbeat.
// ---------------------------------------------------------------------------
inline constexpr uint8_t kTrackPacketVersion = 1;
inline constexpr size_t kTrackPacketHeaderBytes = 32;
inline constexpr size_t kTrackPacketRecordBytes = 36;
inline constexpr size_t kTrackPacketMaxBytes = 1400;
inline constexpr size_t kTrackPacketMaxRecords =
    (kTrackPacketMaxBytes - kTrackPacketHeaderBytes) / kTrackPacketRecordBytes;  // 38

/// Encode @p frame as one or more datagrams. @p seq is the sequence number of the first
/// datagram and is advanced by the number of datagrams produced.
[[nodiscard]] std::vector<std::vector<std::byte>> encodeTrackPackets(const TrackFrame& frame,
                                                                     uint32_t& seq);

/// One decoded datagram (a frame may span several; see part/parts).
struct TrackPacket {
    uint32_t seq = 0;
    int part = 0;
    int parts = 1;
    TrackFrame frame;  ///< holds only this datagram's records
};
/// Decode one datagram. nullopt if it is not a valid version-1 track packet.
[[nodiscard]] std::optional<TrackPacket> decodeTrackPacket(std::span<const std::byte> data);

// ---------------------------------------------------------------------------
// JSON: one object per frame, e.g.
//   {"frame":12,"t_ns":400000000,"width":1280,"height":1024,"tracks":[
//     {"id":3,"class":"apple","state":"confirmed","x":100.25,"y":40.5,"w":30,"h":31,
//      "vx":120.4,"vy":-3.1,"confidence":0.912}]}
// Tracks with centre-line points (banana) add
//   "angle_deg":-12.3,"points":[[x,y],[x,y],[x,y],[x,y]]
// ---------------------------------------------------------------------------
[[nodiscard]] std::string toJson(const TrackFrame& frame);

// ---------------------------------------------------------------------------
// Sinks
// ---------------------------------------------------------------------------
class ITrackSink {
public:
    virtual ~ITrackSink() = default;
    virtual void write(const TrackFrame& frame) = 0;
    [[nodiscard]] virtual std::string describe() const = 0;
};

/// CSV, one row per track: frame_id,t_ns,track_id,class,state,x,y,w,h,vx,vy,confidence,
/// angle_deg,p1x,p1y,...,pNx,pNy (N = @p num_points; empty cells when a track has no points).
class CsvTrackSink final : public ITrackSink {
public:
    bool open(const std::filesystem::path& path, int num_points = 4);
    void write(const TrackFrame& frame) override;
    [[nodiscard]] std::string describe() const override { return "CSV " + path_.string(); }

private:
    std::ofstream out_;
    std::filesystem::path path_;
    int num_points_ = 4;
};

/// JSON Lines: one toJson() object per frame and line.
class JsonLinesTrackSink final : public ITrackSink {
public:
    bool open(const std::filesystem::path& path);
    void write(const TrackFrame& frame) override;
    [[nodiscard]] std::string describe() const override { return "JSON " + path_.string(); }

private:
    std::ofstream out_;
    std::filesystem::path path_;
};

enum class UdpFormat { Binary, Json };
[[nodiscard]] std::optional<UdpFormat> parseUdpFormat(std::string_view name);

/// Streams every frame's tracks over UDP (unicast, broadcast or multicast address).
/// Binary: see the wire format above. Json: one toJson() object per datagram, with
/// "part"/"parts" added when a frame needs more than one datagram.
class UdpTrackSink final : public ITrackSink {
public:
    bool open(const std::string& host, uint16_t port, UdpFormat format);
    void write(const TrackFrame& frame) override;
    [[nodiscard]] std::string describe() const override;
    [[nodiscard]] uint64_t datagramsSent() const { return sent_; }
    [[nodiscard]] uint64_t sendErrors() const { return errors_; }

private:
    platform::UdpSocket socket_;
    UdpFormat format_ = UdpFormat::Binary;
    std::string dest_;
    uint32_t seq_ = 0;
    uint64_t sent_ = 0;
    uint64_t errors_ = 0;
    bool error_logged_ = false;
};

/// Tracks per JSON datagram: keeps each datagram below ~1400 bytes.
inline constexpr size_t kJsonTracksPerDatagram = 8;

/// Fan-out to every configured sink.
class TrackOutputs {
public:
    void add(std::unique_ptr<ITrackSink> sink) { sinks_.push_back(std::move(sink)); }
    [[nodiscard]] bool empty() const { return sinks_.empty(); }
    void write(const TrackFrame& frame) {
        for (auto& s : sinks_) {
            s->write(frame);
        }
    }
    [[nodiscard]] const std::vector<std::unique_ptr<ITrackSink>>& sinks() const { return sinks_; }

private:
    std::vector<std::unique_ptr<ITrackSink>> sinks_;
};

}  // namespace fruitfinder
