#include "fruitfinder/sources/network_source.hpp"

#include <array>
#include <vector>

#include "fruitfinder/core/log.hpp"

namespace fruitfinder {

namespace {
int toMs(double s) { return static_cast<int>(s * 1000.0); }
}  // namespace

bool NetworkSource::open() {
    close();
    if (!stream_.connect(opts_.host, opts_.port, toMs(opts_.connect_timeout_s))) {
        logError(cv::format("Cannot connect to frame server %s:%u: %s", opts_.host.c_str(),
                            opts_.port, stream_.lastError().c_str()));
        return false;
    }
    stream_.setBufferSizes(1 << 16, 8 << 20);
    std::array<std::byte, kStreamHelloFixedBytes> fixed{};
    size_t desc_len = 0;
    std::optional<StreamHello> hello;
    if (stream_.recvAll(fixed, toMs(opts_.connect_timeout_s)) == platform::IoResult::Ok) {
        hello = decodeStreamHelloFixed(fixed, desc_len);
    }
    if (!hello) {
        logError("Frame server at " + stream_.peer() + " did not send a valid Fruit-Finder stream header");
        stream_.close();
        return false;
    }
    std::vector<std::byte> desc(desc_len);
    if (desc_len > 0 && stream_.recvAll(desc, toMs(opts_.connect_timeout_s)) != platform::IoResult::Ok) {
        logError("Frame server at " + stream_.peer() + ": " + stream_.lastError());
        stream_.close();
        return false;
    }
    hello->description.assign(reinterpret_cast<const char*>(desc.data()), desc.size());
    hello_ = *hello;
    size_ = hello_.size;
    format_ = hello_.format;
    have_id_ = false;
    missing_ = 0;
    logInfo("Connected to frame server " + stream_.peer() + ": " + hello_.description);
    return true;
}

bool NetworkSource::read(Frame& out) {
    if (!stream_.isOpen()) {
        return false;
    }
    std::array<std::byte, kStreamFrameHeaderBytes> raw{};
    platform::IoResult r = stream_.recvAll(raw, toMs(opts_.stall_timeout_s));
    std::optional<StreamFrameHeader> h;
    if (r == platform::IoResult::Ok) {
        h = decodeStreamFrameHeader(raw);
        if (!h) {
            logError("Frame stream from " + stream_.peer() + " is corrupt (bad frame header)");
            stream_.close();
            return false;
        }
        // Reuse the caller's buffer (e.g. a pipeline pool frame) when nobody else holds it;
        // otherwise a fresh one, so frames the caller kept are never overwritten. Fresh
        // multi-megabyte buffers per frame are slow at high rates (page faults).
        cv::Mat img;
        const cv::Mat& o = out.image;
        if (o.size() == h->size && o.type() == matType(h->format) && o.isContinuous() &&
            o.u != nullptr && o.u->refcount == 1) {
            img = o;
        } else {
            img.create(h->size, matType(h->format));
        }
        r = stream_.recvAll(std::span(reinterpret_cast<std::byte*>(img.data), h->payload_bytes),
                            toMs(opts_.stall_timeout_s));
        out.image = img;
    }
    if (r != platform::IoResult::Ok) {
        if (r == platform::IoResult::Closed) {
            logInfo("Frame server " + stream_.peer() + " closed the stream");
        } else {
            logWarn("Frame stream from " + stream_.peer() + ": " + stream_.lastError());
        }
        stream_.close();
        return false;
    }
    if (have_id_ && h->id > last_id_ + 1) {
        missing_ += h->id - last_id_ - 1;
    }
    have_id_ = true;
    last_id_ = h->id;
    out.id = h->id;
    out.t_ns = h->t_ns;
    out.camera = 0;
    out.format = h->format;
    size_ = h->size;
    format_ = h->format;
    return true;
}

void NetworkSource::close() { stream_.close(); }

std::string NetworkSource::describe() const {
    std::string s = cv::format("net %s:%u", opts_.host.c_str(), opts_.port);
    if (!hello_.description.empty()) {
        s += " (" + hello_.description + ")";
    }
    return s;
}

}  // namespace fruitfinder
