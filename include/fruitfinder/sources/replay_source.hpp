#pragma once

#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "fruitfinder/io/recording.hpp"
#include "fruitfinder/sources/frame_source.hpp"

namespace fruitfinder {

/// Plays back a recording made by Recorder (raw or PNG), with the original frame ids,
/// camera ids and timestamps.
class ReplaySource final : public IFrameSource {
public:
    explicit ReplaySource(std::filesystem::path dir) : dir_(std::move(dir)) {}

    bool open() override;
    bool read(Frame& out) override;
    void close() override {}

    [[nodiscard]] double nominalFps() const override { return info_.nominal_fps; }
    [[nodiscard]] cv::Size resolution() const override { return info_.size; }
    [[nodiscard]] PixelFormat format() const override { return info_.format; }
    [[nodiscard]] bool isLive() const override { return false; }
    [[nodiscard]] std::string describe() const override;

    [[nodiscard]] int64_t frameCount() const override {
        return static_cast<int64_t>(entries_.size());
    }
    [[nodiscard]] int64_t position() const override { return index_; }
    [[nodiscard]] bool seekable() const override { return true; }
    bool seek(int64_t index) override;

    [[nodiscard]] const RecordingInfo& info() const { return info_; }
    /// Frame id at each position, in playback order (after open()).
    [[nodiscard]] std::vector<uint64_t> frameIds() const {
        std::vector<uint64_t> ids;
        ids.reserve(entries_.size());
        for (const auto& e : entries_) {
            ids.push_back(e.frame_id);
        }
        return ids;
    }

private:
    struct Entry {
        uint64_t frame_id;
        int camera;
        int64_t t_ns;
        std::string file;
    };

    std::filesystem::path dir_;
    RecordingInfo info_;
    std::vector<Entry> entries_;
    int64_t index_ = 0;
    std::ifstream bin_;          // raw recordings: frames.bin
    size_t frame_bytes_ = 0;
};

}  // namespace fruitfinder
