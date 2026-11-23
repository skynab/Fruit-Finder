#include "fruitfinder/sources/replay_source.hpp"

#include <fstream>
#include <sstream>

#include <opencv2/imgcodecs.hpp>

#include "fruitfinder/core/log.hpp"

namespace fs = std::filesystem;

namespace fruitfinder {

bool ReplaySource::open() {
    const fs::path meta = dir_ / "recording.yaml";
    try {
        cv::FileStorage fsr(meta.string(), cv::FileStorage::READ);
        if (!fsr.isOpened()) {
            logError("Not a recording (missing recording.yaml): " + dir_.string());
            return false;
        }
        const int version = static_cast<int>(fsr["format_version"]);
        if (version != kRecordingFormatVersion) {
            logError(cv::format("Unsupported recording format version %d in %s", version,
                                dir_.string().c_str()));
            return false;
        }
        info_.size = {static_cast<int>(fsr["width"]), static_cast<int>(fsr["height"])};
        info_.nominal_fps = static_cast<double>(fsr["nominal_fps"]);
        info_.source = static_cast<std::string>(fsr["source"]);
        const std::string fmt = static_cast<std::string>(fsr["pixel_format"]);
        const auto pf = parsePixelFormat(fmt);
        if (!pf) {
            logError("Unknown pixel_format '" + fmt + "' in " + meta.string());
            return false;
        }
        info_.format = *pf;
        const cv::FileNode img = fsr["image_format"];
        const std::string img_fmt = img.empty() ? "png" : static_cast<std::string>(img);
        const auto rf = parseRecordingFormat(img_fmt);
        if (!rf) {
            logError("Unknown image_format '" + img_fmt + "' in " + meta.string());
            return false;
        }
        info_.image_format = *rf;
    } catch (const cv::Exception& e) {
        logError("Could not read " + meta.string() + ": " + e.what());
        return false;
    }

    std::ifstream csv(dir_ / "frames.csv");
    if (!csv) {
        logError("Missing frames.csv in " + dir_.string());
        return false;
    }
    entries_.clear();
    std::string line;
    std::getline(csv, line);  // header
    int line_no = 1;
    while (std::getline(csv, line)) {
        ++line_no;
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        if (line.empty()) {
            continue;
        }
        std::istringstream ss(line);
        std::string idx, id, cam, t, file;
        if (!std::getline(ss, idx, ',') || !std::getline(ss, id, ',') ||
            !std::getline(ss, cam, ',') || !std::getline(ss, t, ',') ||
            !std::getline(ss, file)) {
            logError(cv::format("Malformed frames.csv line %d", line_no));
            return false;
        }
        try {
            entries_.push_back({std::stoull(id), std::stoi(cam), std::stoll(t), file});
        } catch (const std::exception&) {
            logError(cv::format("Malformed number on frames.csv line %d", line_no));
            return false;
        }
    }
    if (entries_.empty()) {
        logError("Recording has no frames: " + dir_.string());
        return false;
    }
    if (info_.image_format == RecordingFormat::Raw) {
        frame_bytes_ = static_cast<size_t>(info_.size.area()) * static_cast<size_t>(channels(info_.format));
        bin_.close();
        bin_.clear();
        bin_.open(dir_ / "frames.bin", std::ios::in | std::ios::binary);
        if (!bin_ || frame_bytes_ == 0) {
            logError("Missing or unreadable frames.bin in " + dir_.string());
            return false;
        }
        bin_.seekg(0, std::ios::end);
        const auto total = static_cast<size_t>(bin_.tellg());
        const size_t complete = total / frame_bytes_;
        if (complete < entries_.size()) {
            // An interrupted recording: keep the frames that were fully written.
            logWarn(cv::format("frames.bin holds %zu complete frames, frames.csv lists %zu",
                               complete, entries_.size()));
            entries_.resize(complete);
        }
        if (entries_.empty()) {
            logError("Recording has no complete frames: " + dir_.string());
            return false;
        }
    }
    index_ = 0;
    return true;
}

bool ReplaySource::read(Frame& out) {
    if (index_ >= static_cast<int64_t>(entries_.size())) {
        return false;
    }
    const Entry& e = entries_[static_cast<size_t>(index_)];
    if (info_.image_format == RecordingFormat::Raw) {
        // Fresh buffer per frame, so callers may keep frames.
        cv::Mat img(info_.size, matType(info_.format));
        bin_.clear();
        bin_.seekg(static_cast<std::streamoff>(index_) * static_cast<std::streamoff>(frame_bytes_));
        bin_.read(reinterpret_cast<char*>(img.data), static_cast<std::streamsize>(frame_bytes_));
        if (!bin_) {
            logError(cv::format("Could not read frame %lld from frames.bin",
                                static_cast<long long>(index_)));
            return false;
        }
        out.image = img;
    } else {
        const cv::Mat img = cv::imread((dir_ / e.file).string(), cv::IMREAD_UNCHANGED);
        if (img.empty() || img.depth() != CV_8U) {
            logError("Could not read " + (dir_ / e.file).string());
            return false;
        }
        convertImage(img, info_.format, out.image);
    }
    out.format = info_.format;
    out.id = e.frame_id;
    out.camera = e.camera;
    out.t_ns = e.t_ns;
    ++index_;
    return true;
}

bool ReplaySource::seek(int64_t index) {
    if (index < 0 || index >= static_cast<int64_t>(entries_.size())) {
        return false;
    }
    index_ = index;
    return true;
}

std::string ReplaySource::describe() const {
    return cv::format("replay %s (%zu %s frames, from %s)", dir_.filename().string().c_str(),
                      entries_.size(), toString(info_.image_format), info_.source.c_str());
}

}  // namespace fruitfinder
