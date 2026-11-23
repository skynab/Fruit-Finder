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
    index_ = 0;
    return true;
}

bool ReplaySource::read(Frame& out) {
    if (index_ >= static_cast<int64_t>(entries_.size())) {
        return false;
    }
    const Entry& e = entries_[static_cast<size_t>(index_)];
    const cv::Mat img = cv::imread((dir_ / e.file).string(), cv::IMREAD_UNCHANGED);
    if (img.empty() || img.depth() != CV_8U) {
        logError("Could not read " + (dir_ / e.file).string());
        return false;
    }
    convertImage(img, info_.format, out.image);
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
    return cv::format("replay %s (%zu frames, from %s)", dir_.filename().string().c_str(),
                      entries_.size(), info_.source.c_str());
}

}  // namespace fruitfinder
