#include "fruitfinder/sources/preloaded_source.hpp"

#include "fruitfinder/core/log.hpp"

namespace fruitfinder {

bool PreloadedSource::open() {
    if (!inner_ || !inner_->open()) {
        return false;
    }
    if (inner_->isLive()) {
        logWarn("Preloading a live source records it first; timestamps are the capture times");
    }
    fps_ = inner_->nominalFps();
    format_ = inner_->format();
    inner_desc_ = inner_->describe();
    frames_.clear();
    const int64_t limit = max_frames_ > 0 ? max_frames_ : (int64_t{1} << 40);
    Frame f;
    while (static_cast<int64_t>(frames_.size()) < limit && inner_->read(f)) {
        Frame copy = f;
        copy.image = f.image.clone();  // sources may reuse their buffer on the next read
        frames_.push_back(std::move(copy));
    }
    if (frames_.empty()) {
        logError("Preload read no frames from " + inner_desc_);
        return false;
    }
    size_ = frames_.front().image.size();
    format_ = frames_.front().format;
    size_t bytes = 0;
    for (const auto& fr : frames_) {
        bytes += fr.image.total() * fr.image.elemSize();
    }
    logInfo(cv::format("Preloaded %zu frames (%.0f MB) from %s", frames_.size(),
                       static_cast<double>(bytes) / (1024.0 * 1024.0), inner_desc_.c_str()));
    index_ = 0;
    return true;
}

bool PreloadedSource::read(Frame& out) {
    if (index_ >= static_cast<int64_t>(frames_.size())) {
        return false;
    }
    out = frames_[static_cast<size_t>(index_++)];  // shares the pixel buffer
    return true;
}

bool PreloadedSource::seek(int64_t index) {
    if (index < 0 || index >= static_cast<int64_t>(frames_.size())) {
        return false;
    }
    index_ = index;
    return true;
}

std::string PreloadedSource::describe() const {
    return cv::format("preloaded %zu frames of %s", frames_.size(), inner_desc_.c_str());
}

}  // namespace fruitfinder
