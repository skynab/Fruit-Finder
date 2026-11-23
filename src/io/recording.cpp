#include "fruitfinder/io/recording.hpp"

#include <ctime>
#include <system_error>
#include <vector>

#include <opencv2/imgcodecs.hpp>

#include "fruitfinder/core/log.hpp"

namespace fs = std::filesystem;

namespace fruitfinder {

bool Recorder::open(const fs::path& dir, const RecordingInfo& info) {
    close();
    std::error_code ec;
    if (fs::exists(dir / "recording.yaml", ec)) {
        logError("Refusing to overwrite existing recording in " + dir.string());
        return false;
    }
    fs::create_directories(dir / "frames", ec);
    if (ec) {
        logError("Could not create " + (dir / "frames").string() + ": " + ec.message());
        return false;
    }
    dir_ = dir;
    info_ = info;
    count_ = 0;
    csv_.open(dir_ / "frames.csv", std::ios::out | std::ios::trunc);
    if (!csv_) {
        logError("Could not write " + (dir_ / "frames.csv").string());
        return false;
    }
    csv_ << "index,frame_id,camera,t_ns,file\n";
    // Written now and again on close, so an interrupted recording is still readable.
    return writeMetadata();
}

bool Recorder::write(const Frame& frame) {
    if (!isOpen() || frame.image.empty()) {
        return false;
    }
    const std::string name = cv::format("%08lld.png", static_cast<long long>(count_));
    const std::vector<int> params = {cv::IMWRITE_PNG_COMPRESSION, png_level_};
    if (!cv::imwrite((dir_ / "frames" / name).string(), frame.image, params)) {
        logError("Could not write frame " + name);
        return false;
    }
    csv_ << count_ << ',' << frame.id << ',' << frame.camera << ',' << frame.t_ns << ",frames/"
         << name << '\n';
    ++count_;
    return true;
}

void Recorder::close() {
    if (!isOpen()) {
        return;
    }
    csv_.close();
    writeMetadata();
}

bool Recorder::writeMetadata() const {
    try {
        cv::FileStorage fsw((dir_ / "recording.yaml").string(), cv::FileStorage::WRITE);
        if (!fsw.isOpened()) {
            logError("Could not write " + (dir_ / "recording.yaml").string());
            return false;
        }
        fsw << "format_version" << kRecordingFormatVersion;
        fsw << "width" << info_.size.width;
        fsw << "height" << info_.size.height;
        fsw << "pixel_format" << toString(info_.format);
        fsw << "nominal_fps" << info_.nominal_fps;
        fsw << "source" << info_.source;
        fsw << "image_format" << "png";
        fsw << "frame_count" << static_cast<int>(count_);
        return true;
    } catch (const cv::Exception& e) {
        logError(std::string("Could not write recording metadata: ") + e.what());
        return false;
    }
}

fs::path timestampedRecordingDir(const fs::path& base) {
    const std::time_t now = std::time(nullptr);
    std::tm local{};
#if defined(_WIN32)
    localtime_s(&local, &now);
#else
    localtime_r(&now, &local);
#endif
    char buf[32];
    std::strftime(buf, sizeof(buf), "rec_%Y%m%d_%H%M%S", &local);
    fs::path dir = base / buf;
    std::error_code ec;
    for (int i = 2; fs::exists(dir, ec); ++i) {
        dir = base / (std::string(buf) + "_" + std::to_string(i));
    }
    return dir;
}

}  // namespace fruitfinder
