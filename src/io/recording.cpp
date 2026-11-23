#include "fruitfinder/io/recording.hpp"

#include <algorithm>
#include <ctime>
#include <fstream>
#include <system_error>
#include <vector>

#include <opencv2/imgcodecs.hpp>

#include "fruitfinder/core/log.hpp"
#include "fruitfinder/platform/thread_util.hpp"

namespace fs = std::filesystem;

namespace fruitfinder {

const char* toString(RecordingFormat f) { return f == RecordingFormat::Raw ? "raw" : "png"; }

std::optional<RecordingFormat> parseRecordingFormat(const std::string& s) {
    if (s == "raw") return RecordingFormat::Raw;
    if (s == "png") return RecordingFormat::Png;
    return std::nullopt;
}

bool Recorder::open(const fs::path& dir, const RecordingInfo& info, size_t queue_frames) {
    close();
    std::error_code ec;
    if (fs::exists(dir / "recording.yaml", ec)) {
        logError("Refusing to overwrite existing recording in " + dir.string());
        return false;
    }
    const fs::path data_dir = info.image_format == RecordingFormat::Png ? dir / "frames" : dir;
    fs::create_directories(data_dir, ec);
    if (ec) {
        logError("Could not create " + data_dir.string() + ": " + ec.message());
        return false;
    }
    dir_ = dir;
    info_ = info;
    accepted_ = 0;
    dropped_ = 0;
    written_ = 0;
    write_error_ = false;
    // Written now and again on close, so an interrupted recording is still readable.
    if (!writeMetadata(0)) {
        return false;
    }
    queue_ = std::make_unique<SpscRing<Frame>>(std::max<size_t>(2, queue_frames));
    spare_ = std::make_unique<SpscRing<cv::Mat>>(queue_->capacity());
    open_ = true;
    writer_ = std::thread([this] { writerLoop(); });
    return true;
}

bool Recorder::write(const Frame& frame) {
    if (!open_ || frame.image.empty() || write_error_.load()) {
        return false;
    }
    if (accepted_ == 0) {
        // The first frame defines the recording's geometry (it may differ from what the
        // source announced, e.g. a webcam that ignored a size request).
        info_.size = frame.image.size();
        info_.format = frame.format;
    } else if (info_.image_format == RecordingFormat::Raw &&
               (frame.image.size() != info_.size || frame.format != info_.format)) {
        logError("Raw recordings need every frame to have the same size and format");
        return false;
    }
    // Copy into a recycled buffer: the caller may reuse its own buffer immediately.
    Frame copy;
    copy.id = frame.id;
    copy.t_ns = frame.t_ns;
    copy.camera = frame.camera;
    copy.format = frame.format;
    cv::Mat buf;
    if (spare_->tryPop(buf) && buf.size() == frame.image.size() &&
        buf.type() == frame.image.type()) {
        frame.image.copyTo(buf);
        copy.image = buf;
    } else {
        copy.image = frame.image.clone();
    }
    if (!queue_->tryPush(std::move(copy))) {
        ++dropped_;
        return false;
    }
    ++accepted_;
    return true;
}

void Recorder::writerLoop() {
    platform::setCurrentThreadName("ff-recorder");
    std::ofstream csv(dir_ / "frames.csv", std::ios::out | std::ios::trunc);
    if (!csv) {
        logError("Could not write " + (dir_ / "frames.csv").string());
        write_error_ = true;
    }
    csv << "index,frame_id,camera,t_ns,file\n";

    std::ofstream bin;
    std::vector<char> bin_buffer;
    if (info_.image_format == RecordingFormat::Raw) {
        bin_buffer.resize(8u << 20);  // large buffer: few, big sequential writes
        bin.rdbuf()->pubsetbuf(bin_buffer.data(), static_cast<std::streamsize>(bin_buffer.size()));
        bin.open(dir_ / "frames.bin", std::ios::out | std::ios::binary | std::ios::trunc);
        if (!bin) {
            logError("Could not write " + (dir_ / "frames.bin").string());
            write_error_ = true;
        }
    }
    const std::vector<int> png_params = {cv::IMWRITE_PNG_COMPRESSION, png_level_};

    Frame f;
    int64_t index = 0;
    while (queue_->popWait(f)) {
        if (!write_error_) {
            std::string file;
            if (info_.image_format == RecordingFormat::Raw) {
                const cv::Mat& m = f.image;
                const auto row_bytes = static_cast<std::streamsize>(m.cols * m.elemSize());
                if (m.isContinuous()) {
                    bin.write(reinterpret_cast<const char*>(m.data), row_bytes * m.rows);
                } else {
                    for (int r = 0; r < m.rows; ++r) {
                        bin.write(reinterpret_cast<const char*>(m.ptr(r)), row_bytes);
                    }
                }
                file = "frames.bin";
                if (!bin) {
                    logError("Write to frames.bin failed (disk full?)");
                    write_error_ = true;
                }
            } else {
                file = cv::format("frames/%08lld.png", static_cast<long long>(index));
                if (!cv::imwrite((dir_ / file).string(), f.image, png_params)) {
                    logError("Could not write " + file);
                    write_error_ = true;
                }
            }
            csv << index << ',' << f.id << ',' << f.camera << ',' << f.t_ns << ',' << file << '\n';
            ++index;
            written_ = index;
        }
        cv::Mat buf = f.image;
        f = Frame{};
        spare_->tryPush(std::move(buf));  // hand the buffer back (dropped if no room)
    }
    bin.close();
    csv.close();
}

void Recorder::close() {
    if (!open_) {
        return;
    }
    queue_->close();
    if (writer_.joinable()) {
        writer_.join();
    }
    open_ = false;
    writeMetadata(written_.load());
    if (dropped_ > 0) {
        logWarn(cv::format("Recorder dropped %lld frames (writer too slow: disk speed, or PNG compression)",
                           static_cast<long long>(dropped_)));
    }
    queue_.reset();
    spare_.reset();
}

bool Recorder::writeMetadata(int64_t frames) const {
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
        fsw << "image_format" << toString(info_.image_format);
        fsw << "frame_count" << static_cast<int>(frames);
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
